from threading import Thread
import queue
from queue import Queue
from io import BytesIO
from enum import Enum

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from avatars.base_avatar import BaseAvatar

from utils.logger import logger

class State(Enum):
    RUNNING = 0
    PAUSE = 1

class BaseTTS:
    def __init__(self, opt, parent: "BaseAvatar"):
        self.opt = opt
        self.parent = parent

        #self.fps = opt.fps # 20 ms per frame
        self.sample_rate = 16000
        self.chunk = self.sample_rate // (opt.fps*2) # 320 samples per chunk (20ms * 16000 / 1000)
        self.input_stream = BytesIO()

        self.msgqueue = Queue()
        self._job_epoch = None

    @property
    def state(self):
        return State.RUNNING if self._job_epoch == self.parent.epoch else State.PAUSE

    def flush_talk(self):
        with self.msgqueue.mutex:
            self.msgqueue.queue.clear()

    def put_msg_txt(self, msg: str, datainfo: dict = {}):
        epoch = datainfo.get('_epoch', self.parent.epoch)
        if msg and epoch == self.parent.epoch:
            self.msgqueue.put((msg, dict(datainfo, _epoch=epoch, _sentence=object())))

    def render(self, quit_event):
        process_thread = Thread(target=self.process_tts, args=(quit_event,))
        process_thread.start()
    
    def process_tts(self, quit_event):        
        while not quit_event.is_set():
            try:
                msg: tuple[str, dict] = self.msgqueue.get(block=True, timeout=1)
            except queue.Empty:
                continue
            self._job_epoch = msg[1]['_epoch']
            if self.state == State.RUNNING:
                self.txt_to_audio(msg)
        self.stop_tts()
        logger.info('ttsreal thread stop')
    
    def txt_to_audio(self, msg: tuple[str, dict]):
        pass

    def stop_tts(self):
        pass
