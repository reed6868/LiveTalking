import asyncio
import base64
import io
import json
import queue
import random
import sys
import unittest
from collections import deque
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from avatars.audio_features.base_asr import BaseASR
from avatars.base_avatar import AudioFrameData, AvatarAssets, BaseAvatar
from llm import llm_response
from server.webrtc import AUDIO_TIME_BASE, HumanPlayer
from streamout.rtmp import RTMPOutput
from streamout.virtualcam import VirtualCamOutput
from utils.logger import logger


def avatar_session(batch_size=1, *, frames=None, **options):
    opt = SimpleNamespace(fps=25, batch_size=batch_size, l=0, r=0, sessionid='test',
                          tts='edgetts', transport='webrtc', REF_FILE=None, **options)
    frames = frames if frames is not None else [np.zeros((32, 32, 3), dtype=np.uint8)]
    avatar = BaseAvatar(opt, AvatarAssets(frames, frames, [(0, 0, 1, 1)] * len(frames)))
    avatar.asr = BaseASR(opt, avatar)
    avatar.inference_batch = lambda selections, features: frames
    avatar.paste_back_frame = lambda frame, selection: frame
    return avatar


def sse_events(messages):
    events = []
    while not messages.empty():
        events.append(json.loads(messages.get_nowait()))
    return events


def wav(samples, value):
    pcm = np.full(samples, value, dtype=np.int16)
    data = io.BytesIO()
    sf.write(data, pcm, 16000, format='WAV')
    return data.getvalue()


class InterruptEpochTest(unittest.IsolatedAsyncioTestCase):
    async def test_sentence_events_and_audio_at_paced_handoff(self):
        rng = random.Random(331519)
        avatar = avatar_session()
        lip_frame = np.full_like(avatar.avatar.frames[0], 255)
        avatar.inference_batch = Mock(return_value=[lip_frame])
        messages = queue.Queue()
        avatar.add_msgqueue(messages)
        player = HumanPlayer(avatar)
        player._start = lambda track: None
        pending = deque()
        expected = []
        active = set()
        pts = 0
        interrupt_in_pacing = False

        def interrupt():
            avatar.flush_talk()
            for sentence in sorted(active):
                expected.append(dict(sentence=sentence, text='test', status='end', interrupted=True))
            active.clear()

        async def pace():
            nonlocal pts, interrupt_in_pacing
            await asyncio.sleep(0)
            if interrupt_in_pacing:
                interrupt()
                interrupt_in_pacing = False
            pts += avatar.chunk
            return pts, AUDIO_TIME_BASE

        player.audio.next_timestamp = pace
        with patch.object(logger, 'info'):
            for sentence in range(1, 101):
                length = rng.randint(1, 5)
                cut = rng.choice(('queued', 'synthesizing', 'asr', 'features', 'rendered', 'pacing', None, None))
                epoch = avatar.epoch
                signal = sentence * 200

                async def fake_tts(*args):
                    avatar.tts.input_stream.write(wav(length * avatar.chunk, signal))
                    if cut == 'synthesizing':
                        interrupt()

                avatar.put_msg_txt('test', {'sentence': sentence})
                if cut == 'queued':
                    interrupt()
                    self.assertTrue(avatar.tts.msgqueue.empty())
                    continue
                with patch.object(avatar.tts, '_collect_audio', fake_tts):
                    await asyncio.to_thread(avatar.tts.process_tts, Mock(**{'is_set.side_effect': [False, True]}))
                if cut == 'synthesizing':
                    self.assertTrue(avatar.asr.queue.empty())
                    continue

                if cut == 'asr':
                    interrupt()
                    self.assertTrue(avatar.asr.queue.empty())
                    continue
                for i in range(0, length, 2):
                    count = min(2, length - i)
                    for _ in range(count):
                        avatar.asr.output_queue.put(avatar.asr.get_audio_frame())
                    if count == 1:
                        avatar.asr.output_queue.put(AudioFrameData(np.zeros(avatar.chunk), type=1))
                    avatar.asr.feat_queue.put(None)
                    if cut == 'features' and i == 0:
                        interrupt()
                    expected_inferences = avatar.inference_batch.call_count + (epoch == avatar.epoch)
                    avatar.inference(Mock(**{'is_set.side_effect': [False, True]}))
                    self.assertEqual(avatar.inference_batch.call_count, expected_inferences)
                    if cut == 'rendered' and i == 0:
                        interrupt()
                    avatar.process_frames(Mock(**{'is_set.side_effect': [False, True]}))
                    video, _ = player.video._queue.get_nowait()
                    expected_pixel = 255 if epoch == avatar.epoch else 0
                    self.assertEqual(video.to_ndarray(format='bgr24')[-1, 0, 0], expected_pixel)
                    pending.extend((epoch, sentence, j, length, signal) for j in range(i, i + count))
                    if count == 1:
                        pending.append((epoch, sentence, length, length, 0))
                    while pending and rng.random() < 0.8:
                        frame_epoch, ident, index, total, value = pending.popleft()
                        if cut == 'pacing' and frame_epoch == epoch and value:
                            interrupt_in_pacing = rng.random() < 0.5
                        frame = await player.audio.recv()
                        if frame_epoch != avatar.epoch:
                            value = 0
                        self.assertEqual(frame.pts, pts)
                        expected_pcm = value - 1 if value else 0  # PCM float-to-int scaling
                        np.testing.assert_array_equal(frame.to_ndarray(), expected_pcm)
                        if value and index == 0:
                            active.add(ident)
                            expected.append(dict(sentence=ident, text='test', status='start'))
                        if value and index == total - 1:
                            active.remove(ident)
                            expected.append(dict(sentence=ident, text='test', status='end'))
            interrupt()
            while pending:
                pending.pop()
                np.testing.assert_array_equal((await player.audio.recv()).to_ndarray(), 0)
        self.assertEqual(sse_events(messages), expected)

    def test_webrtc_video_backpressure_releases_when_track_stops(self):
        avatar = avatar_session()
        player = HumanPlayer(avatar)
        frame = avatar.avatar.frames[0]
        for _ in range(3):
            player.push_video(frame)

        entered_enqueue = Event()
        put = player.video._queue.put

        def enqueue(*args, **kwargs):
            entered_enqueue.set()
            put(*args, **kwargs)

        with patch.object(player.video._queue, 'put', enqueue):
            producer = Thread(target=player.push_video, args=(frame,), daemon=True)
            producer.start()
            try:
                self.assertTrue(entered_enqueue.wait(timeout=1))
                producer.join(timeout=0.02)
                self.assertTrue(producer.is_alive())
                self.assertEqual(player.get_buffer_size(), 3)
            finally:
                player.video.stop()
                producer.join(timeout=1)
        self.assertFalse(producer.is_alive())

    def test_rtmp_and_virtualcam_check_buffered_audio_at_write(self):
        avatar = avatar_session()
        messages = queue.Queue()
        avatar.add_msgqueue(messages)
        pcm = np.ones(avatar.chunk, dtype=np.int16)
        stale = {'_epoch': avatar.epoch, 'status': 'start'}
        rtmp = RTMPOutput(avatar.opt, avatar)
        rtmp.start()
        rtmp.push_audio_frame(pcm, stale)
        webcam = VirtualCamOutput(avatar.opt, avatar)
        webcam._audio_queue = queue.Queue()
        webcam._quit_event = Event()
        webcam.push_audio_frame(pcm, stale)
        avatar.flush_talk()
        self.assertEqual(sse_events(messages), [])

        def init_streamer(*args):
            rtmp._streamer = Mock()
            rtmp._starttime = rtmp._totalframe = 0

        rtmp._init_streamer = init_streamer
        rtmp.push_video_frame(avatar.avatar.frames[0])
        np.testing.assert_array_equal(rtmp._streamer.stream_frame_audio.call_args.args[0], 0)
        rtmp.push_audio_frame(pcm, {'status': 'start', '_ends_sentence': True})
        self.assertTrue(rtmp._streamer.stream_frame_audio.call_args.args[0].any())
        self.assertEqual(sse_events(messages), [{'status': 'start'}, {'status': 'end'}])

        audio = Mock()
        stream = audio.PyAudio.return_value.open.return_value
        stream.write.side_effect = lambda data: webcam._quit_event.set()
        with patch.dict(sys.modules, pyaudio=audio):
            webcam._play_audio_loop()
        stream.write.assert_called_once_with(bytes(pcm.nbytes))
        self.assertEqual(sse_events(messages), [])

    def test_interrupt_orders_itself_after_a_native_write_in_progress(self):
        avatar = avatar_session()
        messages = queue.Queue()
        avatar.add_msgqueue(messages)
        entered_write = Event()
        allow_write = Event()
        entered_interrupt = Event()
        pcm = np.ones(avatar.chunk, dtype=np.int16)
        start = {'_epoch': avatar.epoch, 'status': 'start', 'sentence': 1}

        def write(frame):
            entered_write.set()
            allow_write.wait(timeout=1)

        def interrupt():
            entered_interrupt.set()
            avatar.flush_talk()

        transport = Thread(target=avatar.handoff_audio, args=(pcm, start, write))
        flush = Thread(target=interrupt)
        transport.start()
        self.assertTrue(entered_write.wait(timeout=1))
        flush.start()
        try:
            self.assertTrue(entered_interrupt.wait(timeout=1))
            flush.join(timeout=0.02)
            self.assertTrue(flush.is_alive())
        finally:
            allow_write.set()
            transport.join(timeout=1)
            flush.join(timeout=1)
        self.assertEqual(sse_events(messages), [
            {'status': 'start', 'sentence': 1},
            {'status': 'end', 'sentence': 1, 'interrupted': True},
        ])

    def test_qwen_drains_old_callbacks_before_reusing_sentence_state(self):
        from tts.qwentts import QwenTTS

        avatar = avatar_session()
        with patch('tts.qwentts.QwenTtsRealtime') as connect:
            tts = QwenTTS(avatar.opt, avatar)
        avatar.tts = tts
        socket = connect.return_value
        callback = connect.call_args.kwargs['callback']
        chunk = base64.b64encode(np.ones(avatar.chunk, dtype=np.int16).tobytes()).decode()
        audio = {'type': 'response.audio.delta', 'delta': chunk}

        def interrupt_old_job():
            avatar.flush_talk()
            tts.put_msg_txt('fresh', {'sentence': 2})
            socket.commit.side_effect = finish_fresh_job
            socket.thread.join.side_effect = lambda **kwargs: callback.on_event(audio)

        def finish_fresh_job():
            callback.on_event(audio)
            callback.on_event({'type': 'response.done'})

        socket.thread.is_alive.return_value = False
        socket.commit.side_effect = interrupt_old_job
        tts.put_msg_txt('stale', {'sentence': 1})
        tts.process_tts(Mock(**{'is_set.side_effect': [False, False, True]}))
        frames = [avatar.asr.get_audio_frame() for _ in range(2)]
        self.assertTrue(avatar.asr.queue.empty())
        self.assertEqual([(frame.userdata['sentence'], frame.userdata['status']) for frame in frames],
                         [(2, 'start'), (2, 'end')])
        self.assertEqual(socket.connect.call_count, 2)

    def test_llm_drops_old_stream_and_delayed_work(self):
        avatar = avatar_session()
        completion = Mock()

        def chunks():
            for i in range(3):
                if i == 1:
                    avatar.flush_talk()
                yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(
                    content='A complete sentence.'))])

        completion.__iter__ = Mock(side_effect=chunks)
        with patch('llm._llm_client') as client:
            client.return_value.chat.completions.create.return_value = completion
            epoch = avatar.epoch
            llm_response('test', avatar)
            llm_response('delayed', avatar, {'_epoch': epoch})
            avatar.put_audio_file(wav(avatar.chunk, 200), {'_epoch': epoch})
        client.assert_called_once()
        completion.close.assert_called_once()
        self.assertTrue(avatar.tts.msgqueue.empty())
        self.assertTrue(avatar.asr.queue.empty())
