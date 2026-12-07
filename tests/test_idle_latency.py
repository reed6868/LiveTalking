import asyncio
import random
import sys
import time
import unittest
from heapq import heappop, heappush
from itertools import count
from queue import Queue
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from avatars import base_avatar
from avatars.audio_features import base_asr
from avatars.audio_features.base_asr import BaseASR
from avatars.base_avatar import AvatarAssets, BaseAvatar
from server import webrtc
from server.webrtc import VIDEO_PTIME, HumanPlayer
from utils.image import mirror_index
from utils.logger import logger


class FakeASR(BaseASR):
    def run_step(self):
        for _ in range(self.batch_size * 2):
            self.output_queue.put(self.get_audio_frame())
        self.feat_queue.put([None] * self.batch_size)


def fake_session(asr, batch_size, infer_s, l=10, r=10, sleep=time.sleep):
    opt = SimpleNamespace(fps=25, batch_size=batch_size, l=l, r=r, sessionid='latency',
                          tts='edgetts', transport='webrtc', REF_FILE=None)
    frames = [np.full((32, 32, 3), i, dtype=np.uint8) for i in range(5)]
    avatar = BaseAvatar(opt, AvatarAssets(frames, frames, [(0, 0, 1, 1)] * 5))
    avatar.asr = asr(opt, avatar)
    avatar.asr.warm_up()

    def inference_batch(selections, features):
        sleep(infer_s)
        return [selection.assets.frames[selection.index] for selection in selections]

    avatar.inference_batch = inference_batch
    avatar.paste_back_frame = lambda frame, selection: frame.copy()
    avatar.infer_time = infer_s  # as measured on an earlier sentence
    return avatar


async def first_speech_latency(avatar, lead_in, send):
    """Seconds from send() to the first non-silent audio frame returned by the WebRTC track,
    and the longest a video frame was held past its slot in between."""
    player = HumanPlayer(avatar)
    player._start = lambda track: None
    quit_event = Event()
    # Not joined here, which would wait out the pipeline's 1 s queue timeouts; the interpreter joins at exit.
    Thread(target=avatar.render, args=(quit_event,)).start()
    sent = asyncio.Event()
    t0 = 0.0
    held = 0.0

    async def pull_video():
        nonlocal held
        while True:
            await player.video.recv()
            track = player.video
            if sent.is_set():
                held = max(held, time.time() - track._start - track.current_frame_count * VIDEO_PTIME)

    async def first_speech():
        while not (await player.audio.recv()).to_ndarray().any() or not sent.is_set():
            pass
        return time.perf_counter() - t0

    video_task = asyncio.create_task(pull_video())
    audio = asyncio.create_task(first_speech())
    try:
        await lead_in
        t0 = time.perf_counter()
        await send()
        sent.set()
        return await asyncio.wait_for(audio, 10), held
    finally:
        video_task.cancel()
        audio.cancel()
        quit_event.set()
        player.video.stop()
        player.audio.stop()


class StopClock(BaseException):
    pass


class Clock:
    """Run one worker at a time and advance time only between blocking operations."""

    def __init__(self):
        self.now = 0.0
        self.pending = []
        self.order = count()
        self.workers = []
        self.yields = Queue()
        self.stopped = False
        self.active = None

    def time(self):
        return self.now

    perf_counter = time

    def start(self, target, args=()):
        ready = Event()

        def run():
            try:
                self.wait_turn(ready)
                target(*args)
            except StopClock:
                pass
            except BaseException as error:
                self.yields.put(error)
                return
            self.yields.put(None)

        worker = Thread(target=run)
        worker.start()
        self.workers.append((worker, ready))
        heappush(self.pending, (self.now, next(self.order), ready))

    def wait_turn(self, ready):
        ready.wait()
        ready.clear()
        if self.stopped:
            raise StopClock

    def sleep(self, delay):
        ready = self.active
        if ready is None:
            self.now += delay
            return
        self.yields.put(delay)
        self.wait_turn(ready)

    async def async_sleep(self, delay):
        self.sleep(delay)

    def run_until(self, deadline, done):
        try:
            while self.pending and self.pending[0][0] < deadline and not done():
                self.now, _, self.active = heappop(self.pending)
                self.active.set()
                delay = self.yields.get()
                if isinstance(delay, BaseException):
                    raise delay
                if delay is not None:
                    heappush(self.pending, (self.now + delay, next(self.order), self.active))
        finally:
            self.stopped = True
            for _, ready in self.workers:
                ready.set()
            for worker, _ in self.workers:
                worker.join()

    def queue(self, maxsize=0):
        clock = self

        class ClockQueue(Queue):
            def get(self, block=True, timeout=None):
                if block:
                    clock.wait_for(self.empty, timeout)
                return super().get(block=False)

            def put(self, item, block=True, timeout=None):
                if block:
                    clock.wait_for(self.full, timeout)
                return super().put(item, block=False)

        return ClockQueue(maxsize)

    def wait_for(self, blocked, timeout):
        deadline = float('inf') if timeout is None else self.now + timeout
        while blocked() and self.now < deadline:
            self.sleep(min(.001, deadline - self.now))


def check_latency(case):
    clock = Clock()
    latency = None
    sent_at = None
    video = []

    def render_thread(target, args):
        return SimpleNamespace(start=lambda: clock.start(target, args))

    def send(value, length):
        for _ in range(length):
            avatar.put_audio_frame(np.full(avatar.chunk, value, dtype=np.float32), {})

    def speak():
        nonlocal sent_at
        if case['interrupt']:
            send(.25, 100)
        clock.sleep(case['idle_s'])
        if case['interrupt']:
            avatar.flush_talk()
        sent_at = clock.now
        send(.5, case['length'])

    async def pull_audio():
        nonlocal latency
        while True:
            samples = (await player.audio.recv()).to_ndarray()
            if sent_at is not None and samples.any():
                np.testing.assert_array_equal(samples, int(.5 * 32767))
                latency = clock.now - sent_at
                return

    async def pull_video():
        while True:
            frame = await player.video.recv()
            video.append(int(frame.to_ndarray(format='bgr24')[0, 0, 0]))

    with (
        patch.object(base_avatar, 'Thread', render_thread),
        patch.object(base_avatar, 'Queue', clock.queue),
        patch.object(base_avatar, 'time', clock),
        patch.object(base_asr, 'Queue', clock.queue),
        patch.object(webrtc, 'time', clock),
        patch.object(webrtc, 'asyncio', SimpleNamespace(sleep=clock.async_sleep)),
    ):
        avatar = fake_session(FakeASR, case['batch_size'], case['infer_s'], 0, case['r'], clock.sleep)
        avatar.tts.render = lambda _: None
        player = HumanPlayer(avatar)
        player._start = lambda track: None
        for track in (player.video, player.audio):
            track._queue = clock.queue(track._queue.maxsize)
        quit_event = SimpleNamespace(is_set=lambda: False, wait=clock.sleep)
        clock.start(avatar.render, (quit_event,))
        clock.start(speak)
        clock.start(lambda: asyncio.run(pull_video()))
        clock.start(lambda: asyncio.run(pull_audio()))
        clock.run_until(clock.now + 1, lambda: latency is not None)
    return latency, video


class IdleLatencyTest(unittest.TestCase):
    def test_first_speech_waits_at_most_one_batch_after_idle_or_interrupt(self):
        rng = random.Random(51)
        cases = [dict(batch_size=batch_size, r=rng.choice((0, 2, 4)), infer_s=rng.uniform(0, .8) * batch_size * .04,
                      idle_s=rng.uniform(0, .3), length=rng.randint(1, 30), interrupt=i % 2 == 1)
                 for i, batch_size in enumerate(rng.randint(1, 4) for _ in range(12))]

        with patch.object(logger, 'info'):
            for case in cases:
                with self.subTest(**case):
                    # One batch, inference, right context, and the handoff pacing allowance.
                    bound = case['batch_size'] * .04 + case['infer_s'] + case['r'] * .02 + .15
                    latency, video = check_latency(case)
                    self.assertIsNotNone(latency, f'No speech handed off before {bound:.3f} s')
                    self.assertLess(latency, bound)
                    self.assertEqual(video, [mirror_index(5, i) for i in range(len(video))])


async def bench(model='wav2lip', trials=5, mode='idle'):
    from aiohttp.test_utils import TestClient, TestServer
    from aiohttp import web
    from server.routes import session_manager, setup_routes

    if model == 'musetalk':
        from avatars.audio_features.whisper import WhisperASR
        processor = SimpleNamespace(audio2feat=lambda pcm: np.zeros((len(pcm) // 320, 384), np.float32))
        asr, infer_s = (lambda opt, parent: WhisperASR(opt, parent, processor)), 0.4
    else:
        from avatars.audio_features.mel import MelASR
        asr, infer_s = MelASR, 0.15
    app = web.Application()
    setup_routes(app)
    rng = random.Random(7)
    results, holds = [], []
    async with TestClient(TestServer(app)) as client:
        for trial in range(trials):
            avatar = fake_session(asr, 16, infer_s)

            async def say(ident, seconds):
                pcm = np.full(16000 * seconds, 1000, dtype='<i2').tobytes()
                await ws.send_json(dict(type='begin', id=ident, text='hello', action=None))
                for i in range(0, len(pcm), 3200):
                    await ws.send_bytes(pcm[i:i + 3200])
                await ws.send_json(dict(type='end', id=ident))

            async def interrupt_product_talk():
                await asyncio.sleep(1)
                await say('product', 8)
                await asyncio.sleep(2 + rng.random() * 0.64)
                epoch = avatar.epoch
                await ws.send_json(dict(type='interrupt'))
                while avatar.epoch == epoch:  # the server has handled it before the reply's first packet
                    await asyncio.sleep(.001)

            lead_in = interrupt_product_talk() if mode == 'interrupt' else asyncio.sleep(10 + rng.random() * 0.64)
            with patch.object(session_manager, 'sessions', {'latency': avatar}):
                async with client.ws_connect('/ws/audio?sessionid=latency') as ws:
                    latency, held = await first_speech_latency(avatar, lead_in, lambda: say(trial, 1))
            results.append(latency)
            holds.append(held)
            print(f'{model} {mode} trial {trial}: {latency * 1000:.0f} ms, video held {held * 1000:.0f} ms', flush=True)
    print(f'{model} {mode} batch_size=16 infer={infer_s}s: min {min(results) * 1000:.0f} '
          f'median {sorted(results)[len(results) // 2] * 1000:.0f} max {max(results) * 1000:.0f} ms, '
          f'longest hold {max(holds) * 1000:.0f} ms')


if __name__ == '__main__':
    import logging
    logging.disable(logging.INFO)
    asyncio.run(bench(*sys.argv[1:2], *map(int, sys.argv[2:3]), *sys.argv[3:4]))
