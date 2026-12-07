import asyncio
import random
import sys
import time
import unittest
from threading import Event, Lock, Thread
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from avatars.audio_features.base_asr import BaseASR
from avatars.base_avatar import AvatarAssets, BaseAvatar
from server.webrtc import VIDEO_PTIME, HumanPlayer
from utils.image import mirror_index
from utils.logger import logger


class FakeASR(BaseASR):
    def __init__(self, opt, parent):
        super().__init__(opt, parent)
        self.batch_lock = Lock()
        self.batches_started = 0

    def run_step(self):
        with self.batch_lock:
            self.batches_started += 1
        for _ in range(self.batch_size * 2):
            self.output_queue.put(self.get_audio_frame())
        self.feat_queue.put([None] * self.batch_size)


def fake_session(asr, batch_size, infer_s, l=10, r=10, avatar_type=BaseAvatar):
    opt = SimpleNamespace(fps=25, batch_size=batch_size, l=l, r=r, sessionid='latency',
                          tts='edgetts', transport='webrtc', REF_FILE=None)
    frames = [np.full((32, 32, 3), i, dtype=np.uint8) for i in range(5)]
    avatar = avatar_type(opt, AvatarAssets(frames, frames, [(0, 0, 1, 1)] * 5))
    avatar.asr = asr(opt, avatar)
    avatar.asr.warm_up()

    def inference_batch(selections, features):
        time.sleep(infer_s)
        return [selection.assets.frames[selection.index] for selection in selections]

    avatar.inference_batch = inference_batch
    avatar.paste_back_frame = lambda frame, selection: frame.copy()
    avatar.infer_time = infer_s  # as measured on an earlier sentence
    return avatar


async def first_speech_latency(avatar, lead_in, send, video=None):
    """Return the first speech handoff latency, longest video hold, and speech frame."""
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
            frame = await player.video.recv()
            track = player.video
            if sent.is_set():
                held = max(held, time.time() - track._start - track.current_frame_count * VIDEO_PTIME)
            if video is not None:
                video.append(int(frame.to_ndarray(format='bgr24')[0, 0, 0]))

    async def first_speech():
        while True:
            frame = await player.audio.recv()
            if frame.to_ndarray().any() and sent.is_set():
                return time.perf_counter() - t0, frame

    video_task = asyncio.create_task(pull_video())
    audio = asyncio.create_task(first_speech())
    try:
        await lead_in
        t0 = time.perf_counter()
        await send()
        sent.set()
        latency, frame = await asyncio.wait_for(audio, 10)
        return latency, held, frame
    finally:
        video_task.cancel()
        audio.cancel()
        quit_event.set()
        player.video.stop()
        player.audio.stop()


class IdleLatencyTest(unittest.IsolatedAsyncioTestCase):
    async def test_first_speech_waits_at_most_one_batch_after_idle_or_interrupt(self):
        rng = random.Random(51)
        cases = [dict(batch_size=batch_size, r=rng.choice((0, 2, 4)), infer_s=rng.uniform(0, .8) * batch_size * .04,
                      idle_s=rng.uniform(0, .3), length=rng.randint(1, 30), interrupt=i % 2 == 1)
                 for i, batch_size in enumerate(rng.randint(1, 4) for _ in range(12))]

        def make_avatar(case):
            # Keep host scheduling delays out of the render gate's inference estimate.
            class FixedInferenceAvatar(BaseAvatar):
                @property
                def infer_time(self):
                    return case['infer_s']

                @infer_time.setter
                def infer_time(self, _):
                    pass

            return fake_session(FakeASR, case['batch_size'], case['infer_s'], 0, case['r'], FixedInferenceAvatar)

        async def check(case, avatar):
            batches_at_send = 0
            video_ahead = 0
            video = []
            pcm = np.full(avatar.chunk, .5, dtype=np.float32)

            async def send():
                nonlocal batches_at_send, video_ahead
                with avatar.asr.batch_lock:
                    batches_at_send = avatar.asr.batches_started
                    video_ahead = batches_at_send * case['batch_size'] - len(video)
                    for _ in range(case['length']):
                        avatar.put_audio_frame(pcm, {})

            async def interrupt_talk():
                for _ in range(100):
                    avatar.put_audio_frame(np.full(avatar.chunk, .25, dtype=np.float32), {})
                await asyncio.sleep(case['idle_s'])
                avatar.flush_talk()

            lead_in = interrupt_talk() if case['interrupt'] else asyncio.sleep(case['idle_s'])
            _, _, reply = await first_speech_latency(avatar, lead_in, send, video)
            np.testing.assert_array_equal(reply.to_ndarray(), int(.5 * 32767))
            # Count the started batches, the ASR right context, and one new batch in audio slots.
            frames_per_batch = case['batch_size'] * 2
            reply_slot = reply.pts // avatar.chunk + 1
            self.assertLessEqual(reply_slot, (batches_at_send + 1) * frames_per_batch + case['r'], case)
            # Bound the backlog too, allowing a whole batch and one paced video frame.
            collect = frames_per_batch * .01
            gate = int(1 + (collect + case['infer_s']) * avatar.opt.fps)
            self.assertLessEqual(video_ahead, gate + case['batch_size'] + 1, case)
            self.assertEqual(video, [mirror_index(5, i) for i in range(len(video))], case)

        with patch.object(logger, 'info'):
            avatars = await asyncio.gather(*(asyncio.to_thread(make_avatar, case) for case in cases))
            await asyncio.gather(*map(check, cases, avatars))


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
                    latency, held, _ = await first_speech_latency(avatar, lead_in, lambda: say(trial, 1))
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
