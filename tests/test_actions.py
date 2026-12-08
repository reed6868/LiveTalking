import asyncio
import json
import queue
import random
import tempfile
import unittest
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
from aiohttp import web
from aiohttp.test_utils import make_mocked_request

from avatars.base_avatar import AudioFrameData, AvatarAssets, AvatarFrame
from server import routes
from server.webrtc import AUDIO_TIME_BASE, VIDEO_TIME_BASE, HumanPlayer
from streamout.rtmp import RTMPOutput
from streamout.virtualcam import VirtualCamOutput
from test_interrupt_epoch import avatar_session, sse_events
from utils.logger import logger


def make_clip(tag, length):
    return AvatarAssets(
        [np.full((32, 32, 3), 10 * tag + i, dtype=np.uint8) for i in range(length)],
        [np.full((32, 32, 3), 50 + 10 * tag + i, dtype=np.uint8) for i in range(length)],
        [(31, 5 * tag + i) for i in range(length)],
    )


def render_batches(avatar, batches):
    ticks = iter(batches)
    avatar.inference(SimpleNamespace(is_set=lambda: next(ticks, True)))


class ActionClipsTest(unittest.TestCase):
    def test_action_frames_and_handoff_under_random_requests_and_interrupts(self):
        with patch.object(logger, 'info'), patch.object(logger, 'warning'):
            for seed, batch_size in [(2791, 1), (71, 2), (496, 3)]:
                with self.subTest(seed=seed, batch_size=batch_size), asyncio.Runner() as runner:
                    self.check_playback(seed, batch_size, runner)

    def check_playback(self, seed, batch_size, runner):
        rng = random.Random(seed)
        avatar = avatar_session(batch_size)
        clips = {'pick': (1, 5), 'show': (2, 2), 'point': (3, 1)}
        avatar.avatar = make_clip(0, 3)
        avatar.actions = {name: make_clip(*clip) for name, clip in clips.items()}
        avatar.inference_batch = lambda frames, features: [
            (int(frame.assets.inputs[frame.index][0, 0, 0]), feature)
            for frame, feature in zip(frames, features, strict=True)
        ]

        def paste(pred, frame):
            face_value, feature = pred
            if frame.action_name and feature == 9:
                raise ValueError('synthetic paste failure')
            image = frame.assets.frames[frame.index].copy()
            image[frame.assets.coords[frame.index]] = face_value + feature
            return image

        avatar.paste_back_frame = paste
        messages = queue.Queue()
        avatar.add_msgqueue(messages)
        player = HumanPlayer(avatar)
        player._start = lambda track: None
        available = 0
        plans = {}
        waiting = []
        video_number = 0
        starts = set()
        interrupted_frames = 0
        fallback_frames = 0
        cancelled_requests = 0
        idle_tick = 0
        video_pts = audio_pts = 0

        async def video_timestamp():
            return video_pts, VIDEO_TIME_BASE

        async def audio_timestamp():
            return audio_pts, AUDIO_TIME_BASE

        player.video.next_timestamp = video_timestamp
        player.audio.next_timestamp = audio_timestamp

        async def handoff(batch):
            nonlocal interrupted_frames, fallback_frames, idle_tick, video_pts, audio_pts
            for number, pair, feature in batch:
                name, index = plans.get(number, (None, 0))
                if name is None:
                    index = (0, 1, 2, 2, 1, 0)[idle_tick % 6]
                    idle_tick += 1
                else:
                    idle_tick = 0
                tag, length = clips[name] if name else (0, 3)
                action_events = []
                if name and index == 0:
                    starts.add(name)
                    action_events.append({'status': 'action_start', 'name': name})
                if name and index == length - 1:
                    action_events.append({'status': 'action_end', 'name': name})

                self.assertEqual(sse_events(messages), [])
                video_pts = number * 3600
                video = await player.video.recv()
                self.assertEqual(video.pts, video_pts)
                pixels = video.to_ndarray(format='bgr24')
                self.assertEqual(sse_events(messages), action_events)
                self.assertEqual(int(pixels[0, 0, 0]), 10 * tag + index)
                expected_row = np.full(32, 10 * tag + index, dtype=np.uint8)
                fresh = [frame.userdata.get('_epoch', avatar.epoch) == avatar.epoch for frame in pair]
                if all(fresh) and any(frame.type == 0 for frame in pair):
                    if name and feature == 9:
                        fallback_frames += 1
                    else:
                        expected_row[5 * tag + index] = 50 + 10 * tag + index + feature
                if name and not all(fresh):
                    interrupted_frames += 1
                np.testing.assert_array_equal(pixels[31, :, 0], expected_row)

                for i, (frame, is_fresh) in enumerate(zip(pair, fresh, strict=True)):
                    audio_pts = (2 * number + i) * 320
                    audio = await player.audio.recv()
                    self.assertEqual((audio.pts, audio.samples), (audio_pts, 320))
                    expected = (frame.data * 32767).astype(np.int16) if is_fresh else np.zeros(320)
                    np.testing.assert_array_equal(audio.to_ndarray()[0], expected)
                    sentence_events = []
                    if is_fresh and frame.userdata.get('status') == 'start':
                        sentence_events = [{'status': status, 'action': frame.userdata['action']}
                                           for status in ('start', 'end')]
                    self.assertEqual(sse_events(messages), sentence_events)

        def batches():
            nonlocal available, video_number, cancelled_requests
            for turn in range(250):
                batch = []
                captured = avatar.epoch
                if turn < 100 and rng.random() < 0.45:
                    name = rng.choice(list(clips))
                    self.assertTrue(avatar.request_action(name))
                    waiting.append((name, None))
                if turn < 100 and rng.random() < 0.19:
                    avatar.flush_talk()
                for _ in range(batch_size):
                    feature = rng.randrange(10)
                    pair = [AudioFrameData(np.zeros(320, dtype=np.float32), type=1) for _ in range(2)]
                    for i in range(2):
                        if turn >= 100 or rng.random() >= 0.39:
                            continue
                        event = {'_epoch': captured}
                        if rng.random() < 0.64:
                            name = rng.choice([*clips, 'missing'])
                            event.update(status='start', action=name, _ends_sentence=True)
                            if name in clips and captured == avatar.epoch:
                                waiting.append((name, captured))
                        signal = 0.25 if i == 0 else 0.5
                        pair[i] = AudioFrameData(np.full(320, signal, dtype=np.float32), userdata=event)
                    if video_number >= available:
                        before = len(waiting)
                        waiting[:] = [(name, epoch) for name, epoch in waiting if epoch in (None, avatar.epoch)]
                        cancelled_requests += before - len(waiting)
                        if waiting:
                            name, _ = waiting.pop(0)
                            length = clips[name][1]
                            available = video_number + length
                            plans.update({video_number + i: (name, i) for i in range(length)})
                    batch.append((video_number, pair, feature))
                    video_number += 1
                    for frame in pair:
                        avatar.asr.output_queue.put(frame)
                avatar.asr.feat_queue.put([feature for _, _, feature in batch])
                yield False
                if turn < 100 and rng.random() < 0.19:
                    avatar.flush_talk()
                avatar.process_frames(Mock(**{'is_set.side_effect': [False] * batch_size + [True]}))
                self.assertEqual(player.audio._queue.qsize(), 2 * batch_size)
                runner.run(handoff(batch))
                self.assertTrue(player.audio._queue.empty())
                self.assertTrue(player.video._queue.empty())
                if turn >= 100 and not waiting and available <= video_number:
                    break

        render_batches(avatar, batches())
        self.assertFalse(waiting)
        self.assertLessEqual(available, video_number)
        self.assertEqual(starts, set(clips))
        self.assertGreater(interrupted_frames, 0)
        self.assertGreater(fallback_frames, 0)
        self.assertGreater(cancelled_requests, 0)

    def test_loads_avatar_actions_and_routes_reject_unknown_names(self):
        avatar = avatar_session()
        avatar.opt.avatar_id = 'host'
        clip = make_clip(1, 2)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'data/avatars/host/actions'
            (root / 'pick').mkdir(parents=True)
            (root / 'notes.txt').touch()
            with patch('avatars.base_avatar.Path', side_effect=lambda relative: Path(directory) / relative):
                loader = Mock(return_value=clip)
                avatar.opt.avatar_id = 'without-actions'
                avatar.load_actions(loader)
                loader.assert_not_called()
                avatar.opt.avatar_id = 'host'
                avatar.load_actions(loader)
                loader.assert_called_once_with('host/actions/pick')
                loader.return_value = clip._replace(inputs=clip.inputs[:-1])
                with self.assertRaisesRegex(ValueError, 'Incompatible action clip'):
                    avatar.load_actions(loader)

        async def request(method, url, payload=None):
            req = make_mocked_request(method, url, app=app)
            req.json = AsyncMock(return_value=payload)
            match = await app.router.resolve(req)
            return json.loads((await match.handler(req)).text)

        app = web.Application()
        with patch('server.asr_server.is_funasr_available', return_value=False):
            routes.setup_routes(app)
        with patch.object(routes.session_manager, 'sessions', {'test': avatar}), asyncio.Runner() as runner:
            self.assertEqual(runner.run(request('GET', '/actions?sessionid=test'))['data'], ['pick'])
            self.assertNotEqual(runner.run(request('GET', '/actions?sessionid=missing'))['code'], 0)
            for name in ['missing', [], '../pick']:
                self.assertNotEqual(runner.run(request('POST', '/action', {'sessionid': 'test', 'name': name}))['code'], 0)
            self.assertTrue(avatar._action_requests.empty())
            self.assertEqual(runner.run(request('POST', '/action', {'sessionid': 'test', 'name': 'pick'}))['code'], 0)
            self.assertEqual(avatar._action_requests.get_nowait(), ('pick', None))

    def test_action_loader_rejects_random_frame_or_face_size_mismatches(self):
        rng = random.Random(9182)
        avatar = avatar_session()
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / 'data/avatars/host/actions/pick').mkdir(parents=True)
            with patch('avatars.base_avatar.Path', side_effect=lambda relative: Path(directory) / relative):
                avatar.opt.avatar_id = 'host'
                for _ in range(20):
                    length = rng.randint(1, 4)
                    frames = [np.zeros(avatar.avatar.frames[0].shape, np.uint8) for _ in range(length)]
                    inputs = [np.zeros(avatar.avatar.inputs[0].shape, np.uint8) for _ in range(length)]
                    broken = np.zeros((rng.choice([s for s in range(1, 80) if s != 32]),) * 2 + (3,), np.uint8)
                    if rng.random() < .5:
                        frames[rng.randrange(length)] = broken
                    else:
                        inputs[rng.randrange(length)] = broken
                    clip = AvatarAssets(frames, inputs, [(0, 0, 1, 1)] * length)
                    with self.assertRaisesRegex(ValueError, 'Incompatible action clip'):
                        avatar.load_actions(lambda _: clip)

    def test_action_temporarily_replaces_custom_audiotype_video(self):
        avatar = avatar_session()
        avatar.actions['pick'] = make_clip(1, 1)
        avatar.custom_img_cycle[2] = make_clip(7, 2).frames
        avatar.custom_index[2] = avatar.custom_audio_index[2] = 0
        avatar.custom_audio_cycle[2] = np.full(5 * 320 + 9, 0.5, dtype=np.float32)
        avatar.set_custom_state(2)
        avatar.output = Mock()

        def batches():
            for i in range(3):
                if i == 1:
                    avatar.request_action('pick')
                for _ in range(2):
                    avatar.asr.output_queue.put(avatar.asr.get_audio_frame())
                avatar.asr.feat_queue.put(None)
                yield False
                avatar.process_frames(Mock(**{'is_set.side_effect': [False, True]}))

        render_batches(avatar, batches())
        videos = avatar.output.push_video_frame.call_args_list
        self.assertEqual([call.args[0][0, 0, 0] for call in videos], [70, 10, 71])
        audio = [call.args[0] for call in avatar.output.push_audio_frame.call_args_list]
        self.assertEqual([len(frame) for frame in audio], [320] * 6)
        np.testing.assert_array_equal(np.concatenate(audio), np.pad(np.full(5 * 320 + 9, 16383), (0, 311)))

    def test_native_video_handoffs_emit_events_after_write(self):
        avatar = avatar_session()
        messages = queue.Queue()
        avatar.add_msgqueue(messages)
        clip = make_clip(1, 1)
        action = AvatarFrame(clip, 0, 'pick')
        expected = [{'status': status, 'name': 'pick'} for status in ('action_start', 'action_end')]

        rtmp = RTMPOutput(avatar.opt, avatar)
        rtmp.start()
        rtmp._streamer = Mock()
        rtmp._streamer.stream_frame.side_effect = lambda frame: self.assertEqual(sse_events(messages), [])
        rtmp._starttime = rtmp._totalframe = 0
        rtmp.push_video_frame(clip.frames[0], action)
        rtmp._streamer.stream_frame.assert_called_once()
        self.assertEqual(sse_events(messages), expected)

        avatar.actions['pick'] = clip
        avatar.quit_event = Event()
        webcam = VirtualCamOutput(avatar.opt, avatar)
        webcam._video_queue = queue.Queue(maxsize=1)
        webcam._video_thread = Mock()
        webcam._quit_event = Event()
        webcam._cam = Mock()
        webcam.push_video_frame(clip.frames[0], action)

        def send(frame):
            self.assertEqual(sse_events(messages), [])
            webcam._quit_event.set()

        webcam._cam.send.side_effect = send
        webcam._video_loop()
        self.assertEqual(sse_events(messages), expected)
