import asyncio
import io
import json
import random
import tempfile
import unittest
from pathlib import Path
from queue import Queue
from unittest.mock import Mock, patch

import cv2
import numpy as np
import soundfile as sf
from aiohttp import FormData, WSMsgType, web
from aiohttp.test_utils import TestClient, TestServer

from avatars.base_avatar import AudioFrameData
from server.routes import session_manager, setup_routes
from test_actions import render_batches
from test_interrupt_epoch import avatar_session, sse_events
from test_ws_audio import packets_for
from utils.logger import logger


def image(value):
    return np.full((32, 32, 3), value, dtype=np.uint8)


def render(avatar, batches):
    def steps():
        for batch in batches:
            for pair in batch:
                for frame in pair:
                    avatar.asr.output_queue.put(frame)
            avatar.asr.feat_queue.put(None)
            yield False
            avatar.process_frames(Mock(**{'is_set.side_effect': [False] * len(batch) + [True]}))

    render_batches(avatar, steps())


def pair(speaking):
    return [AudioFrameData(np.zeros(320, dtype=np.float32), type=int(not speaking)) for _ in range(2)]


class LiveVisualTest(unittest.TestCase):
    def test_home_pose_rotation_and_legacy_reset(self):
        rng = random.Random(829)
        frames = [image(i) for i in range(60)]
        with tempfile.TemporaryDirectory() as directory, patch.object(logger, 'info'):
            for batch_size in (1, 2, 4):
                for homes in ([], sorted(rng.sample(range(15), 4))):
                    path = Path(directory) / 'home_frames.json'
                    if homes:
                        path.write_text(json.dumps(homes), encoding='utf-8')
                    else:
                        path.unlink(missing_ok=True)
                    with patch('avatars.base_avatar.Path', return_value=path):
                        avatar = avatar_session(batch_size, avatar_id='host', frames=frames)
                    avatar.custom_img_cycle[1] = [image(200)]
                    avatar.custom_index[1] = 0
                    avatar.inference_batch = lambda selections, _: [
                        frame.assets.frames[frame.index] for frame in selections
                    ]
                    avatar.paste_back_frame = lambda result, _: result.copy()
                    avatar.output = Mock()
                    expected, batches = [], []
                    starts = homes or [0]
                    for i in range(12):
                        for _ in range(rng.randint(1, 3)):
                            batches.append([pair(False)] * batch_size)
                            expected += [200] * batch_size
                        start = starts[i % len(starts)]
                        for j in range(rng.randint(1, 3)):
                            batches.append([pair(True)] * batch_size)
                            expected += list(range(start + j * batch_size, start + (j + 1) * batch_size))
                    render(avatar, batches)
                    self.assertEqual([int(call.args[0][31, 0, 0]) for call in avatar.output.push_video_frame.call_args_list], expected)

    def test_transitions_use_output_frame_count_and_keep_hard_cut_at_zero(self):
        rng = random.Random(830)
        idle, talking = 20, 220
        with patch.object(logger, 'info'):
            for duration in (None, 0, 200, 21, 41, *(rng.randint(1, 280) for _ in range(10))):
                count = max(1, ((duration or 0) + 39) // 40)
                phases = [False] + [True] * (count + 1) + [False] * (count + 1)
                avatar = avatar_session(len(phases), **({} if duration is None else {'transition_ms': duration}))
                avatar.custom_img_cycle[1] = [image(idle)]
                avatar.custom_index[1] = 0
                avatar.inference_batch = lambda selections, _: [image(talking) for _ in selections]
                avatar.output = Mock()
                submitted = []
                avatar.output.push_video_frame.side_effect = lambda frame, _: submitted.append(frame.copy())
                render(avatar, [[pair(speaking) for speaking in phases]])
                expected = ([idle] + [round(idle + (talking - idle) * i / count) for i in range(1, count + 1)]
                            + [talking] + [round(talking - (talking - idle) * i / count) for i in range(1, count + 1)]
                            + [idle])
                self.assertEqual(len(submitted), len(expected))
                self.assertEqual(avatar.output.push_audio_frame.call_count, 2 * len(expected))
                legacy_idle = image(idle)
                for actual, value in zip(submitted, expected, strict=True):
                    frame = legacy_idle if not duration and value == idle else image(value)
                    cv2.putText(frame, 'LiveTalking', (10, 20), cv2.FONT_HERSHEY_SIMPLEX, .3, (128, 128, 128), 1)
                    np.testing.assert_array_equal(actual, frame)

    def test_pending_quiet_audio_stays_on_base_and_interrupt_discards_it(self):
        avatar = avatar_session(trim_silence=True, frames=[image(80)])
        avatar.custom_img_cycle[1] = [image(20)]
        avatar.custom_index[1] = 0
        avatar.inference_batch = Mock(side_effect=lambda *_: [image(220)])
        avatar.output = Mock()
        messages = Queue()
        avatar.add_msgqueue(messages)
        start = dict(_epoch=avatar.epoch, _sentence=object(), status='start', text='old')
        voiced = np.full(320, .25, dtype=np.float32)
        quiet = np.full(320, .001, dtype=np.float32)
        with patch.object(logger, 'info'):
            avatar.put_audio_frame(voiced, start)
            for _ in range(8):
                avatar.put_audio_frame(quiet, {'_epoch': start['_epoch'], '_sentence': start['_sentence']})
            render(avatar, ([[avatar.asr.get_audio_frame(), avatar.asr.get_audio_frame()]] for _ in range(3)))
            self.assertEqual(avatar.inference_batch.call_count, 2)
            self.assertTrue(avatar.is_speaking())
            self.assertEqual([int(call.args[0][31, 0, 0]) for call in avatar.output.push_video_frame.call_args_list], [220, 220, 80])
            audio, event = avatar.output.push_audio_frame.call_args_list[0].args
            avatar.handoff_audio(audio, event)
            avatar.flush_talk()
            avatar.put_audio_frame(voiced, dict(start, status='end'))
            self.assertTrue(avatar.asr.queue.empty())
            np.testing.assert_array_equal(avatar.handoff_audio(audio, event), 0)
            self.assertEqual(sse_events(messages), [{'text': 'old', 'status': 'start'},
                                                    {'text': 'old', 'status': 'end', 'interrupted': True}])
            render(avatar, [[[avatar.asr.get_audio_frame(), avatar.asr.get_audio_frame()]]])
            self.assertFalse(avatar.is_speaking())
            self.assertEqual(int(avatar.output.push_video_frame.call_args.args[0][31, 0, 0]), 20)
            avatar.put_audio_frame(voiced, dict(_sentence=object(), text='new', status='start', _ends_sentence=True))
            self.assertEqual(handoff(avatar), pcm([8192]))
            self.assertEqual(sse_events(messages), [{'text': 'new', 'status': status} for status in ('start', 'end')])


def pcm(values):
    return np.repeat(np.asarray(values, dtype='<i2'), 320).tobytes()


def handoff(avatar):
    frames = []
    while not avatar.asr.queue.empty():
        frame = avatar.asr.queue.get_nowait()
        audio = avatar.handoff_audio(frame.data, frame.userdata)
        frames.append((audio * 32768).astype('<i2').tobytes())
    return b''.join(frames)


class TrimSilenceTest(unittest.IsolatedAsyncioTestCase):
    async def test_websocket_preserves_speech_pauses_and_marker_pairs_across_random_packets(self):
        rng = random.Random(831)
        avatar = avatar_session(trim_silence=True)
        messages = Queue()
        avatar.add_msgqueue(messages)
        app = web.Application()
        setup_routes(app)
        with patch.object(session_manager, 'sessions', {'test': avatar}), patch.object(logger, 'info'):
            async with (TestClient(TestServer(app)) as client,
                        client.ws_connect('/ws/audio?sessionid=test', autoping=False) as ws,
                        client.get('/sse?sessionid=test') as sse):
                async def sync():
                    await ws.ping(b'drain')
                    self.assertEqual((await ws.receive(timeout=1)).type, WSMsgType.PONG)

                for ident in range(42):
                    leading = [rng.randint(-90, 90) for _ in range(rng.randrange(10))]
                    middle = [rng.randint(-90, 90) for _ in range(rng.randrange(10))]
                    trailing = [rng.randint(-90, 90) for _ in range(rng.randrange(10))]
                    first = [rng.randrange(1024, 16000) for _ in range(rng.randint(1, 4))]
                    last = [-rng.randrange(1024, 16000) for _ in range(rng.randint(1, 4))]
                    sent_before_end = None
                    if ident == 0:
                        source, expected = [], [0]
                    elif ident == 1:
                        source, expected = first[:1], first[:1]
                    elif ident == 2:
                        source, expected = leading + [0] + trailing, [0]
                    else:
                        source = leading + first + middle + last + trailing
                        expected = first + middle + last + trailing[:3]
                        sent_before_end = pcm(first + middle[:2])
                    data = dict(id=ident, text=f'sentence {ident}', action='wave')
                    await ws.send_json(dict(data, type='begin'))
                    early = b''
                    if sent_before_end is not None:
                        prefix = leading + first + middle
                        # Include one voiced frame because the WS rechunker keeps the last frame.
                        prefix_pcm = pcm(prefix) + pcm(last[:1])
                        for packet in packets_for(prefix_pcm, rng):
                            await ws.send_bytes(packet)
                        await sync()
                        early = handoff(avatar)
                        self.assertEqual(early, sent_before_end)
                        self.assertEqual(sse_events(messages), [dict(data, status='start')])
                        source = last[1:] + trailing
                    for packet in packets_for(pcm(source), rng):
                        await ws.send_bytes(packet)
                    await ws.send_json(dict(type='end', id=ident))
                    await sync()
                    self.assertEqual(early + handoff(avatar), pcm(expected))
                    statuses = ('end',) if early else ('start', 'end')
                    expected_events = [dict(data, status=status) for status in statuses]
                    self.assertEqual(sse_events(messages), expected_events)
                    if ident < 3:
                        for event in expected_events:
                            line = await asyncio.wait_for(sse.content.readuntil(b'\n\n'), 1)
                            self.assertEqual(json.loads(line.removeprefix(b'data: ')), event)

    async def test_upload_and_edge_tts_share_trimming_and_default_keeps_audio(self):
        values = [31] * 4 + [4000, -4000] + [42] * 7
        source = io.BytesIO()
        sf.write(source, np.frombuffer(pcm(values), dtype='<i2'), 16000, format='WAV')
        for trim in (False, True):
            avatar = avatar_session(trim_silence=trim)
            messages = Queue()
            avatar.add_msgqueue(messages)
            app = web.Application()
            setup_routes(app)
            expected = pcm([4000, -4000, 42, 42, 42] if trim else values)

            async def collect(*_):
                avatar.tts.input_stream.write(source.getvalue())

            with (patch.object(session_manager, 'sessions', {'test': avatar}), patch.object(logger, 'info'),
                  patch.object(avatar.tts, '_collect_audio', collect)):
                async with TestClient(TestServer(app)) as client:
                    form = FormData()
                    form.add_field('sessionid', 'test')
                    form.add_field('file', source.getvalue(), filename='test.wav')
                    async with client.post('/humanaudio', data=form) as response:
                        self.assertEqual((await response.json())['code'], 0)
                    self.assertEqual(handoff(avatar), expected)
                    self.assertEqual([event['status'] for event in sse_events(messages)], ['start', 'end'])
                    async with client.post('/human', json={'sessionid': 'test', 'type': 'echo', 'text': 'test'}) as response:
                        self.assertEqual((await response.json())['code'], 0)
                    await asyncio.to_thread(avatar.tts.process_tts, Mock(**{'is_set.side_effect': [False, True]}))
                    self.assertEqual(handoff(avatar), expected)
                    self.assertEqual(sse_events(messages), [{'status': status, 'text': 'test'} for status in ('start', 'end')])
