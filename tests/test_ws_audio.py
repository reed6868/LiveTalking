import asyncio
import json
import random
import unittest
from queue import Queue
from unittest.mock import patch

import numpy as np
from aiohttp import WSMsgType, web
from aiohttp.test_utils import TestClient, TestServer

from server.routes import _rechunk_pcm, session_manager, setup_routes
from test_interrupt_epoch import avatar_session, sse_events
from utils.logger import logger


def packets_for(pcm, rng):
    packets = []
    while pcm:
        size = rng.randint(1, 1000)
        packets.append(pcm[:size])
        pcm = pcm[size:]
    return packets


def padded_pcm(pcm):
    pcm = pcm[:len(pcm) // 2 * 2]
    return pcm.ljust((len(pcm) + 639) // 640 * 640, b'\x00')


class PCMRechunkTest(unittest.TestCase):
    def test_random_packet_boundaries_preserve_samples(self):
        rng = random.Random(44914)
        sizes = [0, 1, 2, 639, 640, 641, 642, 1279, 1280, 1281]
        sizes += [rng.randrange(10000) for _ in range(100)]
        for size in sizes:
            pcm = rng.randbytes(size)
            packets = [bytes([byte]) for byte in pcm] if size in (640, 641) else packets_for(pcm, rng)
            pending = b''
            frames = []
            consumed = 0
            for packet in packets:
                ready, pending = _rechunk_pcm(pending + packet)
                frames.extend(ready)
                consumed += len(packet)
                self.assertEqual(len(frames), max(0, consumed // 640 - 1))
                self.assertLess(len(pending), 1280)
            ready, pending = _rechunk_pcm(pending, end=True)
            frames.extend(ready)
            self.assertEqual(pending, b'')
            self.assertTrue(all(len(frame) == 640 for frame in frames))
            self.assertEqual(b''.join(frames), padded_pcm(pcm))


class WSAudioTest(unittest.IsolatedAsyncioTestCase):
    async def test_route_streams_pcm_and_pairs_events_across_interrupts(self):
        rng = random.Random(44915)
        avatar = avatar_session()
        messages = Queue()
        avatar.add_msgqueue(messages)
        app = web.Application()
        setup_routes(app)

        def drain_frames():
            return [avatar.asr.queue.get_nowait() for _ in range(avatar.asr.queue.qsize())]

        def handoff(frames):
            pcm = []
            for frame in frames:
                self.assertEqual(frame.data.shape, (320,))
                self.assertEqual(frame.data.dtype, np.float32)
                audio = avatar.handoff_audio(frame.data, frame.userdata)
                pcm.append((audio * 32768).astype('<i2').tobytes())
            return b''.join(pcm)

        async def sync(ws):
            await ws.ping(b'drain')
            pong = await ws.receive(timeout=1)
            self.assertEqual((pong.type, pong.data), (WSMsgType.PONG, b'drain'))

        path = '/ws/audio?sessionid=test'
        with (patch.object(session_manager, 'sessions', {'test': avatar}),
              patch.object(logger, 'info'), patch.object(logger, 'warning') as warn):
            async with TestClient(TestServer(app)) as client:
                async with client.ws_connect('/ws/audio?sessionid=missing') as ws:
                    close = await ws.receive(timeout=1)
                    self.assertEqual((close.type, close.data), (WSMsgType.CLOSE, 4404))

                odd_ends = 0
                async with client.ws_connect(path, autoping=False) as ws:
                    sizes = [0, 1, 2, 639, 640, 641, 642, 1279, 1280, 1281]
                    sizes += [rng.randrange(6000) for _ in range(40)]
                    for ident, size in enumerate(sizes):
                        data = dict(id=ident, text=f'sentence {ident}', action=rng.choice([None, 'wave']))
                        pcm = rng.randbytes(size)
                        packets = packets_for(pcm, rng)
                        cut = rng.randrange(len(packets) + 1) if ident >= 10 and rng.random() < .65 else None
                        await ws.send_json(dict(data, type='begin'))
                        for packet in packets[:cut]:
                            await ws.send_bytes(packet)
                        await sync(ws)
                        queued = drain_frames()
                        received = sum(map(len, packets[:cut]))
                        self.assertEqual(len(queued), max(0, received // 640 - 1))
                        start = dict(data, status='start')
                        end = dict(data, status='end')
                        if cut is None:
                            self.assertEqual(handoff(queued), pcm[:640 * len(queued)])
                            self.assertEqual(sse_events(messages), [start] if queued else [])
                            await ws.send_json(dict(type='end', id=ident))
                            await sync(ws)
                            expected = padded_pcm(pcm)
                            self.assertEqual(handoff(drain_frames()), expected[640 * len(queued):])
                            expected_events = [end] if queued else [start, end] if expected else []
                            self.assertEqual(sse_events(messages), expected_events)
                            odd_ends += size % 2
                            continue

                        played = rng.randrange(len(queued) + 1)
                        self.assertEqual(handoff(queued[:played]), pcm[:640 * played])
                        async with client.post('/interrupt_talk', json={'sessionid': 'test'}) as response:
                            self.assertEqual(await response.json(), {'code': 0, 'msg': 'ok'})
                        self.assertEqual(handoff(queued[played:]), bytes(640 * (len(queued) - played)))
                        self.assertEqual(sse_events(messages), [start, dict(end, interrupted=True)] if played else [])
                        for packet in packets[cut:]:
                            await ws.send_bytes(packet)
                        if rng.choice([True, False]):
                            await ws.send_json(dict(type='end', id=ident))
                        await sync(ws)
                        self.assertEqual(drain_frames(), [])
                        self.assertEqual(sse_events(messages), [])
                    self.assertEqual(warn.call_count, odd_ends)
                    warn.assert_called_with('Discarding odd trailing PCM byte in session %s', 'test')

                    data = dict(id='disconnect', text='truncated', action='wave')
                    pcm = rng.randbytes(1301)
                    await ws.send_json(dict(data, type='begin'))
                    await ws.send_bytes(pcm)
                    await sync(ws)
                    self.assertEqual(handoff(drain_frames()), pcm[:640])
                    self.assertEqual(sse_events(messages), [dict(data, status='start')])
                self.assertEqual(handoff(drain_frames()), pcm[640:1280])
                self.assertEqual(sse_events(messages), [dict(data, status='end')])

                async with (client.get('/sse?sessionid=test') as sse,
                            client.ws_connect(path, autoping=False) as ws):
                    data = dict(id='one-frame', text='hello', action='wave')
                    await ws.send_json(dict(data, type='begin'))
                    await ws.send_bytes(pcm[:640])
                    await ws.send_json(dict(type='end', id=data['id']))
                    await sync(ws)
                    self.assertEqual(handoff(drain_frames()), pcm[:640])
                    for status in ('start', 'end'):
                        event = await asyncio.wait_for(sse.content.readuntil(b'\n\n'), 1)
                        while not event.startswith(b'data: '):
                            event = await asyncio.wait_for(sse.content.readuntil(b'\n\n'), 1)
                        self.assertEqual(json.loads(event.removeprefix(b'data: ')), dict(data, status=status))
                    await ws.send_json(dict(type='end', id=data['id']))
                    close = await ws.receive(timeout=1)
                    self.assertEqual((close.type, close.data), (WSMsgType.CLOSE, 1008))

    async def test_ws_interrupt_flushes_its_sentence_in_message_order(self):
        avatar = avatar_session()
        messages = Queue()
        avatar.add_msgqueue(messages)
        app = web.Application()
        setup_routes(app)
        old, new = b'\x01\x10' * 1600, b'\x02\x20' * 640
        with (patch.object(session_manager, 'sessions', {'test': avatar}), patch.object(logger, 'info')):
            async with TestClient(TestServer(app)) as client:
                async with client.ws_connect('/ws/audio?sessionid=test', autoping=False) as ws:
                    await ws.send_json(dict(type='begin', id=1, text='old', action=None))
                    await ws.send_bytes(old)
                    await ws.send_json(dict(type='interrupt'))
                    await ws.send_json(dict(type='begin', id=2, text='new', action=None))
                    await ws.send_bytes(new)
                    await ws.send_json(dict(type='end', id=2))
                    await ws.ping(b'drain')
                    pong = await ws.receive(timeout=1)
                    self.assertEqual((pong.type, pong.data), (WSMsgType.PONG, b'drain'))
        frames = [avatar.asr.queue.get_nowait() for _ in range(avatar.asr.queue.qsize())]
        played = b''.join((avatar.handoff_audio(frame.data, frame.userdata) * 32768).astype('<i2').tobytes()
                          for frame in frames)
        self.assertEqual(played, new)
        self.assertEqual([(e['id'], e['status']) for e in sse_events(messages)], [(2, 'start'), (2, 'end')])
