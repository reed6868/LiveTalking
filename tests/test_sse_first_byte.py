import asyncio
import unittest
from unittest.mock import patch

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from server.routes import session_manager, setup_routes
from test_interrupt_epoch import avatar_session

class SSEFirstByteTest(unittest.IsolatedAsyncioTestCase):
    async def test_comment_arrives_before_any_event(self):
        # Proxies such as Cloudflare hold headers until the first body bytes,
        # so /sse must emit the SSE comment before waiting for an event.
        avatar = avatar_session()
        app = web.Application()
        setup_routes(app)
        with patch.object(session_manager, 'sessions', {'test': avatar}):
            async with TestClient(TestServer(app)) as client:
                async with client.get('/sse?sessionid=test') as response:
                    self.assertEqual(response.status, 200)
                    head = await asyncio.wait_for(response.content.readuntil(b'\n\n'), 1)
                    self.assertTrue(head.startswith(b':'))

                    avatar.send_msg('{"status": "start", "id": 7}')
                    event = await asyncio.wait_for(response.content.readuntil(b'\n\n'), 1)
                    self.assertEqual(event, b'data: {"status": "start", "id": 7}\n\n')
