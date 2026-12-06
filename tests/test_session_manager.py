import asyncio
import importlib.util
import logging
import random
import sys
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import patch


def load_session_manager():
    path = Path(__file__).resolve().parents[1] / "server" / "session_manager.py"
    spec = importlib.util.spec_from_file_location("session_manager_under_test", path)
    module = importlib.util.module_from_spec(spec)
    avatar = types.SimpleNamespace(BaseAvatar=object)
    logger = types.SimpleNamespace(logger=logging.getLogger(__name__))
    with patch.dict(sys.modules, {"avatars.base_avatar": avatar, "utils.logger": logger}):
        spec.loader.exec_module(module)
    return module


sessions = load_session_manager()


class FakeAvatar:
    def __init__(self):
        self.cleanup = []
        self.quit_event = types.SimpleNamespace(set=lambda: self.cleanup.append("quit"))

    def flush_talk(self):
        self.cleanup.append("flush")


class Build:
    def __init__(self, kind):
        self.kind = kind
        self.loop = asyncio.get_running_loop()
        self.started = asyncio.Event()
        self.release = threading.Event()
        self.avatar = FakeAvatar()
        if kind == "fast":
            self.release.set()

    def run(self):
        self.loop.call_soon_threadsafe(self.started.set)
        if not self.release.wait(2):
            raise AssertionError("Test did not release builder")
        if self.kind == "fail":
            raise RuntimeError("build failed")
        return self.avatar


class SessionManagerTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        with patch.object(sessions.SessionManager, "_instance", None):
            self.manager = sessions.SessionManager()
        self.manager.init_builder(lambda sid, params: params["build"].run())

    async def test_random_session_lifecycles(self):
        rng = random.Random(4906)
        for limit in range(1, 4):
            with self.subTest(max_session=limit):
                await self.run_lifecycles(rng, limit)

    async def run_lifecycles(self, rng, limit):
        manager = self.manager
        manager.set_max_session(limit)
        ids = [str(i) for i in range(limit + 2)]
        pending = {}
        ready = {}
        removed = set()

        def check_registry():
            self.assertEqual(set(manager.sessions), pending.keys() | ready.keys())
            self.assertLessEqual(len(pending) + len(ready), limit)
            for sid in ids:
                self.assertIs(manager.get_session(sid), ready.get(sid))
                self.assertEqual(manager.has_session(sid), sid in ready)

        async def wait_for_release(sid):
            while sid in manager.sessions:
                await asyncio.sleep(0.001)

        async def settle(sid):
            build, task = pending.pop(sid)
            build.release.set()
            discarded = sid in removed or task.cancelled()
            if task.cancelled():
                await asyncio.wait_for(wait_for_release(sid), 1)
            elif build.kind == "fail":
                with self.assertRaisesRegex(RuntimeError, "build failed"):
                    await task
            elif discarded:
                with self.assertRaises(asyncio.CancelledError):
                    await task
            else:
                self.assertEqual(await task, sid)
                ready[sid] = build.avatar
            removed.discard(sid)
            expected = ["flush", "quit"] if discarded and build.kind != "fail" else []
            self.assertEqual(build.avatar.cleanup, expected)

        for _ in range(150):
            sid = rng.choice(ids)
            op = rng.choice(("fast", "slow", "fail", "cancel", "remove", "settle"))
            if op in ("fast", "slow", "fail"):
                build = Build(op)
                create = manager.create_session({"build": build}, sid)
                if sid in pending or sid in ready:
                    with self.assertRaises(sessions.DuplicateSessionError):
                        await create
                    self.assertFalse(build.started.is_set())
                elif len(pending) + len(ready) == limit:
                    with self.assertRaises(sessions.MaxSessionError):
                        await create
                    self.assertFalse(build.started.is_set())
                else:
                    self.addCleanup(build.release.set)
                    pending[sid] = build, asyncio.create_task(create)
                    await asyncio.wait_for(build.started.wait(), 1)
                    if op == "fast":
                        await settle(sid)
            elif op == "cancel" and sid in pending:
                build, task = pending[sid]
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                self.assertEqual(build.avatar.cleanup, [])
            elif op == "remove":
                manager.remove_session(sid)
                if sid in pending:
                    removed.add(sid)
                    self.assertEqual(pending[sid][0].avatar.cleanup, [])
                elif sid in ready:
                    self.assertEqual(ready.pop(sid).cleanup, ["flush", "quit"])
            elif op == "settle" and sid in pending:
                await settle(sid)
            check_registry()

        for sid in list(pending):
            await settle(sid)
            check_registry()
        self.assertEqual(manager.sessions, ready)
        for sid in ready:
            manager.remove_session(sid)
        self.assertEqual(manager.sessions, {})

    def test_direct_add_obeys_admission(self):
        avatar = FakeAvatar()
        self.manager.add_session("0", avatar)
        with self.assertRaises(sessions.DuplicateSessionError):
            self.manager.add_session("0", FakeAvatar())
        with self.assertRaises(sessions.MaxSessionError):
            self.manager.add_session("1", FakeAvatar())
        self.assertIs(self.manager.get_session("0"), avatar)
