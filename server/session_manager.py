###############################################################################
#  全局会话管理器 (Session Manager)
###############################################################################

import asyncio
import uuid
from enum import Enum, auto
from typing import Dict, Optional
from utils.logger import logger
from avatars.base_avatar import BaseAvatar


class MaxSessionError(Exception):
    """会话数达到上限时抛出"""
    pass

class DuplicateSessionError(ValueError):
    """The session ID already belongs to a session or a reservation."""


class _Reservation(Enum):
    BUILDING = auto()
    DISCARDED = auto()


def _rand_session_id() -> str:
    """生成 UUID session ID"""
    return str(uuid.uuid4())

class SessionManager:
    """
    全局数字人会话管理器。
    
    统一管理 avatar_sessions 生命周期，并在脱离 WebRTC 时依然保持服务可用。
    """
    _instance = None
    
    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if not hasattr(self, "initialized"):
            self.sessions: Dict[str, BaseAvatar | _Reservation] = {}
            self.build_session_fn = None
            self.max_session = 1   # default, override via set_max_session()
            self.initialized = True

    def set_max_session(self, n: int):
        """设置最大并发会话数"""
        self.max_session = max(1, n)

    def init_builder(self, build_session_fn):
        """配置用于构建 avatar_session 的工厂函数"""
        self.build_session_fn = build_session_fn
        
    def get_session(self, sessionid: str) -> Optional[BaseAvatar]:
        """获取已存活的会话"""
        session = self.sessions.get(sessionid)
        return None if isinstance(session, _Reservation) else session

    def has_session(self, sessionid: str) -> bool:
        """检查会话是否存在"""
        return self.get_session(sessionid) is not None

    def _check_admission(self, sessionid: str):
        if sessionid in self.sessions:
            raise DuplicateSessionError(f"Session {sessionid} already exists")
        if len(self.sessions) >= self.max_session:
            raise MaxSessionError(
                f"Maximum session limit reached ({len(self.sessions)}/{self.max_session})"
            )

    async def create_session(self, params: dict, sessionid: str = None) -> str:
        """
        在异步环境中创建一个新会话
        如果 sessionid 为 None，则自动生成。
        """
        if self.build_session_fn is None:
            raise Exception("SessionManager builder not initialized")
            
        if sessionid is None:
            sessionid = _rand_session_id()
            
        self._check_admission(sessionid)
        logger.info('Creating sessionid=%s, current session num=%d', sessionid, len(self.sessions))
        self.sessions[sessionid] = _Reservation.BUILDING
        try:
            build = asyncio.get_running_loop().run_in_executor(
                None, self.build_session_fn, sessionid, params
            )
        except BaseException:
            del self.sessions[sessionid]
            raise

        try:
            avatar_session = await asyncio.shield(build)
        except asyncio.CancelledError:
            self.remove_session(sessionid)
            build.add_done_callback(lambda done: self._discard_build(sessionid, done))
            raise
        except BaseException:
            del self.sessions[sessionid]
            raise

        if self.sessions[sessionid] is _Reservation.DISCARDED:
            self._discard_build(sessionid, build)
            raise asyncio.CancelledError
        self.sessions[sessionid] = avatar_session
        return sessionid

    def _discard_build(self, sessionid: str, build: asyncio.Future):
        try:
            if not build.cancelled() and build.exception() is None:
                self._cleanup_session(sessionid, build.result())
        finally:
            del self.sessions[sessionid]

    def add_session(self, sessionid: str, avatar_session: BaseAvatar):
        """同步添加静态或外部管理的会话（供非服务端入口调用）"""
        self._check_admission(sessionid)
        self.sessions[sessionid] = avatar_session

    def remove_session(self, sessionid: str):
        """销毁会话资源：置位 quit_event，级联停掉 render/推理/合帧/TTS 线程"""
        if sessionid not in self.sessions:
            return
        logger.info('Removing session %s', sessionid)
        if isinstance(self.sessions[sessionid], _Reservation):
            self.sessions[sessionid] = _Reservation.DISCARDED
            return
        self._cleanup_session(sessionid, self.sessions.pop(sessionid))

    def _cleanup_session(self, sessionid: str, avatar_session: BaseAvatar):
        try:
            try:
                avatar_session.flush_talk()
            finally:
                quit_event = getattr(avatar_session, 'quit_event', None)
                if quit_event is not None:
                    quit_event.set()
        except Exception:
            logger.exception('session %s cleanup error', sessionid)

# 单例抛出
session_manager = SessionManager()
