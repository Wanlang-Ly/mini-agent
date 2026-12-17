"""会话管理：多会话隔离、切换、续聊与本地 JSON 持久化。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import PROJECT_ROOT
from .loop import AgentLoop, LoopResult
from .messages import Message, message_from_dict

DEFAULT_STORAGE_PATH = PROJECT_ROOT / "data" / "sessions.json"


@dataclass
class Session:
    """一个独立会话：自己的消息历史和待办列表。"""

    id: str
    messages: list[Message] = field(default_factory=list)
    todos: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "messages": [message.to_dict() for message in self.messages],
            "todos": list(self.todos),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Session":
        return cls(
            id=data["id"],
            messages=[message_from_dict(item) for item in data.get("messages", [])],
            todos=list(data.get("todos", [])),
        )


class SessionManager:
    """管理多个会话，并把会话记录保存到本地 JSON 文件。"""

    def __init__(self, storage_path: str | Path | None = None) -> None:
        self.storage_path = (
            Path(storage_path) if storage_path is not None else DEFAULT_STORAGE_PATH
        )
        self._sessions: dict[str, Session] = {}
        self.current_session_id: str | None = None
        self._load()

    def _load(self) -> None:
        if not self.storage_path.exists():
            return
        try:
            data = json.loads(self.storage_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            raise ValueError(f"会话文件读取失败：{self.storage_path}（{exc}）") from exc
        if not isinstance(data, dict) or not isinstance(data.get("sessions"), dict):
            raise ValueError(f"会话文件格式不正确：{self.storage_path}")
        try:
            for session_id, raw in data["sessions"].items():
                session = Session.from_dict(raw)
                self._sessions[session_id] = session
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"会话文件内容不完整：{self.storage_path}") from exc

    def save(self) -> None:
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "sessions": {
                session_id: session.to_dict()
                for session_id, session in self._sessions.items()
            }
        }
        text = json.dumps(payload, ensure_ascii=False, indent=2)
        self.storage_path.write_text(text, encoding="utf-8")

    def _next_session_id(self) -> str:
        index = 1
        while f"session-{index}" in self._sessions:
            index += 1
        return f"session-{index}"

    def create_session(self) -> Session:
        session = Session(id=self._next_session_id())
        self._sessions[session.id] = session
        self.current_session_id = session.id
        self.save()
        return session

    def list_sessions(self) -> list[Session]:
        return list(self._sessions.values())

    def get_session(self, session_id: str) -> Session:
        session = self._sessions.get(session_id)
        if session is None:
            raise KeyError(f"会话不存在：{session_id}")
        return session

    def switch_session(self, session_id: str) -> Session:
        session = self.get_session(session_id)
        self.current_session_id = session.id
        return session

    @property
    def current_session(self) -> Session | None:
        if self.current_session_id is None:
            return None
        return self._sessions.get(self.current_session_id)

    def chat(self, session_id: str, user_input: str, loop: AgentLoop) -> LoopResult:
        """在指定会话里继续聊一轮，并把更新后的消息和待办保存到本地。"""
        session = self.get_session(session_id)
        result = loop.run(user_input, history=session.messages, session=session)
        session.messages = result.messages
        self.save()
        return result
