"""Thread-safe, user-and-session-isolated conversation history manager with pagination."""

from datetime import datetime, timezone
import threading
import uuid

from backend.models.schemas import ChatMessageSchema, SourceCitation

DEFAULT_MAX_MESSAGES_PER_SESSION = 100
DEFAULT_CONTEXT_TURNS = 6
DEFAULT_USER_ID = "default"


class ConversationManager:
    """Maintains strictly isolated per-(user_id, session_id) chat histories in memory."""

    def __init__(
        self,
        max_messages_per_session: int = DEFAULT_MAX_MESSAGES_PER_SESSION,
        context_window_messages: int = DEFAULT_CONTEXT_TURNS,
    ) -> None:
        if max_messages_per_session <= 0:
            raise ValueError("max_messages_per_session must be positive.")
        if context_window_messages < 0:
            raise ValueError("context_window_messages must be non-negative.")

        self.max_messages_per_session = max_messages_per_session
        self.context_window_messages = context_window_messages
        self._lock = threading.RLock()
        self._sessions: dict[tuple[str, str], list[ChatMessageSchema]] = {}

    @staticmethod
    def _key(session_id: str | None, user_id: str | None = None) -> tuple[str, str]:
        uid = (user_id or DEFAULT_USER_ID).strip() or DEFAULT_USER_ID
        sid = (session_id or "default").strip() or "default"
        return (uid, sid)

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        sources: list[SourceCitation] | None = None,
        insufficient_context: bool = False,
        document_id_filter: str | None = None,
        mode: str = "standard_rag",
        agent_details: dict | None = None,
        *,
        user_id: str = DEFAULT_USER_ID,
    ) -> ChatMessageSchema:
        """Append a user or assistant message scoped strictly to (user_id, session_id)."""
        key = self._key(session_id, user_id)
        resolved_mode = "multi_agent" if mode == "multi_agent" else "standard_rag"
        message = ChatMessageSchema(
            message_id=str(uuid.uuid4()),
            role="user" if role == "user" else "assistant",
            content=content,
            timestamp=datetime.now(timezone.utc),
            sources=list(sources or []),
            insufficient_context=insufficient_context,
            document_id_filter=document_id_filter,
            mode=resolved_mode,
            agent_details=agent_details,
        )

        with self._lock:
            history = self._sessions.setdefault(key, [])
            history.append(message)
            if len(history) > self.max_messages_per_session:
                del history[: len(history) - self.max_messages_per_session]

        return message

    def get_history(
        self,
        session_id: str,
        *,
        user_id: str = DEFAULT_USER_ID,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[ChatMessageSchema]:
        """Return stored messages for (user_id, session_id) with optional pagination."""
        key = self._key(session_id, user_id)
        with self._lock:
            all_msgs = list(self._sessions.get(key, []))
        if limit is None:
            return all_msgs[offset:] if offset > 0 else all_msgs
        return all_msgs[offset : offset + limit]

    def count_history(self, session_id: str, *, user_id: str = DEFAULT_USER_ID) -> int:
        key = self._key(session_id, user_id)
        with self._lock:
            return len(self._sessions.get(key, []))

    def get_recent_context(
        self,
        session_id: str,
        *,
        user_id: str = DEFAULT_USER_ID,
    ) -> list[dict[str, str]]:
        """Return recent messages formatted for follow-up pronoun/context resolution only."""
        if self.context_window_messages == 0:
            return []

        key = self._key(session_id, user_id)
        with self._lock:
            messages = self._sessions.get(key, [])[-self.context_window_messages :]
            return [{"role": msg.role, "content": msg.content} for msg in messages]

    def clear_history(
        self,
        session_id: str,
        *,
        user_id: str = DEFAULT_USER_ID,
    ) -> int:
        """Clear all messages for one (user_id, session_id) without affecting any other user/session."""
        key = self._key(session_id, user_id)
        with self._lock:
            removed = len(self._sessions.get(key, []))
            self._sessions.pop(key, None)
            return removed
