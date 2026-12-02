"""Offline control agent: full history within a user/thread, no disk memory."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import estimate_tokens, extract_profile_updates, offline_response, session_key


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self._thread_keys: dict[str, set[str]] = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        key = session_key(user_id, thread_id)
        self._thread_keys.setdefault(thread_id, set()).add(key)
        return self._reply_offline(key, message)

    def token_usage(self, thread_id: str) -> int:
        return sum(self.sessions[key].token_usage for key in self._thread_keys.get(thread_id, ()))

    def prompt_token_usage(self, thread_id: str) -> int:
        return sum(self.sessions[key].prompt_tokens_processed for key in self._thread_keys.get(thread_id, ()))

    def compaction_count(self, thread_id: str) -> int:
        return 0

    def memory_file_size(self, user_id: str) -> int:
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        state = self.sessions.setdefault(thread_id, SessionState())
        state.messages.append({'role': 'user', 'content': message})
        prompt_tokens = sum(estimate_tokens(msg['content']) for msg in state.messages)
        facts: dict[str, str] = {}
        for msg in state.messages:
            if msg['role'] == 'user':
                facts.update(extract_profile_updates(msg['content']))
        answer = offline_response(facts, message)
        state.messages.append({'role': 'assistant', 'content': answer})
        state.token_usage += estimate_tokens(message) + estimate_tokens(answer)
        state.prompt_tokens_processed += prompt_tokens
        return {'response': answer, 'prompt_tokens': prompt_tokens, 'mode': 'offline'}

    def _maybe_build_langchain_agent(self):
        """Live mode is an optional extension, not part of this submission."""
        raise RuntimeError('This lab implementation supports offline mode only.')
