from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import estimate_tokens, extract_profile_updates
from model_provider import build_chat_model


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
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        if self.langchain_agent is not None:
            result = self.langchain_agent.invoke(
                {"messages": [{"role": "user", "content": message}]},
                config={"configurable": {"thread_id": thread_id}},
            )
            response = result["messages"][-1].content
            return {"response": response, "mode": "live"}
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return int(session.token_usage) if session else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return int(session.prompt_tokens_processed) if session else 0

    def compaction_count(self, thread_id: str) -> int:
        return 0

    def memory_file_size(self, user_id: str) -> int:
        return 0

    @staticmethod
    def _context_tokens(messages: list[dict[str, str]]) -> int:
        return sum(estimate_tokens(str(item.get("content", ""))) for item in messages)

    @staticmethod
    def _facts_from_thread(messages: list[dict[str, str]]) -> dict[str, str]:
        facts: dict[str, str] = {}
        for item in messages:
            if item.get("role") != "user":
                continue
            updates = extract_profile_updates(str(item.get("content", "")))
            if updates:
                facts.update(updates)
        return facts

    @staticmethod
    def _answer_from_facts(message: str, facts: dict[str, str]) -> str:
        low = (message or "").casefold()
        answers: list[str] = []

        if "tên" in low:
            answers.append(
                f"Tên bạn là {facts['name']}." if facts.get("name")
                else "Mình chưa biết tên bạn trong thread này."
            )
        if any(cue in low for cue in ("ở đâu", "nơi ở", "sống", "đang ở", "còn ở", "ở ")):
            answers.append(
                f"Nơi ở hiện tại là {facts['location']}." if facts.get("location")
                else "Mình chưa biết nơi ở của bạn trong thread này."
            )
        if any(cue in low for cue in ("nghề", "làm gì", "công việc")):
            answers.append(
                f"Nghề hiện tại là {facts['profession']}." if facts.get("profession")
                else "Mình chưa biết nghề của bạn trong thread này."
            )
        if any(cue in low for cue in ("style", "trả lời")):
            answers.append(
                f"Style bạn thích là {facts['response_style']}." if facts.get("response_style")
                else "Mình chưa biết style trả lời bạn thích trong thread này."
            )
        if "uống" in low:
            answers.append(
                f"Đồ uống yêu thích là {facts['favorite_drink']}." if facts.get("favorite_drink")
                else "Mình chưa biết đồ uống yêu thích của bạn trong thread này."
            )
        if "ăn" in low:
            answers.append(
                f"Món ăn yêu thích là {facts['favorite_food']}." if facts.get("favorite_food")
                else "Mình chưa biết món ăn yêu thích của bạn trong thread này."
            )
        if any(cue in low for cue in ("nuôi", "con gì", "thú cưng")):
            answers.append(
                f"Bạn nuôi {facts['pet']}." if facts.get("pet")
                else "Mình chưa biết bạn nuôi con gì trong thread này."
            )
        if not answers:
            answers.append("Mình đã ghi nhận thông tin trong thread hiện tại.")
        return " ".join(answers)

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        prompt_tokens = self._context_tokens(session.messages)
        session.prompt_tokens_processed += prompt_tokens

        facts = self._facts_from_thread(session.messages)
        response = self._answer_from_facts(message, facts)

        session.messages.append({"role": "assistant", "content": response})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        return {"response": response, "prompt_tokens": prompt_tokens}

    def _maybe_build_langchain_agent(self):
        raise NotImplementedError
