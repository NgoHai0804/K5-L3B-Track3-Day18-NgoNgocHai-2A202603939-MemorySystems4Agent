from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates_with_confidence,
)
from model_provider import build_chat_model


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self.langchain_agent = None
        self.turn_index = 0
        self.fact_last_seen: dict[str, int] = {}
        self.decay_window = int(getattr(self.config, "decay_window", 0) or 0)

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        if self.langchain_agent is not None:
            result = self.langchain_agent.invoke(
                {"messages": [{"role": "user", "content": message}]},
                config={"configurable": {"thread_id": thread_id}},
            )
            response = result["messages"][-1].content
            return {"response": response, "mode": "live"}
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return int(self.thread_tokens.get(thread_id, 0))

    def prompt_token_usage(self, thread_id: str) -> int:
        return int(self.thread_prompt_tokens.get(thread_id, 0))

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return self.compact_memory.compaction_count(thread_id)

    @staticmethod
    def _merge_values(existing: str, new: str) -> str:
        seen: list[str] = []
        for chunk in f"{existing}, {new}".split(","):
            value = chunk.strip()
            if value and value.casefold() not in {item.casefold() for item in seen}:
                seen.append(value)
        return ", ".join(seen)

    def _persist_updates(self, user_id: str, updates: dict[str, str]) -> None:
        existing = self.profile_store.facts(user_id)
        for key in ("interests", "response_style"):
            if key in updates and existing.get(key):
                updates[key] = self._merge_values(existing[key], updates[key])
        if (
            "pet" in updates
            and existing.get("pet")
            and "tên" in existing["pet"].casefold()
            and "tên" not in updates["pet"].casefold()
        ):
            updates["pet"] = existing["pet"]
        self.profile_store.upsert_facts(user_id, updates)

    def _apply_decay(self, user_id: str, touched: set[str]) -> None:
        if self.decay_window <= 0:
            return
        facts = self.profile_store.facts(user_id)
        for key in list(facts):
            state_key = f"{user_id}::{key}"
            if key in touched:
                self.fact_last_seen[state_key] = self.turn_index
                continue
            last_seen = self.fact_last_seen.setdefault(state_key, self.turn_index)
            if self.turn_index - last_seen > self.decay_window:
                self.profile_store.upsert_fact(user_id, key, "")
                self.fact_last_seen.pop(state_key, None)
        for key in touched:
            self.fact_last_seen[f"{user_id}::{key}"] = self.turn_index

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        confidence = float(getattr(self.config, "confidence_threshold", 0.7))
        updates = {
            key: value
            for key, (value, score) in extract_profile_updates_with_confidence(message).items()
            if score >= confidence
        }

        self.turn_index += 1
        self._apply_decay(user_id, set(updates))
        if updates:
            self._persist_updates(user_id, updates)

        self.compact_memory.append(thread_id, "user", message)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        response = self._offline_response(user_id, thread_id, message)
        self.compact_memory.append(thread_id, "assistant", response)

        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0)
            + estimate_tokens(message)
            + estimate_tokens(response)
        )
        self.thread_prompt_tokens[thread_id] = (
            self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        )
        return {"response": response, "prompt_tokens": prompt_tokens}

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        profile = self.profile_store.read_text(user_id)
        context = self.compact_memory.context(thread_id)
        parts = [profile, str(context.get("summary", ""))]
        parts.extend(str(item.get("content", "")) for item in context.get("messages", []))
        return sum(estimate_tokens(part) for part in parts if part)

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        facts = self.profile_store.facts(user_id)
        low = (message or "").casefold()
        answers: list[str] = []

        if "tên" in low:
            answers.append(
                f"Tên bạn là {facts['name']}." if facts.get("name")
                else "Mình chưa có tên trong hồ sơ."
            )
        if any(cue in low for cue in ("ở đâu", "nơi ở", "nơi mình", "sống", "đang ở", "chỗ ở", "hiện ở", "còn ở", "ở ")):
            answers.append(
                f"Nơi ở hiện tại là {facts['location']}." if facts.get("location")
                else "Mình chưa có nơi ở trong hồ sơ."
            )
        if any(cue in low for cue in ("nghề", "làm gì", "công việc", "làm nghề")):
            answers.append(
                f"Nghề hiện tại là {facts['profession']}." if facts.get("profession")
                else "Mình chưa có nghề nghiệp trong hồ sơ."
            )
        if any(cue in low for cue in ("style", "trả lời")):
            answers.append(
                f"Style bạn thích là {facts['response_style']}." if facts.get("response_style")
                else "Mình chưa có style trả lời trong hồ sơ."
            )
        if "uống" in low:
            answers.append(
                f"Đồ uống yêu thích là {facts['favorite_drink']}." if facts.get("favorite_drink")
                else "Mình chưa có đồ uống yêu thích trong hồ sơ."
            )
        if "ăn" in low:
            answers.append(
                f"Món ăn yêu thích là {facts['favorite_food']}." if facts.get("favorite_food")
                else "Mình chưa có món ăn yêu thích trong hồ sơ."
            )
        if any(cue in low for cue in ("nuôi", "con gì", "thú cưng")):
            answers.append(
                f"Bạn nuôi {facts['pet']}." if facts.get("pet")
                else "Mình chưa có thông tin thú cưng trong hồ sơ."
            )
        if any(cue in low for cue in ("quan tâm", "sở thích", "mối quan tâm")):
            answers.append(
                f"Mối quan tâm kỹ thuật: {facts['interests']}." if facts.get("interests")
                else "Mình chưa có mối quan tâm kỹ thuật trong hồ sơ."
            )
        if not answers:
            answers.append("Mình đã ghi nhận thông tin trong hồ sơ.")
        return " ".join(answers)

    def _maybe_build_langchain_agent(self):
        raise NotImplementedError
