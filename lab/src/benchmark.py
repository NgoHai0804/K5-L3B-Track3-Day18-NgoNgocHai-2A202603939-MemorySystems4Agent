from __future__ import annotations

import json
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def recall_points(answer: str, expected: list[str]) -> float:
    expected_items = [_normalize(item) for item in (expected or []) if _normalize(item)]
    if not expected_items:
        return 0
    haystack = _normalize(answer)
    matched = sum(1 for item in expected_items if item in haystack)
    if matched == len(expected_items):
        return 1
    if matched > 0:
        return 0.5
    return 0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    coverage = recall_points(answer, expected)
    text = answer or ""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    has_structure = 1 if any(
        line.startswith(("-", "*")) or (line[:2].rstrip(".").isdigit() and line[:1].isdigit())
        for line in lines
    ) else 0
    concise = 1 if 0 < len(text) <= 600 else 0
    score = 5 * (0.7 * coverage + 0.2 * has_structure + 0.1 * concise)
    return float(max(0.0, min(5.0, score)))


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    users = []
    for conversation in conversations:
        user_id = conversation.get("user_id")
        if user_id and user_id not in users:
            users.append(user_id)
    before_sizes = {user: agent.memory_file_size(user) for user in users}

    thread_ids: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conversation in conversations:
        conversation_id = conversation.get("id", "conversation")
        user_id = conversation.get("user_id", "user")
        training_thread = f"{conversation_id}::train::{user_id}"
        thread_ids.append(training_thread)

        for turn in conversation.get("turns", []):
            agent.reply(user_id, training_thread, turn)

        for index, question in enumerate(conversation.get("recall_questions", [])):
            recall_thread = f"{conversation_id}::recall::{index}"
            thread_ids.append(recall_thread)
            result = agent.reply(user_id, recall_thread, question.get("question", ""))
            response = result.get("response", "") if isinstance(result, dict) else str(result)
            expected = question.get("expected_contains", [])
            recall_scores.append(recall_points(response, expected))
            quality_scores.append(heuristic_quality(response, expected))

    unique_threads = list(dict.fromkeys(thread_ids))
    agent_tokens = sum(agent.token_usage(thread_id) for thread_id in unique_threads)
    prompt_tokens = sum(agent.prompt_token_usage(thread_id) for thread_id in unique_threads)
    compactions = sum(agent.compaction_count(thread_id) for thread_id in unique_threads)

    after_sizes = {user: agent.memory_file_size(user) for user in users}
    memory_growth = sum(max(0, after_sizes[user] - before_sizes[user]) for user in users)

    recall_score = sum(recall_scores) / len(recall_scores) if recall_scores else 0.0
    response_quality = sum(quality_scores) / len(quality_scores) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=int(agent_tokens),
        prompt_tokens_processed=int(prompt_tokens),
        recall_score=float(recall_score),
        response_quality=float(response_quality),
        memory_growth_bytes=int(memory_growth),
        compactions=int(compactions),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    row.agent_name,
                    str(row.agent_tokens_only),
                    str(row.prompt_tokens_processed),
                    f"{row.recall_score:.2f}",
                    f"{row.response_quality:.2f}",
                    str(row.memory_growth_bytes),
                    str(row.compactions),
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def main() -> None:
    config = load_config(Path(__file__).resolve().parents[2])
    standard = load_conversations(config.data_dir / "conversations.json")
    stress = load_conversations(config.data_dir / "advanced_long_context.json")

    with tempfile.TemporaryDirectory() as temp_dir:
        for suite_name, conversations in (("Standard", standard), ("Stress", stress)):
            suite_config = replace(config, state_dir=Path(temp_dir) / suite_name.lower())
            suite_config.state_dir.mkdir(parents=True, exist_ok=True)

            rows: list[BenchmarkRow] = []
            for agent_cls, name in ((BaselineAgent, "Baseline"), (AdvancedAgent, "Advanced")):
                agent = agent_cls(suite_config, force_offline=True)
                rows.append(run_agent_benchmark(name, agent, conversations, suite_config))

            print(f"\n## {suite_name}\n")
            print(format_rows(rows))
            print()


if __name__ == "__main__":
    main()
