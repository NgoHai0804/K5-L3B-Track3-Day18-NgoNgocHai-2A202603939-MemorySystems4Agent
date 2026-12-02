from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from config import load_config


def make_config(tmp_path: Path, **overrides):
    root = Path(__file__).resolve().parents[3]
    base = load_config(root)
    config = replace(
        base,
        state_dir=tmp_path / "state",
        compact_threshold_tokens=80,
        compact_keep_messages=2,
    )
    for key, value in overrides.items():
        setattr(config, key, value)
    return config


def test_confidence_threshold_filters_weak_fact(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    agent = AdvancedAgent(config, force_offline=True)

    agent.reply("u", "learn", "Mình tên là Lan Anh.")
    agent.reply("u", "learn", "Mình chắc là ở Cần Thơ.")

    facts = agent.profile_store.facts("u")
    assert facts.get("name") == "Lan Anh"
    assert "location" not in facts

    low_config = make_config(tmp_path / "low", confidence_threshold=0.5)
    low_agent = AdvancedAgent(low_config, force_offline=True)
    low_agent.reply("u", "learn", "Mình chắc là ở Cần Thơ.")
    assert low_agent.profile_store.facts("u").get("location") == "Cần Thơ"


def test_memory_decay_forgets_unused_fact(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    config.decay_window = 2
    agent = AdvancedAgent(config, force_offline=True)

    agent.reply("u", "learn", "Mình đang sống ở Huế.")
    assert agent.profile_store.facts("u").get("location") == "Huế"

    for index in range(3):
        agent.reply("u", "chat", f"Ghi chú không liên quan {index}.")

    assert "location" not in agent.profile_store.facts("u")


def test_memory_decay_reinforcement_keeps_fact(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    config.decay_window = 2
    agent = AdvancedAgent(config, force_offline=True)

    agent.reply("u", "learn", "Mình đang sống ở Huế.")
    agent.reply("u", "chat", "Mình vẫn ở Huế.")
    for index in range(2):
        agent.reply("u", "chat", f"Ghi chú {index}.")

    assert agent.profile_store.facts("u").get("location") == "Huế"
