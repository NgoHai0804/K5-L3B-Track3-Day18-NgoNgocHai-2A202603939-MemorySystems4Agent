from __future__ import annotations

import unicodedata
from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore


def make_config(tmp_path: Path):
    root = Path(__file__).resolve().parents[3]
    base = load_config(root)
    return replace(
        base,
        state_dir=tmp_path / "state",
        compact_threshold_tokens=80,
        compact_keep_messages=2,
    )


def norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    store = UserProfileStore(tmp_path / "profiles")

    assert store.read_text("user_a") == ""
    path = store.write_text("user_a", "Huế và Huế")
    assert path == store.path_for("user_a")
    assert store.read_text("user_a") == "Huế và Huế"

    assert store.edit_text("user_a", "Huế", "Đà Lạt") is True
    assert store.read_text("user_a") == "Đà Lạt và Huế"

    assert store.edit_text("user_a", "không tồn tại", "x") is False
    assert store.file_size("user_a") == len("Đà Lạt và Huế".encode("utf-8"))

    store.write_text("user_b", "Nha Trang")
    assert store.read_text("user_b") == "Nha Trang"
    assert store.read_text("user_a") == "Đà Lạt và Huế"


def test_compact_trigger(tmp_path: Path) -> None:
    manager = CompactMemoryManager(threshold_tokens=80, keep_messages=2)
    messages = [
        "Ghi chú alpha " * 30,
        "Ghi chú beta " * 30,
        "gần nhất một",
        "gần nhất hai",
    ]
    for text in messages:
        manager.append("one", "user", text)

    context = manager.context("one")
    assert context["summary"].strip()
    assert context["messages"][-2:] == [
        {"role": "user", "content": messages[-2]},
        {"role": "user", "content": messages[-1]},
    ]
    assert manager.compaction_count("one") > 0
    assert context["compactions"] == manager.compaction_count("one")

    manager.append("two", "user", "độc lập")
    assert manager.compaction_count("two") == 0
    assert manager.context("two")["messages"] == [{"role": "user", "content": "độc lập"}]


def test_cross_session_recall(tmp_path: Path) -> None:
    config = make_config(tmp_path)

    advanced = AdvancedAgent(config, force_offline=True)
    advanced.reply("person", "learn", "Mình tên là Lan Anh. Mình đang sống ở Huế.")
    assert advanced.memory_file_size("person") > 0

    restarted = AdvancedAgent(config, force_offline=True)
    answer = restarted.reply("person", "fresh", "Tên mình và nơi mình đang sống là gì?")["response"]
    assert "lan anh" in norm(answer)
    assert "huế" in norm(answer)

    baseline = BaselineAgent(config, force_offline=True)
    baseline.reply("person", "learn", "Mình tên là Lan Anh.")
    forgotten = baseline.reply("person", "fresh", "Mình tên gì?")["response"]
    assert "lan anh" not in norm(forgotten)


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)

    for index in range(36):
        text = (
            "Tin tức kỹ thuật và bối cảnh dài về một hệ thống phần mềm. " * 10
        ) + str(index)
        baseline.reply("reader", "long", text)
        advanced.reply("reader", "long", text)

    assert advanced.compaction_count("long") > 0
    assert 0 < advanced.prompt_token_usage("long") < baseline.prompt_token_usage("long")
