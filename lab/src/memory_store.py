from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

_SAFE_USER_ID = re.compile(r"^[A-Za-z0-9_-]+$")
_NAME_RE = re.compile(
    r"\btên\s+(?:(?:của\s+)?(?:mình|tôi|em|tớ|anh|chị)\s+)?(?:là\s+)?([^,.;!?]+)",
    re.IGNORECASE,
)
_PROFESSION_MODIFIERS = (
    r"(?:backend|frontend|full[- ]?stack|mlops|devops|data|ai|machine\s+learning|"
    r"software|cloud|mobile|product|senior|junior|lead|principal|security|network|qa|test)"
)
_PROFESSION_ROLES = (
    r"(?:engineer|developer|manager|scientist|analyst|designer|architect|"
    r"kỹ\s+sư|lập\s+trình\s+viên|chuyên\s+viên|giáo\s+viên|bác\s+sĩ|luật\s+sư|kế\s+toán)"
)
_PROFESSION_RE = re.compile(
    r"\b(" + _PROFESSION_MODIFIERS + r")\s+(" + _PROFESSION_ROLES + r")\b",
    re.IGNORECASE,
)
_PET_RE = re.compile(
    r"(?:nuôi|con|có)\s+(?:một\s+)?(?:bé\s+)?"
    r"(corgi|chó|mèo|thỏ|hamster|chim|cá)"
    r"(?:\s+tên\s+([^,.;!?]+)|\s+([A-ZÀ-Ỹ][\wÀ-ỹ]*))?",
    re.IGNORECASE,
)
_NAME_CONNECTOR = re.compile(
    r"\b(?:vì|và|nhưng|giờ|hiện|đang|chứ|để|nên|mà|còn|sang|tại|ở|khi|thì)\b",
    re.IGNORECASE,
)
_QUESTION_WORDS = re.compile(r"\b(gì|đâu|nào)\b", re.IGNORECASE)
_QUESTION_PHRASES = ("phải không", "đúng không", "có phải", "thế nào", "bao nhiêu")
_REQUEST_PHRASES = (
    "nhắc lại", "cho mình biết", "cho tôi biết", "giúp mình", "giúp tôi",
    "tóm tắt", "liệt kê", "nói lại", "kể lại", "hãy nhắc", "hãy cho mình",
    "hãy cho tôi", "bạn có thể nhắc", "bạn có thể cho",
)

_PREFIX_NEGATIVE_LOCATION = ("không còn ở", "không sống ở", "không phải")
_SUFFIX_NEGATIVE_LOCATION = ("chỉ là nơi", "đi họp", "công tác", "ví dụ cũ")
_POSITIVE_LOCATION = (
    "đang ở",
    "đang sống",
    "sống ở",
    "hiện ở",
    "hiện đang ở",
    "vẫn ở",
    "chuyển sang sống ở",
    "chuyển sang",
    "chuyển đến",
    "làm việc ở",
    "ở ",
)
_STRONG_LOCATION = (
    "đang ở",
    "đang sống",
    "sống ở",
    "hiện ở",
    "hiện đang ở",
    "vẫn ở",
    "chuyển sang sống ở",
    "chuyển sang",
    "chuyển đến",
    "làm việc ở",
)
_HEDGE_WORDS = ("chắc", "có lẽ", "hình như", "nghe nói", "có thể", "đoán")

_STYLE_CUES = (
    ("3 bullet", "3 bullet"),
    ("bullet", "bullet"),
    ("ngắn gọn", "ngắn gọn"),
    ("rõ ý", "rõ ý"),
    ("ví dụ thực tế", "ví dụ thực tế"),
    ("ví dụ thực chiến", "ví dụ thực chiến"),
    ("cấu trúc", "cấu trúc"),
    ("trade-off", "trade-off"),
    ("so sánh", "so sánh"),
)

_INTEREST_PATTERNS = (
    (re.compile(r"\bpython\b", re.IGNORECASE), "Python"),
    (re.compile(r"\bai\b", re.IGNORECASE), "AI"),
    (re.compile(r"\brag\b", re.IGNORECASE), "RAG"),
    (re.compile(r"\bevaluation\b", re.IGNORECASE), "evaluation"),
    (re.compile(r"\bmlops\b", re.IGNORECASE), "MLOps"),
    (re.compile(r"\bmemory\b", re.IGNORECASE), "memory"),
    (re.compile(r"\bbenchmark\b", re.IGNORECASE), "benchmark"),
    (re.compile(r"\bagent\b", re.IGNORECASE), "agent"),
    (re.compile(r"\basync\b", re.IGNORECASE), "async"),
    (re.compile(r"\bdata\b", re.IGNORECASE), "data"),
)

_DRINKS = (
    ("cà phê sữa đá", "cà phê sữa đá"),
    ("cà phê đen", "cà phê đen"),
    ("cà phê", "cà phê"),
    ("trà sữa", "trà sữa"),
    ("nước cam", "nước cam"),
    ("sinh tố", "sinh tố"),
    ("trà", "trà"),
)

_FOODS = (
    ("mì quảng", "mì Quảng"),
    ("bún chả", "bún chả"),
    ("bún bò", "bún bò"),
    ("cơm tấm", "cơm tấm"),
    ("bánh mì", "bánh mì"),
    ("phở", "phở"),
)


def estimate_tokens(text: str) -> int:
    stripped = (text or "").strip()
    if not stripped:
        return 0
    return max(1, (len(stripped) + 3) // 4)


def _is_question(sentence: str) -> bool:
    text = (sentence or "").strip()
    if not text:
        return True
    if text.endswith("?"):
        return True
    low = text.casefold()
    if any(phrase in low for phrase in _QUESTION_PHRASES):
        return True
    if any(phrase in low for phrase in _REQUEST_PHRASES):
        return True
    return bool(_QUESTION_WORDS.search(text))


def _location_score(sentence: str, position: int) -> int:
    prefix = sentence[max(0, position - 35):position].casefold()
    suffix = sentence[position:position + 35].casefold()
    score = 0
    if any(cue in prefix for cue in _PREFIX_NEGATIVE_LOCATION):
        score -= 5
    if any(cue in suffix for cue in _SUFFIX_NEGATIVE_LOCATION):
        score -= 5
    if any(cue in prefix for cue in _POSITIVE_LOCATION):
        score += 2
    return score


def _choose_location(sentence: str) -> str | None:
    normalized = normalize_text(sentence)
    candidates = find_known_locations(normalized)
    if not candidates:
        return None
    best_name = None
    best_score = 0
    for name, position in candidates:
        score = _location_score(normalized, position)
        if score > best_score or (score == best_score and score > 0):
            best_score = score
            best_name = name
    return best_name


def _location_confidence(sentence: str, value: str) -> float:
    normalized = normalize_text(sentence)
    position = next(
        (pos for name, pos in find_known_locations(normalized) if name == value),
        None,
    )
    if position is None:
        return 0.8
    prefix = normalized[max(0, position - 35):position].casefold()
    if any(cue in prefix for cue in _STRONG_LOCATION):
        return 0.9
    if "ở " in prefix:
        return 0.85
    return 0.8


def _extract_name(sentence: str) -> str | None:
    if any(cue in sentence.casefold() for cue in ("corgi", "chó", "mèo", "nuôi", "thú cưng")):
        return None
    match = _NAME_RE.search(sentence)
    if not match:
        return None
    value = normalize_text(match.group(1))
    value = _NAME_CONNECTOR.split(value)[0].strip(" ,.;:!?")
    if not value or len(value) > 80:
        return None
    low = value.casefold()
    if any(word in low for word in ("gì", "đâu", "nào", "thế nào")):
        return None
    return value


def _extract_profession(sentence: str) -> str | None:
    best = None
    best_score = 0
    for match in _PROFESSION_RE.finditer(sentence):
        value = re.sub(r"\s+", " ", f"{match.group(1)} {match.group(2)}").strip()
        if not value:
            continue
        suffix = sentence[match.end():match.end() + 25].casefold()
        window = sentence[max(0, match.start() - 20):match.end()].casefold()
        score = 0
        if any(cue in window for cue in ("không còn làm", "không còn là", "không phải")):
            score -= 5
        if "câu đùa" in suffix or "đùa" in suffix:
            score -= 5
        if any(cue in window for cue in ("làm", "là ", "chuyển sang", "vẫn là", "hiện là", "nghề", "nghiệp")):
            score += 2
        if score > best_score or (score == best_score and score > 0):
            best_score = score
            best = value
    return best


def _extract_style(sentence: str) -> str | None:
    low = sentence.casefold()
    if not any(cue in low for cue in ("trả lời", "style", "bullet", "ví dụ", "cấu trúc", "trade-off")):
        return None
    found: list[str] = []
    for needle, label in _STYLE_CUES:
        if needle in low and label not in found:
            found.append(label)
    if "3 bullet" in found and "bullet" in found:
        found.remove("bullet")
    return ", ".join(found) if found else None


def _extract_interests(sentence: str) -> str | None:
    low = sentence.casefold()
    if not any(
        cue in low
        for cue in ("thích", "quan tâm", "học", "đọc", "nghiên cứu", "tìm hiểu",
                    "làm việc", "viết code", "benchmark", "memory", "rag", "python", "mlops", "agent")
    ):
        return None
    found: list[str] = []
    for pattern, label in _INTEREST_PATTERNS:
        if pattern.search(sentence) and label not in found:
            found.append(label)
    return ", ".join(found) if found else None


def _extract_drink(sentence: str) -> str | None:
    low = sentence.casefold()
    if "thích" not in low and not any(cue in low for cue in ("uống", "đồ uống", "ly ")):
        return None
    for needle, label in _DRINKS:
        if needle in low:
            return label
    return None


def _extract_food(sentence: str) -> str | None:
    low = sentence.casefold()
    if "thích" not in low and not any(cue in low for cue in ("ăn", "món ăn", "món ruột", "yêu thích")):
        return None
    for needle, label in _FOODS:
        if needle in low:
            return label
    return None


def _extract_pet(sentence: str) -> str | None:
    match = _PET_RE.search(sentence)
    if not match:
        return None
    animal = match.group(1).casefold()
    name = normalize_text(match.group(2) or match.group(3) or "")
    name = _NAME_CONNECTOR.split(name)[0].strip(" ,.;:!?")
    if name and "gì" in name.casefold():
        name = ""
    return f"{animal} tên {name}" if name else animal


@dataclass
class UserProfileStore:
    root_dir: Path

    def __post_init__(self) -> None:
        self.root_dir = Path(self.root_dir)

    def path_for(self, user_id: str) -> Path:
        raw = str(user_id or "").strip()
        if not raw or not _SAFE_USER_ID.fullmatch(raw) or raw in {".", ".."}:
            raise ValueError(f"Invalid user id: {user_id!r}")
        root = self.root_dir.resolve()
        path = (root / raw / "User.md").resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Unsafe user id: {user_id!r}")
        return path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        content = self.read_text(user_id)
        if search_text not in content:
            return False
        updated = content.replace(search_text, replacement, 1)
        if updated == content:
            return False
        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        return len(self.read_text(user_id).encode("utf-8"))

    def facts(self, user_id: str) -> dict[str, str]:
        facts: dict[str, str] = {}
        for line in self.read_text(user_id).splitlines():
            stripped = line.strip()
            if stripped.startswith("- "):
                key, sep, value = stripped[2:].partition(":")
            elif ":" in stripped and not stripped.startswith("#"):
                key, sep, value = stripped.partition(":")
            else:
                continue
            if sep and key.strip():
                facts[key.strip()] = value.strip()
        return facts

    @staticmethod
    def _render(facts: dict[str, str]) -> str:
        ordered = [key for key in PROFILE_FIELDS if key in facts]
        ordered += [key for key in facts if key not in PROFILE_FIELDS]
        lines = ["# User profile", ""]
        for key in ordered:
            lines.append(f"- {key}: {facts[key]}")
        return "\n".join(lines) + "\n"

    def upsert_fact(self, user_id: str, key: str, value: str) -> Path:
        facts = self.facts(user_id)
        value = str(value).strip()
        if value:
            facts[key] = value
        else:
            facts.pop(key, None)
        return self.write_text(user_id, self._render(facts))

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> Path:
        facts = self.facts(user_id)
        for key, value in updates.items():
            value = str(value).strip()
            if value:
                facts[key] = value
            else:
                facts.pop(key, None)
        return self.write_text(user_id, self._render(facts))


def extract_profile_updates_with_confidence(message: str) -> dict[str, tuple[str, float]]:
    updates: dict[str, tuple[str, float]] = {}
    text = normalize_text(message)
    if not text:
        return updates
    for sentence in split_sentences(text):
        if _is_question(sentence):
            continue
        penalty = 0.25 if any(word in sentence.casefold() for word in _HEDGE_WORDS) else 0.0

        def put(field: str, value: str, confidence: float) -> None:
            updates[field] = (value, max(0.0, min(1.0, confidence - penalty)))

        name = _extract_name(sentence)
        if name:
            put("name", name, 0.95)
        location = _choose_location(sentence)
        if location:
            put("location", location, _location_confidence(sentence, location))
        profession = _extract_profession(sentence)
        if profession:
            put("profession", profession, 0.9)
        style = _extract_style(sentence)
        if style:
            put("response_style", style, 0.85)
        interests = _extract_interests(sentence)
        if interests:
            put("interests", interests, 0.75)
        drink = _extract_drink(sentence)
        if drink:
            put("favorite_drink", drink, 0.85)
        food = _extract_food(sentence)
        if food:
            put("favorite_food", food, 0.85)
        pet = _extract_pet(sentence)
        if pet:
            put("pet", pet, 0.85 if "tên" in pet.casefold() else 0.75)
    return updates


def extract_profile_updates(message: str) -> dict[str, str]:
    return {
        key: value
        for key, (value, _confidence) in extract_profile_updates_with_confidence(message).items()
    }


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    if not messages:
        return ""

    def is_fact(text: str) -> bool:
        low = text.casefold()
        return any(
            cue in low
            for cue in ("tên", "ở ", "sống", "làm", "nghề", "thích", "style",
                        "uống", "ăn", "nuôi", "quan tâm", "gọi là")
        )

    summary_parts: list[str] = []
    normal_parts: list[str] = []
    for item in messages:
        content = normalize_text(str(item.get("content", "")))
        if not content:
            continue
        if item.get("role") == "summary":
            summary_parts.append(content)
            continue
        if _is_question(content):
            continue
        if len(content) > 240:
            content = content[:237].rstrip() + "..."
        normal_parts.append(content)

    fact_lines = [part for part in normal_parts if is_fact(part)]
    other_lines = [part for part in normal_parts if not is_fact(part)]
    selected = summary_parts[:1] + fact_lines + other_lines
    selected = selected[:max_items] if max_items > 0 else selected
    return " | ".join(selected)[:2000]


@dataclass
class CompactMemoryManager:
    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _thread(self, thread_id: str) -> dict[str, object]:
        return self.state.setdefault(
            thread_id,
            {"messages": [], "summary": "", "compactions": 0},
        )

    def _context_tokens(self, thread_state: dict[str, object]) -> int:
        total = estimate_tokens(str(thread_state.get("summary", "")))
        for message in thread_state.get("messages", []):
            total += estimate_tokens(str(message.get("content", "")))
        return total

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread_state = self._thread(thread_id)
        messages = thread_state["messages"]
        messages.append({"role": role, "content": content})
        keep = max(0, int(self.keep_messages))
        while len(messages) > keep:
            if self._context_tokens(thread_state) <= self.threshold_tokens:
                break
            old = messages[:-keep] if keep else list(messages)
            if not old:
                break
            thread_state["messages"] = messages[-keep:] if keep else []
            summary_messages: list[dict[str, str]] = []
            current_summary = str(thread_state.get("summary", ""))
            if current_summary:
                summary_messages.append({"role": "summary", "content": current_summary})
            summary_messages.extend(old)
            thread_state["summary"] = summarize_messages(summary_messages)
            thread_state["compactions"] = int(thread_state.get("compactions", 0)) + 1
            messages = thread_state["messages"]

    def context(self, thread_id: str) -> dict[str, object]:
        thread_state = self.state.get(thread_id)
        if not thread_state:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": [dict(message) for message in thread_state.get("messages", [])],
            "summary": str(thread_state.get("summary", "")),
            "compactions": int(thread_state.get("compactions", 0)),
        }

    def compaction_count(self, thread_id: str) -> int:
        thread_state = self.state.get(thread_id)
        return int(thread_state.get("compactions", 0)) if thread_state else 0
