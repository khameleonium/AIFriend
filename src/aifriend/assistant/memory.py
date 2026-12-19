"""Two-tier transparent Assistant Memory (long-term facts + persistent dialogue + inspector)."""

from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

FactCategory = Literal["profile", "preference", "project", "note"]

_REMEMBER_RE = re.compile(
    r"^(?:пожалуйста[,\s]+)?(?:запомни|запиши\s+в\s+память|сохрани\s+в\s+память|remember)"
    r"(?:[,\s]+(?:что|that))?[:\s,—-]+(.+)$",
    re.IGNORECASE,
)
_FORGET_RE = re.compile(
    r"^(?:пожалуйста[,\s]+)?(?:забудь|удали\s+из\s+памяти|сотри\s+из\s+памяти|forget)"
    r"(?:[,\s]+(?:про|о|что|факт|about|that))?[:\s,—-]+(.+)$",
    re.IGNORECASE,
)


def estimate_tokens(text: str) -> int:
    """Fast Cyrillic/English-aware token count estimate (~3.2 chars/token for RU, ~4 for EN)."""
    if not text:
        return 0
    s = str(text)
    cyr = sum(1 for ch in s if "\u0400" <= ch <= "\u04ff")
    other = len(s) - cyr
    est = int(round(cyr / 3.0 + other / 3.9))
    return max(1, est)


def detect_memory_command(query: str) -> tuple[str, str] | None:
    """
    Detect explicit user memory commands:
      - ``"Запомни, что я люблю synthwave"`` -> ``("remember", "я люблю synthwave")``
      - ``"Забудь про synthwave"`` -> ``("forget", "synthwave")``
    """
    clean = (query or "").strip()
    if not clean or len(clean) > 400:
        return None
    m_rem = _REMEMBER_RE.match(clean)
    if m_rem:
        body = m_rem.group(1).strip().rstrip(".")
        if len(body) >= 3:
            return ("remember", body)
    m_fgt = _FORGET_RE.match(clean)
    if m_fgt:
        body = m_fgt.group(1).strip().rstrip(".?!")
        if len(body) >= 2:
            return ("forget", body)
    return None


@dataclass
class MemoryFact:
    id: str
    text: str
    category: FactCategory = "note"
    enabled: bool = True
    source: str = "manual"
    created_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> MemoryFact:
        cat = str(raw.get("category") or "note").strip().lower()
        if cat not in ("profile", "preference", "project", "note"):
            cat = "note"
        return cls(
            id=str(raw.get("id") or f"mem_{uuid.uuid4().hex[:8]}"),
            text=str(raw.get("text") or "").strip(),
            category=cat,  # type: ignore[arg-type]
            enabled=bool(raw.get("enabled", True)),
            source=str(raw.get("source") or "manual").strip(),
            created_at=float(raw.get("created_at") or time.time()),
        )


class AssistantMemoryStore:
    """Portable persistent store for user-visible long-term facts & optional dialogue history."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.facts_path = self.data_dir / "memory_facts.json"
        self.history_path = self.data_dir / "chat_history.json"
        self._facts: list[MemoryFact] = []
        self._load_facts()

    def _load_facts(self) -> None:
        if not self.facts_path.is_file():
            self._facts = []
            return
        try:
            raw = json.loads(self.facts_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                self._facts = [
                    MemoryFact.from_dict(item)
                    for item in raw
                    if isinstance(item, dict) and str(item.get("text") or "").strip()
                ]
        except Exception:
            self._facts = []

    def _save_facts(self) -> None:
        self.facts_path.write_text(
            json.dumps([f.to_dict() for f in self._facts], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def list_facts(self) -> list[MemoryFact]:
        return list(self._facts)

    def add_fact(
        self,
        text: str,
        *,
        category: FactCategory = "note",
        source: str = "manual",
    ) -> MemoryFact:
        clean = (text or "").strip()
        if not clean:
            raise ValueError("Текст факта не может быть пустым.")
        # Avoid exact duplicate facts
        for existing in self._facts:
            if existing.text.lower() == clean.lower():
                existing.enabled = True
                self._save_facts()
                return existing
        valid_cat: FactCategory = (
            category if category in ("profile", "preference", "project", "note") else "note"
        )
        fact = MemoryFact(
            id=f"mem_{uuid.uuid4().hex[:8]}",
            text=clean,
            category=valid_cat,
            enabled=True,
            source=source,
            created_at=time.time(),
        )
        self._facts.insert(0, fact)
        self._save_facts()
        return fact

    def update_fact(
        self,
        fact_id: str,
        *,
        text: str | None = None,
        category: str | None = None,
        enabled: bool | None = None,
    ) -> MemoryFact | None:
        for fact in self._facts:
            if fact.id != fact_id:
                continue
            if text is not None and text.strip():
                fact.text = text.strip()
            if category in ("profile", "preference", "project", "note"):
                fact.category = category  # type: ignore[assignment]
            if enabled is not None:
                fact.enabled = bool(enabled)
            self._save_facts()
            return fact
        return None

    def delete_fact(self, fact_id: str) -> bool:
        before = len(self._facts)
        self._facts = [f for f in self._facts if f.id != fact_id]
        if len(self._facts) < before:
            self._save_facts()
            return True
        return False

    def forget_matching(self, query: str) -> list[MemoryFact]:
        """Remove all facts matching substring/words from ``query`` (for 'Забудь про ...')."""
        q = (query or "").strip().lower()
        if not q:
            return []
        tokens = [t for t in re.split(r"\s+", q) if len(t) >= 2]
        removed: list[MemoryFact] = []
        kept: list[MemoryFact] = []
        for fact in self._facts:
            low = fact.text.lower()
            hit = q in low or (len(tokens) > 0 and all(t in low for t in tokens))
            if hit:
                removed.append(fact)
            else:
                kept.append(fact)
        if removed:
            self._facts = kept
            self._save_facts()
        return removed

    def render_for_prompt(self) -> str:
        """Render active long-term facts as a concise block injected into system prompt."""
        active = [f for f in self._facts if f.enabled and f.text]
        if not active:
            return ""
        cat_labels = {
            "profile": "Профиль",
            "preference": "Предпочтение",
            "project": "Проект",
            "note": "Факт",
        }
        lines = ["Долгосрочная память о пользователе (всегда учитывай эти факты):"]
        for fact in active[:40]:
            label = cat_labels.get(fact.category, "Факт")
            lines.append(f"- [{label}] {fact.text}")
        return "\n".join(lines)

    # --- Persistent Dialogue History ---
    def load_history(self) -> list[dict[str, str]]:
        if not self.history_path.is_file():
            return []
        try:
            raw = json.loads(self.history_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                return [
                    {"role": str(m["role"]), "content": str(m["content"])}
                    for m in raw
                    if isinstance(m, dict) and m.get("role") in ("user", "assistant", "system")
                ][-100:]
        except Exception:
            pass
        return []

    def save_history(self, history: list[dict[str, str]]) -> None:
        clean = [
            {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
            for m in history[-100:]
            if m.get("content")
        ]
        self.history_path.write_text(
            json.dumps(clean, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def clear_history_file(self) -> None:
        if self.history_path.is_file():
            try:
                self.history_path.unlink()
            except OSError:
                pass
