"""Lightweight JSON history store for saving and revisiting generated drafts."""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import DEFAULT_HISTORY_PATH


@dataclass
class HistoryEntry:
    """A single saved generation record."""

    id: str
    created_at: str
    template_key: str
    template_name: str
    provider: str
    model: str
    temperature: float
    output_format: str
    raw_content: str
    formatted_content: str
    summary: str
    inputs: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HistoryEntry":
        return cls(
            id=str(data.get("id", "")),
            created_at=str(data.get("created_at", "")),
            template_key=str(data.get("template_key", "")),
            template_name=str(data.get("template_name", "")),
            provider=str(data.get("provider", "")),
            model=str(data.get("model", "")),
            temperature=float(data.get("temperature", 0.7)),
            output_format=str(data.get("output_format", "markdown")),
            raw_content=str(data.get("raw_content", "")),
            formatted_content=str(data.get("formatted_content", "")),
            summary=str(data.get("summary", "")),
            inputs=dict(data.get("inputs") or {}),
        )


def load_history(path: Path = DEFAULT_HISTORY_PATH) -> List[HistoryEntry]:
    """Load saved entries newest-first."""
    if not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            return []
        return [HistoryEntry.from_dict(item) for item in raw if isinstance(item, dict)]
    except (OSError, json.JSONDecodeError, ValueError):
        return []


def _write_history(entries: List[HistoryEntry], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps([e.to_dict() for e in entries], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def save_entry(
    *,
    template_key: str,
    template_name: str,
    provider: str,
    model: str,
    temperature: float,
    output_format: str,
    raw_content: str,
    formatted_content: str,
    inputs: Dict[str, Any],
    summary: Optional[str] = None,
    path: Path = DEFAULT_HISTORY_PATH,
    max_entries: int = 50,
) -> HistoryEntry:
    """Append a new history entry and keep the most recent max_entries records."""
    entries = load_history(path)
    auto_summary = summary or _derive_summary(inputs, raw_content)
    entry = HistoryEntry(
        id=uuid.uuid4().hex[:10],
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        template_key=template_key,
        template_name=template_name,
        provider=provider,
        model=model,
        temperature=round(float(temperature), 2),
        output_format=output_format,
        raw_content=raw_content,
        formatted_content=formatted_content,
        summary=auto_summary,
        inputs=dict(inputs),
    )
    entries.insert(0, entry)
    _write_history(entries[:max_entries], path)
    return entry


def delete_entry(entry_id: str, path: Path = DEFAULT_HISTORY_PATH) -> bool:
    """Remove a history entry by id. Returns True if an entry was removed."""
    entries = load_history(path)
    filtered = [e for e in entries if e.id != entry_id]
    if len(filtered) == len(entries):
        return False
    _write_history(filtered, path)
    return True


def clear_history(path: Path = DEFAULT_HISTORY_PATH) -> None:
    """Delete all saved history entries."""
    if path.exists():
        path.unlink()


def _derive_summary(inputs: Dict[str, Any], raw_content: str) -> str:
    for key in ("topic", "goal", "question"):
        val = str(inputs.get(key) or "").strip()
        if val:
            return (val[:77] + "...") if len(val) > 80 else val
    first_line = raw_content.strip().splitlines()[0] if raw_content.strip() else "Untitled draft"
    return (first_line[:77] + "...") if len(first_line) > 80 else first_line
