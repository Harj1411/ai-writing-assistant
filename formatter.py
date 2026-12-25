"""Output formatting, prompt format hints, text statistics, and export helpers."""

from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

FORMAT_MARKDOWN = "markdown"
FORMAT_PLAIN = "plain"
FORMAT_HTML = "html"
FORMAT_JSON = "json"

SUPPORTED_FORMATS: tuple[str, ...] = (
    FORMAT_MARKDOWN,
    FORMAT_PLAIN,
    FORMAT_HTML,
    FORMAT_JSON,
)

FORMAT_LABELS: Dict[str, str] = {
    FORMAT_MARKDOWN: "Markdown (.md)",
    FORMAT_PLAIN: "Plain Text (.txt)",
    FORMAT_HTML: "HTML (.html)",
    FORMAT_JSON: "JSON (.json)",
}

FORMAT_EXTENSIONS: Dict[str, str] = {
    FORMAT_MARKDOWN: ".md",
    FORMAT_PLAIN: ".txt",
    FORMAT_HTML: ".html",
    FORMAT_JSON: ".json",
}

FORMAT_MIME_TYPES: Dict[str, str] = {
    FORMAT_MARKDOWN: "text/markdown",
    FORMAT_PLAIN: "text/plain",
    FORMAT_HTML: "text/html",
    FORMAT_JSON: "application/json",
}

_FORMAT_INSTRUCTIONS: Dict[str, str] = {
    FORMAT_MARKDOWN: (
        "Output format: Clean, well-structured Markdown using headings, lists, and fenced code blocks where appropriate. "
        "Do not wrap the entire response in a ```markdown code fence."
    ),
    FORMAT_PLAIN: (
        "Output format: Plain text ready to copy and paste directly. "
        "Avoid Markdown syntax such as **bold**, ## headings, or backticks; use blank lines and simple dashes or numbers instead."
    ),
    FORMAT_HTML: (
        "Output format: Semantic Markdown or clean HTML body content (no <html>/<head> wrapper needed). "
        "Use clear headings, paragraphs, and lists."
    ),
    FORMAT_JSON: (
        "Output format: Return a clear, structured draft that parses cleanly into sections. "
        "If appropriate, return a single valid JSON object with descriptive keys (e.g., title, summary, body, highlights)."
    ),
}


@dataclass(frozen=True)
class TextStats:
    """Basic readability metrics for generated content."""

    words: int
    characters: int
    lines: int
    reading_time_minutes: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "words": self.words,
            "characters": self.characters,
            "lines": self.lines,
            "reading_time_minutes": self.reading_time_minutes,
        }


def validate_format(output_format: str) -> str:
    """Normalize and validate an output format key."""
    fmt = output_format.strip().lower()
    if fmt not in SUPPORTED_FORMATS:
        raise ValueError(f"Unsupported format {output_format!r}. Choose from: {', '.join(SUPPORTED_FORMATS)}.")
    return fmt


def get_format_instruction(output_format: str) -> str:
    """Return an instruction string guiding the LLM toward the desired output format."""
    fmt = validate_format(output_format)
    return _FORMAT_INSTRUCTIONS[fmt]


def compute_stats(text: str) -> TextStats:
    """Compute word, character, line count, and estimated reading time."""
    stripped = text.strip()
    if not stripped:
        return TextStats(words=0, characters=0, lines=0, reading_time_minutes=0.0)
    words = len(re.findall(r"\S+", stripped))
    lines = len(stripped.splitlines())
    reading_time = round(max(0.1, words / 200.0), 1)
    return TextStats(
        words=words,
        characters=len(stripped),
        lines=lines,
        reading_time_minutes=reading_time,
    )


def strip_markdown(text: str) -> str:
    """Convert Markdown text into readable plain text."""
    out = text.replace("\r\n", "\n")
    # Remove fenced code block markers while preserving inner code.
    out = re.sub(r"```[a-zA-Z0-9_+-]*\n?", "", out)
    # Convert Markdown links [label](url) -> label (url)
    out = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1 (\2)", out)
    # Strip heading hashes
    out = re.sub(r"^\s{0,3}#{1,6}\s+", "", out, flags=re.MULTILINE)
    # Strip blockquote markers
    out = re.sub(r"^\s*>\s?", "", out, flags=re.MULTILINE)
    # Normalize bold/italic/strikethrough/inline code
    out = re.sub(r"\*\*(.+?)\*\*", r"\1", out)
    out = re.sub(r"__(.+?)__", r"\1", out)
    out = re.sub(r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)", r"\1", out)
    out = re.sub(r"~~(.+?)~~", r"\1", out)
    out = re.sub(r"`([^`]+)`", r"\1", out)
    # Replace markdown bullet markers with a clean dash
    out = re.sub(r"^\s*[*•]\s+", "- ", out, flags=re.MULTILINE)
    # Collapse excessive blank lines
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def _format_inline_html(escaped_text: str) -> str:
    """Apply basic inline Markdown formatting to already HTML-escaped text."""
    out = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped_text)
    out = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", out)
    out = re.sub(r"__(.+?)__", r"<strong>\1</strong>", out)
    out = re.sub(r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)", r"<em>\1</em>", out)
    out = re.sub(
        r"\[([^\]]+)\]\((https?://[^\s)]+)\)",
        r'<a href="\2" target="_blank" rel="noopener noreferrer">\1</a>',
        out,
    )
    return out


def markdown_to_html_fragment(text: str) -> str:
    """Safely convert Markdown-ish text to semantic HTML without third-party dependencies."""
    lines = text.replace("\r\n", "\n").splitlines()
    parts: List[str] = []
    paragraph_buf: List[str] = []
    in_ul = False
    in_ol = False
    in_code = False
    code_lang = ""
    code_buf: List[str] = []

    def flush_paragraph() -> None:
        if paragraph_buf:
            joined = " ".join(s.strip() for s in paragraph_buf)
            parts.append(f"<p>{_format_inline_html(html.escape(joined))}</p>")
            paragraph_buf.clear()

    def close_lists() -> None:
        nonlocal in_ul, in_ol
        if in_ul:
            parts.append("</ul>")
            in_ul = False
        if in_ol:
            parts.append("</ol>")
            in_ol = False

    for line in lines:
        if line.strip().startswith("```"):
            flush_paragraph()
            close_lists()
            if not in_code:
                in_code = True
                code_lang = re.sub(r"[^a-zA-Z0-9_+-]", "", line.strip()[3:].strip())
                code_buf.clear()
            else:
                class_attr = f' class="language-{code_lang}"' if code_lang else ""
                parts.append(f"<pre><code{class_attr}>{html.escape(chr(10).join(code_buf))}</code></pre>")
                in_code = False
                code_lang = ""
                code_buf.clear()
            continue

        if in_code:
            code_buf.append(line)
            continue

        stripped = line.strip()
        if not stripped:
            flush_paragraph()
            close_lists()
            continue

        heading_match = re.match(r"^(#{1,6})\s+(.+)$", stripped)
        if heading_match:
            flush_paragraph()
            close_lists()
            level = len(heading_match.group(1))
            parts.append(f"<h{level}>{_format_inline_html(html.escape(heading_match.group(2)))}</h{level}>")
            continue

        if re.match(r"^([-*_]){3,}$", stripped):
            flush_paragraph()
            close_lists()
            parts.append("<hr>")
            continue

        if stripped.startswith(">"):
            flush_paragraph()
            close_lists()
            quote_text = stripped.lstrip(">").strip()
            parts.append(f"<blockquote>{_format_inline_html(html.escape(quote_text))}</blockquote>")
            continue

        ul_match = re.match(r"^[-*•]\s+(.+)$", stripped)
        if ul_match:
            flush_paragraph()
            if in_ol:
                parts.append("</ol>")
                in_ol = False
            if not in_ul:
                parts.append("<ul>")
                in_ul = True
            parts.append(f"<li>{_format_inline_html(html.escape(ul_match.group(1)))}</li>")
            continue

        ol_match = re.match(r"^\d+\.\s+(.+)$", stripped)
        if ol_match:
            flush_paragraph()
            if in_ul:
                parts.append("</ul>")
                in_ul = False
            if not in_ol:
                parts.append("<ol>")
                in_ol = True
            parts.append(f"<li>{_format_inline_html(html.escape(ol_match.group(1)))}</li>")
            continue

        close_lists()
        paragraph_buf.append(stripped)

    if in_code and code_buf:
        class_attr = f' class="language-{code_lang}"' if code_lang else ""
        parts.append(f"<pre><code{class_attr}>{html.escape(chr(10).join(code_buf))}</code></pre>")
    flush_paragraph()
    close_lists()
    return "\n".join(parts)


def wrap_html_document(fragment: str, title: str = "AI Writing Assistant Output", metadata: Optional[Dict[str, Any]] = None) -> str:
    """Wrap an HTML fragment in a standalone, styled HTML5 document."""
    meta_html = ""
    if metadata:
        items = " &bull; ".join(
            f"<span><strong>{html.escape(str(k))}:</strong> {html.escape(str(v))}</span>"
            for k, v in metadata.items()
        )
        meta_html = f'<div class="meta">{items}</div>\n'

    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '  <meta charset="utf-8">\n'
        '  <meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"  <title>{html.escape(title)}</title>\n"
        "  <style>\n"
        "    body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; "
        "max-width: 820px; margin: 2.5rem auto; padding: 0 1.25rem; line-height: 1.65; color: #1f2937; }\n"
        "    .meta { font-size: 0.85rem; color: #4b5563; background: #f3f4f6; padding: 0.65rem 0.9rem; "
        "border-radius: 6px; margin-bottom: 1.5rem; display: flex; flex-wrap: wrap; gap: 0.75rem; }\n"
        "    pre { background: #111827; color: #f9fafb; padding: 1rem; border-radius: 8px; overflow-x: auto; }\n"
        "    code { font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 0.9em; }\n"
        "    p > code, li > code { background: #f3f4f6; padding: 0.1rem 0.35rem; border-radius: 4px; }\n"
        "    blockquote { border-left: 4px solid #6366f1; margin: 1rem 0; padding: 0.25rem 1rem; color: #4b5563; }\n"
        "    h1, h2, h3 { color: #111827; margin-top: 1.5rem; }\n"
        "  </style>\n"
        "</head>\n"
        "<body>\n"
        f"{meta_html}{fragment}\n"
        "</body>\n"
        "</html>\n"
    )


def _try_parse_json_block(text: str) -> Optional[Any]:
    """Attempt to extract a JSON object/array from raw text or a ```json fence."""
    stripped = text.strip()
    fence_match = re.match(r"^```(?:json)?\s*\n(.*?)\n```$", stripped, flags=re.DOTALL | re.IGNORECASE)
    candidate = fence_match.group(1).strip() if fence_match else stripped
    if candidate and candidate[0] in "{[":
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            return None
    return None


def format_output(
    content: str,
    output_format: str,
    metadata: Optional[Dict[str, Any]] = None,
    include_metadata: bool = False,
) -> str:
    """Format raw model output into Markdown, Plain Text, HTML, or JSON."""
    fmt = validate_format(output_format)
    clean_content = content.strip()
    stats = compute_stats(clean_content)
    meta = dict(metadata or {})
    meta.setdefault("generated_at", datetime.now(timezone.utc).isoformat(timespec="seconds"))

    if fmt == FORMAT_MARKDOWN:
        if include_metadata and meta:
            header_lines = ["---"]
            for key, value in meta.items():
                header_lines.append(f"{key}: {value}")
            header_lines.append(f"words: {stats.words}")
            header_lines.append("---")
            return "\n".join(header_lines) + "\n\n" + clean_content
        return clean_content

    if fmt == FORMAT_PLAIN:
        plain = strip_markdown(clean_content)
        if include_metadata and meta:
            header = " | ".join(f"{k}: {v}" for k, v in meta.items())
            return f"{header}\n{'-' * min(len(header), 72)}\n\n{plain}"
        return plain

    if fmt == FORMAT_HTML:
        fragment = markdown_to_html_fragment(clean_content)
        title = str(meta.get("template", "AI Writing Assistant Output"))
        return wrap_html_document(fragment, title=title, metadata=meta if include_metadata else None)

    # FORMAT_JSON
    parsed = _try_parse_json_block(clean_content)
    payload: Dict[str, Any] = {
        "metadata": meta,
        "stats": stats.to_dict(),
        "content": parsed if parsed is not None else clean_content,
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def save_output(text: str, output_path: Path | str) -> Path:
    """Write formatted output to disk with UTF-8 encoding."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path
