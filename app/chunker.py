"""Разбиение Markdown-документов базы знаний на логические чанки.

Чанки сохраняют заголовки и названия разделов, не создают пустых фрагментов
и не теряют текст. Длинные разделы делятся по предложениям/строкам с
перекрытием; короткие разделы остаются одним чанком.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.knowledge_manager import KnowledgeDocument

_HEADING_RE = re.compile(r"^ {0,3}(#{1,6})\s+(.+?)\s*$")
_FENCE_RE = re.compile(r"^\s*(```+|~~~+)")
_SENTENCE_RE = re.compile(r"(?<=[.!?…])\s+")

DEFAULT_CHUNK_SIZE = 2500
DEFAULT_CHUNK_OVERLAP = 300


@dataclass(frozen=True)
class TextChunk:
    """Фрагмент документа, готовый к вычислению embedding."""

    id: str
    document_id: str
    title: str
    category: str
    section: str
    documentation_url: str
    text: str


def _split_sections(content: str) -> list[tuple[str, str, str]]:
    """Делит документ на разделы: (название раздела, строка заголовка, тело)."""
    sections: list[tuple[str, str, str]] = []
    section_name = "Введение"
    heading_line = ""
    has_heading = False
    fence_marker: str | None = None
    current_lines: list[str] = []

    def flush() -> None:
        nonlocal current_lines
        raw = "\n".join(current_lines).strip()
        current_lines = []

        if not raw:
            return

        body = raw
        if has_heading and body.startswith(heading_line):
            body = body[len(heading_line):].strip()

        if body:
            sections.append((section_name, heading_line, body))

    for line in content.splitlines():
        fence_match = _FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if fence_marker is None:
                fence_marker = marker
            elif marker[0] == fence_marker[0]:
                fence_marker = None
            current_lines.append(line)
            continue

        if fence_marker is not None:
            current_lines.append(line)
            continue

        match = _HEADING_RE.match(line)
        if match:
            flush()
            has_heading = True
            section_name = match.group(2).strip()
            heading_line = line.strip()
            current_lines = [heading_line]
        else:
            current_lines.append(line)

    flush()
    return sections


def _split_units(text: str) -> list[str]:
    """Предложения и непустые строки — минимальные единицы переноса."""
    units: list[str] = []

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        for sentence in _SENTENCE_RE.split(stripped):
            sentence = sentence.strip()
            if sentence:
                units.append(sentence)

    return units


def _hard_split(unit: str, limit: int) -> list[str]:
    """Делит слишком длинную единицу по словам, крайний случай — по символам."""
    if len(unit) <= limit:
        return [unit]

    pieces: list[str] = []
    current: list[str] = []
    current_length = 0

    for word in unit.split():
        if len(word) > limit:
            if current:
                pieces.append(" ".join(current))
                current = []
                current_length = 0
            pieces.extend(word[index:index + limit] for index in range(0, len(word), limit))
            continue

        addition = len(word) + (1 if current else 0)
        if current and current_length + addition > limit:
            pieces.append(" ".join(current))
            current = [word]
            current_length = len(word)
        else:
            current.append(word)
            current_length += addition

    if current:
        pieces.append(" ".join(current))

    return [piece for piece in pieces if piece.strip()]


def _pack_units(units: list[str], limit: int) -> list[str]:
    """Упаковывает единицы в части не длиннее limit."""
    parts: list[str] = []
    current: list[str] = []
    current_length = 0

    for unit in units:
        if len(unit) > limit:
            if current:
                parts.append(" ".join(current))
                current = []
                current_length = 0
            parts.extend(_hard_split(unit, limit))
            continue

        addition = len(unit) + (1 if current else 0)
        if current and current_length + addition > limit:
            parts.append(" ".join(current))
            current = [unit]
            current_length = len(unit)
        else:
            current.append(unit)
            current_length += addition

    if current:
        parts.append(" ".join(current))

    return [part for part in parts if part.strip()]


def _tail_overlap(part: str, overlap: int) -> str:
    """Возвращает целые предложения из конца part в пределах overlap."""
    if overlap <= 0:
        return ""

    tail: list[str] = []
    total = 0

    for unit in reversed(_split_units(part)):
        addition = len(unit) + (1 if tail else 0)
        if total + addition > overlap:
            break
        tail.insert(0, unit)
        total += addition

    return " ".join(tail)


def _section_parts(body: str, prefix: str, chunk_size: int, overlap: int) -> list[str]:
    full_text = f"{prefix}{body}".strip()

    if len(full_text) <= chunk_size:
        return [body]

    prefix_length = len(prefix)
    budget = chunk_size - prefix_length
    if budget < 200:
        budget = max(200, chunk_size // 2)

    parts = _pack_units(_split_units(body), budget)

    if overlap > 0 and len(parts) > 1:
        overlapped = [parts[0]]
        for index in range(1, len(parts)):
            tail = _tail_overlap(parts[index - 1], overlap)
            overlapped.append(f"{tail}\n{parts[index]}".strip() if tail else parts[index])
        parts = overlapped

    return parts


def chunk_document(
    document: KnowledgeDocument,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[TextChunk]:
    """Разбивает один документ на чанки."""
    if chunk_size <= 0:
        raise ValueError("chunk_size должен быть положительным.")
    if overlap < 0:
        raise ValueError("overlap не может быть отрицательным.")
    if overlap >= chunk_size:
        raise ValueError("overlap должен быть меньше chunk_size.")

    chunks: list[TextChunk] = []

    for section_name, heading_line, body in _split_sections(document.content):
        prefix = f"{heading_line}\n\n" if heading_line else ""

        for part in _section_parts(body, prefix, chunk_size, overlap):
            text = f"{prefix}{part}".strip()
            if not text:
                continue

            chunks.append(TextChunk(
                id=f"{document.id}#chunk-{len(chunks) + 1:03d}",
                document_id=document.id,
                title=document.title,
                category=document.category,
                section=section_name,
                documentation_url=document.documentation_url,
                text=text,
            ))

    return chunks


def chunk_documents(
    documents: list[KnowledgeDocument],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[TextChunk]:
    """Разбивает список документов на чанки."""
    chunks: list[TextChunk] = []
    for document in documents:
        chunks.extend(chunk_document(document, chunk_size=chunk_size, overlap=overlap))
    return chunks
