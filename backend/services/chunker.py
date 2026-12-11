"""Section-aware chunking. Offsets refer to the extracted, concatenated document text."""
from dataclasses import dataclass
import bisect
import os
from pathlib import Path
import re

import tiktoken
from backend.services.pdf_parser import extract_pdf


@dataclass(frozen=True)
class Chunk:
    content: str
    section_heading: str | None
    page_number: int | None
    char_start: int
    char_end: int


# Markdown ATX and setext headings. Extracted PDF text is split at page boundaries.
HEADING = re.compile(r'(?m)^[ \t]{0,3}(?:#{1,6}[ \t]+[^\n]+|[^\n]+\n[ \t]*(?:={3,}|-{3,})[ \t]*)[ \t]*$')
PARAGRAPH = re.compile(r'\n[ \t]*\n')
# Bundle the public tokenizer vocabulary so startup does not require a download.
os.environ.setdefault('TIKTOKEN_CACHE_DIR', str(Path(__file__).resolve().parents[1] / 'data'))
ENCODING = tiktoken.get_encoding('cl100k_base')


def extract(data: bytes, source_type: str) -> tuple[str, list[tuple[int, int, int | None]]]:
    if source_type == 'pdf':
        return extract_pdf(data)
    if source_type not in ('md', 'txt'):
        raise ValueError('Supported file types: pdf, md, txt')
    text = data.decode('utf-8-sig')
    return text, [(0, len(text), None)]


def split_document(data: bytes, source_type: str, max_tokens: int = 500) -> tuple[str, list[Chunk]]:
    if max_tokens < 16:
        raise ValueError('max_tokens must be at least 16')
    text, pages = extract(data, source_type)
    chunks = []
    current_heading = None
    for page_start, page_end, page_number in pages:
        page = text[page_start:page_end]
        matches = list(HEADING.finditer(page))
        sections = []
        start = 0
        for match in matches:
            if match.start() > start:
                sections.append((start, match.start(), current_heading))
            heading = match.group().splitlines()[0].strip().lstrip('#').strip()
            current_heading = heading
            start = match.start()
        if start < len(page):
            sections.append((start, len(page), current_heading))
        protected = []
        table_pattern = re.compile(r'(?m)^\|[^\n]*\|[ \t]*\n\|[ \t]*:?-{3,}[^\n]*\|[ \t]*(?:\n\|[^\n]*\|[ \t]*)*')
        for a, b, heading in sections:
            cursor = a
            for match in table_pattern.finditer(page, a, b):
                if match.start() > cursor:
                    protected.append((cursor, match.start(), heading, False))
                start = match.start()
                for row in match.group().splitlines(keepends=True):
                    # Keep contiguous table rows together while they fit the window.
                    row_end = start + len(row)
                    if protected and protected[-1][3] and protected[-1][2] == heading and protected[-1][1] == start:
                        prev = protected[-1]
                        if len(ENCODING.encode(page[prev[0]:row_end], disallowed_special=())) <= max_tokens:
                            protected[-1] = (prev[0], row_end, heading, True)
                        else:
                            protected.append((start, row_end, heading, True))
                    else:
                        protected.append((start, row_end, heading, True))
                    start = row_end
                cursor = match.end()
            if cursor < b:
                protected.append((cursor, b, heading, False))
        for a, b, heading, is_table in protected:
            section = page[a:b]
            if is_table:
                if section.strip():
                    chunks.append(Chunk(section, heading, page_number, page_start + a, page_start + b))
                continue
            # Map token byte boundaries back to character boundaries, including Unicode.
            tokens = ENCODING.encode(section, disallowed_special=())
            byte_offsets = [0]
            for token in tokens:
                byte_offsets.append(byte_offsets[-1] + len(ENCODING.decode_single_token_bytes(token)))
            char_bytes = [0]
            for char in section:
                char_bytes.append(char_bytes[-1] + len(char.encode('utf-8')))
            paragraph_ends = [m.end() for m in PARAGRAPH.finditer(section)]
            token_start = 0
            while token_start < len(tokens):
                token_end = min(token_start + max_tokens, len(tokens))
                char_start = bisect.bisect_left(char_bytes, byte_offsets[token_start])
                char_end = bisect.bisect_right(char_bytes, byte_offsets[token_end]) - 1
                # Prefer a paragraph boundary if it makes reasonable use of the window.
                if token_end < len(tokens):
                    candidates = [x for x in paragraph_ends if char_start < x <= char_end]
                    if candidates:
                        boundary = candidates[-1]
                        boundary_token = bisect.bisect_right(byte_offsets, char_bytes[boundary]) - 1
                        if boundary_token - token_start >= max_tokens // 2:
                            token_end = boundary_token
                            char_end = bisect.bisect_right(char_bytes, byte_offsets[token_end]) - 1
                if char_end <= char_start:
                    raise ValueError('Unable to split text at a valid UTF-8 boundary')
                absolute_start, absolute_end = page_start + a + char_start, page_start + a + char_end
                content = text[absolute_start:absolute_end]
                if content.strip():
                    chunks.append(Chunk(content, heading, page_number, absolute_start, absolute_end))
                if token_end == len(tokens):
                    break
                overlap = max(1, round(max_tokens * 0.15))
                token_start = max(token_start + 1, token_end - overlap)
    return text, chunks
