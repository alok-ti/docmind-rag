"""Reconstruct PDF pages as deterministic text with Markdown tables and inferred headings."""
from contextlib import ExitStack
from io import BytesIO
import logging
import re
import statistics

import pymupdf as fitz
import pdfplumber

logger = logging.getLogger(__name__)


def markdown_table(rows: list[list[str | None]]) -> str:
    rows = [row for row in rows if row and any(cell and str(cell).strip() for cell in row)]
    if not rows:
        return ''
    width = max(len(row) for row in rows)
    def line(row: list[str | None]) -> str:
        cells = [re.sub(r'\s+', ' ', str(cell or '')).strip().replace('|', r'\|') for cell in row]
        return '| ' + ' | '.join(cells + [''] * (width - len(cells))) + ' |'
    return '\n'.join([line(rows[0]), '| ' + ' | '.join(['---'] * width) + ' |'] + [line(row) for row in rows[1:]])


def extract_pdf(data: bytes) -> tuple[str, list[tuple[int, int, int | None]]]:
    pages: list[str] = []
    with ExitStack() as stack:
        document = stack.enter_context(fitz.open(stream=data, filetype='pdf'))
        try:
            plumber = stack.enter_context(pdfplumber.open(BytesIO(data)))
        except Exception:
            logger.warning('PDF table parser unavailable; using text extraction only', exc_info=True)
            plumber = None
        for number, page in enumerate(document):
            tables = []
            try:
                for table in (plumber.pages[number].find_tables() if plumber is not None else []):
                    content = markdown_table(table.extract())
                    if content:
                        tables.append((table.bbox, content))
            except Exception:
                logger.warning('PDF table detection failed on page %s; preserving extracted text', number + 1, exc_info=True)
            blocks = page.get_text('dict', sort=True)['blocks']
            sizes = [span['size'] for block in blocks if 'lines' in block for line in block['lines']
                     for span in line['spans'] if span.get('text', '').strip()]
            median_size = statistics.median(sizes) if sizes else 0
            parts: list[tuple[float, float, str]] = [(box[1], box[0], content) for box, content in tables]
            for block in blocks:
                for line in block.get('lines', []):
                    spans = [span for span in line['spans'] if span.get('text', '').strip()]
                    text = ''.join(span['text'] for span in line['spans']).strip()
                    if not text or not spans:
                        continue
                    x0, y0, x1, y1 = line['bbox']
                    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                    if any(box[0] <= cx <= box[2] and box[1] <= cy <= box[3] for box, _ in tables):
                        continue
                    size = max(span['size'] for span in spans)
                    bold = any('bold' in span.get('font', '').lower() for span in spans)
                    is_heading = (len(text) <= 100 and not text.endswith(('.', ':', ';')) and median_size > 0
                                  and (size >= median_size * 1.2 or (bold and size >= median_size * 1.05)))
                    parts.append((y0, x0, '# ' + text if is_heading else text))
            parts.sort(key=lambda item: (item[0], item[1]))
            pages.append('\n\n'.join(part for _, _, part in parts))
    text = '\n\n'.join(pages)
    spans = []
    pos = 0
    for index, page in enumerate(pages):
        spans.append((pos, pos + len(page), index + 1))
        pos += len(page) + 2
    return text, spans
