import pytest
from backend.services.chunker import ENCODING, split_document


def test_headings_offsets_unicode_and_overlap():
    data = ('# First\n\n' + 'hello café world. ' * 200 + '\n\n# Second\n\n' + 'another paragraph. ' * 50).encode()
    text, chunks = split_document(data, 'md', 40)
    assert len(chunks) > 2
    assert {c.section_heading for c in chunks} == {'First', 'Second'}
    for c in chunks:
        assert text[c.char_start:c.char_end] == c.content
        assert len(ENCODING.encode(c.content)) <= 40
        assert c.page_number is None
    first = [c for c in chunks if c.section_heading == 'First']
    assert all(a.char_end > b.char_start for a, b in zip(first, first[1:]))


def test_reject_unknown_and_empty():
    with pytest.raises(ValueError):
        split_document(b'hello', 'docx')
    assert split_document(b'  \n', 'txt')[1] == []
