from src.output_formatter import OutputFormatter, ChunkSummary, DocumentSummary


def make_chunk(num: int, total: int, title: str, text: str):
    return ChunkSummary(
        chunk_number=num,
        total_chunks=total,
        section_title=title,
        original_word_count=len(text.split()),
        summary=text,
        page_reference=None
    )


def test_output_formatter_markdown_and_json():
    fmt = OutputFormatter()

    chunks = [make_chunk(1, 2, 'Intro', 'A short summary.'), make_chunk(2, 2, 'Results', 'Another short summary.')]

    doc = fmt.create_document_summary(
        filename='example.pdf',
        chunk_summaries=chunks,
        metadata={'page_count': 2, 'author': 'Alice'},
        model='gemma3:4b'
    )

    md = fmt.to_markdown(doc)
    assert '# Summary: example.pdf' in md
    assert '## Summary Content' in md

    js = fmt.to_json(doc)
    assert 'example.pdf' in js
    assert 'summaries' in js

