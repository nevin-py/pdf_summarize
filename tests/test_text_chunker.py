from src.text_chunker import SemanticTextChunker, chunk_document


def test_chunker_basic_sections():
    text = (
        "Introduction\n\n"
        "This is the introduction paragraph. It explains the topic and motivation.\n\n"
        "Methods\n\n"
        "We describe the experiment and sampling. The procedure is described step by step.\n\n"
        "Results\n\n"
        "The results indicate a positive effect. Statistical tests show significance."
    )

    chunks = chunk_document(text, target_size=300)

    # We expect at least 2-3 chunks
    assert len(chunks) >= 2

    # Titles should appear in chunk titles when headers are present
    titles = [c.title for c in chunks if c.title]
    # Some chunks may not have explicit titles, but at least one should
    assert any('Introduction' in (t or '') for t in titles) or any('Methods' in (t or '') for t in titles)

