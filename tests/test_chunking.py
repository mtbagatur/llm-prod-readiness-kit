from app.chunking import chunk_markdown


def test_headings_are_carried_into_chunks():
    md = "# Billing\nIntro.\n\n## Invoices\nInvoices are issued monthly."
    chunks = chunk_markdown("billing.md", md)
    assert [c.heading for c in chunks] == ["Billing", "Invoices"]
    assert all(c.source == "billing.md" for c in chunks)


def test_long_sections_split_with_overlap():
    md = "# Long\n" + "word " * 400
    chunks = chunk_markdown("long.md", md, max_chars=500, overlap=100)
    assert len(chunks) > 1
    assert all(len(c.text) <= 500 for c in chunks)
    assert chunks[0].text[-50:].strip() in chunks[1].text
