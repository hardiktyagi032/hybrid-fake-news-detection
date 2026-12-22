import pytest

from backend.rag.chunker import chunk_text
from backend.rag.config import RAGSettings
from backend.rag.document_processor import normalize_record, process_records
from backend.rag.schemas import SourceRecord
from backend.rag.text_utils import clean_text, normalize_date, url_key


def rec(url="https://a.example.org/x", text="Some text here.", **kw):
    return SourceRecord(source_type=kw.pop("source_type", "newsapi"), url=url, text=text, **kw)


def test_clean_text_html_entities_whitespace():
    assert clean_text("<p>Hello&nbsp;&amp;  <b>world</b></p>\n\t<script>evil()</script>x") == "Hello & world x"
    assert clean_text(None) == "" and clean_text(123) == ""


def test_url_key_ignores_tracking_www_fragment_slash():
    a = url_key("https://www.Example.org/a/b/?utm_source=x&id=1#frag")
    b = url_key("http://example.org/a/b?id=1")
    assert a == b and url_key("not a url") is None and url_key("ftp://x.org/a") is None


def test_normalize_date_formats():
    assert normalize_date("2026-01-15") == "2026-01-15"
    assert normalize_date("2026-01-15T10:00:00Z") == "2026-01-15T10:00:00+00:00"
    assert normalize_date("20260115T100000Z") == "2026-01-15T10:00:00+00:00"
    assert normalize_date("garbage") is None and normalize_date(None) is None


def test_invalid_records_dropped_with_reasons():
    out = process_records([rec(url=None), rec(url="javascript:alert(1)"), rec(text="", title=None), rec(url="https://ok.example.org/1")])
    assert len(out.passages) == 1
    assert out.report.dropped_invalid == 3
    assert out.report.drop_reasons == {"invalid_or_missing_url": 2, "empty_text": 1}


def test_empty_input_gives_empty_corpus():
    out = process_records([])
    assert out.passages == [] and out.report.input_records == 0


def test_title_used_when_text_missing_and_kind_updated():
    r, why = normalize_record(rec(text="", title="Headline only", text_kind="snippet"))
    assert why is None and r.text == "Headline only" and r.text_kind == "title_only"


def test_duplicate_urls_merge_keep_richest_text_and_provenance():
    a = rec(url="https://news.example.org/a?utm_campaign=z", text="Short.", publisher=None, source_type="gdelt", text_kind="title_only")
    b = rec(url="https://www.news.example.org/a/", text="A much longer snippet of the same article.", publisher="Pub", published_at="2026-01-01")
    out = process_records([a, b])
    assert len(out.passages) == 1 and out.report.same_url_merged == 1
    p = out.passages[0]
    assert p.text.startswith("A much longer") and p.publisher == "Pub"
    assert p.url == "https://www.news.example.org/a/"                      # real URL kept, not the dedup key
    assert [(x.relationship, x.source_type) for x in p.also_reported_by] == [("same_url", "gdelt")]


def test_syndicated_identical_text_linked_not_counted_twice():
    text = "The council approved the new budget for the tram project on Tuesday evening."
    out = process_records([rec(url="https://a.example.org/1", text=text, publisher="A"),
                           rec(url="https://b.example.net/2", text=text, publisher="B")])
    assert len(out.passages) == 1 and out.report.same_text_linked == 1
    link = out.passages[0].also_reported_by[0]
    assert link.relationship == "same_text" and link.url == "https://b.example.net/2" and link.publisher == "B"


def test_short_identical_headlines_not_collapsed():
    out = process_records([rec(url="https://a.example.org/1", text="Breaking news"), rec(url="https://b.example.org/2", text="Breaking news")])
    assert len(out.passages) == 2


def test_long_document_is_chunked_with_metadata_preserved():
    sentences = " ".join(f"Sentence number {i} talks about the Riverton tram project." for i in range(60))
    out = process_records([rec(text=sentences, title="T", publisher="P")], RAGSettings(chunk_max_words=40))
    assert len(out.passages) > 3
    assert all(p.url == "https://a.example.org/x" and p.publisher == "P" and p.chunk_count == len(out.passages) for p in out.passages)
    assert [p.chunk_index for p in out.passages] == list(range(len(out.passages)))
    assert len({p.passage_id for p in out.passages}) == len(out.passages)


def test_passage_ids_are_deterministic():
    r = rec(url="https://a.example.org/x")
    assert process_records([r]).passages[0].passage_id == process_records([r]).passages[0].passage_id


# ------------------------------------------------------------------- chunker
def test_chunker_short_text_single_chunk_and_empty():
    assert chunk_text("One short sentence.") == ["One short sentence."]
    assert chunk_text("   ") == []


def test_chunker_respects_limit_and_overlaps():
    text = " ".join(f"Alpha{i} beta gamma delta." for i in range(10))   # 4 words/sentence
    chunks = chunk_text(text, max_words=12, overlap_sentences=1)
    assert all(len(c.split()) <= 12 for c in chunks) and len(chunks) > 1
    assert chunks[0].split(". ")[-1].startswith("Alpha2") or "Alpha2" in chunks[1]   # last sentence of chunk 0 repeated in chunk 1


def test_chunker_splits_single_huge_sentence():
    chunks = chunk_text(" ".join(["word"] * 50), max_words=20, overlap_sentences=0)
    assert [len(c.split()) for c in chunks] == [20, 20, 10]


def test_chunker_invalid_params():
    with pytest.raises(ValueError):
        chunk_text("x", max_words=0)
    with pytest.raises(ValueError):
        chunk_text("x", overlap_sentences=-1)

