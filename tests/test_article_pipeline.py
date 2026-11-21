from unittest.mock import MagicMock, patch
import sys
from src.ingestion.chunk import chunk_html
from src.ingestion.embed import load_articles
from src.retrieval.rag import citations_for, fallback_answer

def test_chunker_keeps_full_articles_without_mid_article_splits():
    html = "<p>Article 1</p><p>First complete rule.</p><p>Article 2a</p><p>Second complete rule.</p>"
    chunks = chunk_html(html, "32024R1689")
    assert [(c["article"], c["text"]) for c in chunks] == [
        ("1", "Article 1 First complete rule."),
        ("2a", "Article 2a Second complete rule."),
    ]

def test_load_articles_reads_html_files(tmp_path):
    (tmp_path / "32016R0679.html").write_text("<p>Article 5</p><p>Lawful processing.</p>", encoding="utf-8")
    assert load_articles(tmp_path)[0]["celex"] == "32016R0679"

def test_embed_corpus_embeds_articles_and_passes_version(tmp_path, monkeypatch):
    (tmp_path / "32016R0679.html").write_text("<p>Article 5</p><p>Lawful processing.</p>", encoding="utf-8")
    model = MagicMock()
    model.encode.return_value = MagicMock(tolist=lambda: [[0.1] * 384])
    fake_module = MagicMock(SentenceTransformer=MagicMock(return_value=model))
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)
    with patch("src.ingestion.embed.upsert_chunks", return_value=1) as upsert:
        from src.ingestion.embed import embed_corpus
        assert embed_corpus(tmp_path, "test-v") == 1
    assert upsert.call_args.args[2] == "test-v"

def test_fallback_is_cited_and_citations_are_structured():
    hits = [{"celex": "32024R1689", "article": "5", "content": "The following AI practices shall be prohibited."}]
    assert citations_for(hits) == [{"celex": "32024R1689", "article": "5"}]
    assert "[32024R1689 Art. 5]" in fallback_answer(hits)
