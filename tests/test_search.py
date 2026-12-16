import pandas as pd
import pytest

from litrag import search


def test_bm25_weighs_rare_words_above_common_ones():
    idf = search.BM25([["the", "depot"], ["the", "route"], ["the", "route"]]).idf
    assert idf["depot"] > idf["route"] > idf["the"] > 0


def test_outdated_index_is_refused(tmp_path):
    (tmp_path / "local").mkdir()
    (tmp_path / "local" / "chunks.parquet").write_bytes(b"new chunks")
    (tmp_path / "local" / "chunks.faiss.txt").write_text("model old-hash", encoding="utf8")
    with pytest.raises(SystemExit):
        search.Searcher(tmp_path, {"embedding_model": "model", "retrieval": {}})


def test_fuse_prefers_items_found_by_both():
    assert search.fuse([["a", "b", "c"], ["c", "d"]])[0] == "c"
    assert search.fuse([[], ["x"]]) == ["x"]


@pytest.fixture
def searcher():
    s = search.Searcher.__new__(search.Searcher)  # without loading the model
    s.cfg = {"mode": "hybrid", "top_k": 3, "candidates": 10, "max_per_paper": 2}
    s.chunks = pd.DataFrame({"paper_id": ["p", "p", "p", "q"], "text": [
        "depot depot depot", "depot depot route", "depot route time", "attention depot model"]})
    s.bm25 = search.BM25([search.words(t) for t in s.chunks.text])
    s.dense = lambda query, n: [0, 1, 2, 3]
    return s


def test_one_paper_cannot_fill_the_results(searcher):
    assert list(searcher.search("x", mode="dense").paper_id) == ["p", "p", "q"]


def test_bm25_returns_nothing_when_no_word_matches(searcher):
    assert len(searcher.search("zebra", mode="bm25")) == 0
    assert list(searcher.search("attention", mode="bm25").paper_id) == ["q"]
