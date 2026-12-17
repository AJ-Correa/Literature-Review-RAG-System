import numpy as np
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
    s.cfg = {"mode": "hybrid", "top_k": 3, "candidates": 10, "max_per_paper": 2, "from_named_papers": 2}
    s.names = {}
    s.named = lambda question: []
    s.reranker = None
    s.chunks = pd.DataFrame({"chunk_id": list("abcd"), "paper_id": ["p", "p", "p", "q"], "text": [
        "depot depot depot", "depot depot route", "depot route time", "attention depot model"]})
    s.bm25 = search.BM25([search.words(t) for t in s.chunks.text])
    s.dense = lambda query, n, only=None: [0, 1, 2, 3] if only is None else list(only)
    return s


def test_one_paper_cannot_fill_the_results(searcher):
    assert list(searcher.search("x", mode="dense").paper_id) == ["p", "p", "q"]


def test_bm25_returns_nothing_when_no_word_matches(searcher):
    assert len(searcher.search("zebra", mode="bm25")) == 0
    assert list(searcher.search("attention", mode="bm25").paper_id) == ["q"]


def test_named_paper_comes_first(searcher):
    searcher.named = lambda question: ["q"]
    for mode in ("dense", "hybrid"):
        assert list(searcher.search("depot", mode=mode).paper_id) == ["q", "p", "p"]


def test_reranker_decides_the_order(searcher):
    class Longest:
        def predict(self, pairs, batch_size):
            return np.array([len(text) for _, text in pairs])
    searcher.reranker = Longest()
    assert list(searcher.search("depot", mode="dense").chunk_id) == ["d", "a", "b"]


def test_papers_are_found_by_name_title_and_author():
    s = search.Searcher.__new__(search.Searcher)
    s.papers = pd.DataFrame([
        ("a", "POMO: Policy Optimization with Multiple Optima", "", 2020, ["Y. Kwon"], 9),
        ("b", "Heavy decoders generalize very well", "We propose a Light Encoder and Heavy Decoder (LEHD) model.", 2023, ["F. Luo"], 5),
        ("c", "GOAL: a generalist agent", "Our goal is one model. We train it with PPO.", 2025, ["D. Drakulic"], 1),
        ("d", "Attention, learn to solve routing problems!", "", 2019, ["Wouter Kool"], 99),
        ("e", "Deep policy dynamic programming", "", 2022, ["Wouter Kool"], 50),
    ], columns=["id", "title", "abstract", "year", "authors", "cited_by_count"])
    s.names = search.paper_names(s.papers, {"Attention Model": "d"})
    for question, ids in {"How does pomo train?": ["a"], "LEHD or POMO?": ["b", "a"], "What is the goal of routing?": [], "What is GOAL?": ["c"],
                          "Layers in the Attention Model?": ["d"], "What did Kool et al. do?": ["d"], "Kool et al. (2022)?": ["e"],
                          "Who wrote Attention, learn to solve routing problems?": ["d"], "POMO-like methods": []}.items():
        assert sorted(s.named(question)) == sorted(ids), question
    assert s.without_names("What loss does POMO use?").split() == "What loss does use?".split()
    assert s.without_names("POMO?") is None
