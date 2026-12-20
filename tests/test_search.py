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
    s.cfg = {"mode": "hybrid", "top_k": 3, "candidates": 10, "max_per_paper": 2}
    s.cited, s.names = lambda question: [], {}
    s.top_papers = lambda question, n: []
    s.reranker = None
    s.chunks = pd.DataFrame({"chunk_id": list("abcd"), "paper_id": ["p", "p", "p", "q"], "text": [
        "depot depot depot", "depot depot route", "depot route time", "attention depot model"], "section": "Results", "page": 1})
    s.bm25 = search.BM25([search.words(t) for t in s.chunks.text])
    s.dense = lambda query, n, only=None: [0, 1, 2, 3] if only is None else list(only)
    return s


def test_one_paper_cannot_fill_the_results(searcher):
    assert list(searcher.search("x", mode="dense").paper_id) == ["p", "p", "q"]


def test_bm25_returns_nothing_when_no_word_matches(searcher):
    assert len(searcher.search("zebra", mode="bm25")) == 0
    assert list(searcher.search("attention", mode="bm25").paper_id) == ["q"]


def test_passages_of_a_cited_paper_join_the_candidates(searcher):
    searcher.cfg |= {"candidates": 1}
    assert "q" not in list(searcher.search("depot", mode="dense").paper_id)
    searcher.cited = lambda question: ["q"]
    assert "q" in list(searcher.search("depot", mode="dense").paper_id)


def test_reranker_decides_the_order(searcher):
    class Longest:
        def predict(self, pairs, batch_size):
            return np.array([len(text) for _, text in pairs])
    searcher.reranker = Longest()
    assert list(searcher.search("depot", mode="dense").chunk_id) == ["d", "a", "b"]


def test_papers_are_found_by_title_and_author():
    s = search.Searcher.__new__(search.Searcher)
    s.papers = pd.DataFrame([
        ("a", "Aspirin and the risk of stroke", 2020, ["Y. Wang"]),
        ("b", "Letters of the silk merchants", 2020, ["L. Wang"]),
        ("c", "Attention, learn to solve routing problems!", 2019, ["Wouter Kool"]),
        ("d", "Deep policy dynamic programming", 2022, ["Wouter Kool"]),
        ("e", "A long way", 2021, ["Ann Long"]),
    ], columns=["id", "title", "year", "authors"])
    for question, ids in {"What did Wang et al. (2020) find?": ["a", "b"],  # all matches, not a guess
                          "What did Kool et al. do?": ["c", "d"], "Kool 2022?": ["d"], "Smith and Kool (2019)?": ["c"],
                          "Who wrote attention, learn to solve routing problems?": ["c"], "How long did it take in 2021?": []}.items():
        assert s.cited(question) == ids, question


def test_papers_tell_which_paper_a_name_belongs_to():
    papers = pd.DataFrame([("old", "A proposal for a new method", 1953, ["Virginia Apgar"]), ("x", "Other work", 1999, ["Ann Lee"])],
                          columns=["id", "title", "year", "authors"])
    texts = ["We use the Apgar score (Apgar, 1953) here.", "the Newborn Scale (NS) (Apgar, 1953)", "by the Apgar score [Apgar 1953]",
             "The Apgar score (Apgar,\n1953) is a method (Lee, 1999).", "our method (Apgar, 1953)", "a method (Lee, 1999)"]
    s = search.Searcher.__new__(search.Searcher)
    s.names = search.names_of_papers(pd.DataFrame({"paper_id": list("abcdef"), "text": texts}), papers)
    assert s.introduced("What is a normal Apgar score?") == {"apgar score": ["old"]}
    assert s.introduced("Which method is best?") == {}  # two papers are cited for "method", and neither often enough


def test_the_table_with_the_best_cell_keeps_a_place(searcher):
    searcher.chunks.loc[2, ["section", "text"]] = ["Table 1", "P | Table 1\nTable 1. Cases.\nAspirin | 7k patients Deaths: 4"]
    searcher.cfg |= {"top_k": 2, "max_per_paper": 2}
    assert "c" in list(searcher.search("How many deaths with aspirin in 7,000 patients?", mode="dense").chunk_id)
    assert "c" not in list(searcher.search("Who led the project?", mode="dense").chunk_id)


def test_a_piece_of_a_pdf_table_gets_the_text_before_it():
    s = object.__new__(search.Searcher)
    s.chunks = pd.DataFrame({"paper_id": ["p", "p", "q"], "page": 3, "section": "Results",
                             "text": ["P | Results\nDrug Deaths Days", "P | Results\nA 4 30\nB 7 12", "Q | Results\n5 6 7"]})
    texts = list(s.with_headers(s.chunks).text)
    assert texts == ["P | Results\nDrug Deaths Days", "P | Results\nDrug Deaths Days\nA 4 30\nB 7 12", "Q | Results\n5 6 7"]


def test_the_detail_is_searched_inside_the_paper_that_is_described(searcher, monkeypatch):
    full, seen = searcher.search, []
    monkeypatch.setattr(searcher, "search", lambda q: full(q, mode="dense").head(1))
    monkeypatch.setattr(searcher, "top_papers", lambda q, n: [searcher.chunks.paper_id[3]])
    monkeypatch.setattr(searcher, "rerank", lambda q, hits: seen.append(q) or hits)
    hits = searcher.search_parts("?", {"paper": "a study of depots", "detail": "time"})
    assert seen[-1] == "time" and searcher.chunks.chunk_id[3] in set(hits.chunk_id) and hits.chunk_id.is_unique
    assert all(searcher.chunks.chunk_id[i] == c for i, c in hits.chunk_id.items())  # rows keep their number
    assert len(searcher.search_parts("?", None)) == 1


def test_papers_known_by_title_are_read_for_many_papers_but_are_no_passage(searcher):
    searcher.chunks.loc[3, "section"] = "Title"
    searcher.papers = pd.DataFrame({"id": ["p", "q"], "year": [2020, 2024]})
    assert "q" not in list(searcher.search("depot").paper_id)
    assert sorted(searcher.papers_about("depot", 5)) == ["p", "q"]
    assert searcher.papers_about("depot", 5, year_from=2022) == ["q"]


def test_the_chosen_paper_gets_its_places_without_reordering_the_others(searcher, monkeypatch):
    searcher.cfg |= {"top_k": 2, "chosen_places": 1}
    monkeypatch.setattr(searcher, "candidates", lambda q, parts: [])
    monkeypatch.setattr(searcher, "search", lambda q: searcher.chunks.iloc[[0, 1]])
    ids = list(searcher.search_parts("depot", {"paper": "p", "detail": "attention", "chosen": ["q"]}).chunk_id)
    assert ids == ["a", "d"]
    assert list(searcher.search_parts("depot", {"paper": "p", "detail": "attention", "chosen": ["q"]}, skip=2).chunk_id) == ["b"]
