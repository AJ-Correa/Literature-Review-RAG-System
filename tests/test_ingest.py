import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from litrag import ingest

REVIEWS = Path(__file__).parents[1] / "reviews"


def test_abstract_is_rebuilt_in_word_order():
    words = [f"w{i}" for i in range(60)]
    assert ingest.abstract_text({w: [i] for i, w in reversed(list(enumerate(words)))}) == " ".join(words)
    assert ingest.abstract_text({"158": [0], "p.": [1]}) == ""
    assert ingest.abstract_text(None) == ""


@pytest.mark.parametrize("a, b, same", [
    ("POMO: Policy Optimization", "Pomo - policy optimization", True),
    ("UniteFormer for the vehicle routing problem", "UniteFormer for Vehicle Routing Problems", True),
    ("DEG: Diffusion-Enhanced GFlowNet for Solving Vehicle Routing", "Diffusion-enhanced GFlowNet for solving vehicle routing", True),
    ("Learning 2-opt heuristics for the TSP", "Learning 3-opt heuristics for the TSP", False),
    ("Reinforcement learning for solving the VRP", "Reinforcement learning for solving stochastic VRP", False),
    ("Neural solvers for the VRP", "Neural solvers for the VRP with time windows", False),
    ("", "", False),
])
def test_same_title(a, b, same):
    assert ingest.same_title(a, b) is same


def test_ids_are_unique_and_readable():
    df = pd.DataFrame({"source": "seed", "year": 2019, "authors": [["Wouter Kool"], ["W. Kool"], []],
                       "title": ["Attention, learn", "Attention again", "The Thing"]})
    assert sorted(ingest.add_ids(df)["id"]) == ["anon2019thing", "kool2019attention", "kool2019attention-2"]


def test_known_papers_keep_their_id_when_others_arrive_or_leave():
    def table(*rows):
        return pd.DataFrame([dict(openalex_id=o, doi="", title=t, source="seed", year=2025, authors=["A Wang"]) for o, t in rows])
    old = ingest.add_ids(table(("W1", "Efficient b"), ("W2", "Efficient c"), ("W3", "Efficient d")))
    assert list(old.id) == ["wang2025efficient", "wang2025efficient-2", "wang2025efficient-3"]
    new = ingest.add_ids(table(("W0", "Efficient a"), ("W2", "Efficient c, renamed"), ("W3", "Efficient d")), old)
    assert dict(zip(new.openalex_id, new.id)) == {
        "W0": "wang2025efficient-4", "W2": "wang2025efficient-2", "W3": "wang2025efficient-3"}


def test_follow_references_adds_on_topic_papers_cited_often(monkeypatch):
    def work(i, title, refs=()):
        return {"id": f"https://openalex.org/{i}", "title": title, "publication_year": 2020, "type": "article",
                "authorships": [], "referenced_works": [f"https://openalex.org/{r}" for r in refs]}
    db = {w["id"][-2:]: w for w in [work("W1", "x", ["W3", "W4", "W5"]), work("W2", "y", ["W3", "W4", "W1"]),
                                    work("W3", "Neural routing"), work("W4", "Batch norm"), work("W5", "Neural routing too")]}
    monkeypatch.setattr(ingest, "works_by_id", lambda ids, fields: [db[i] for i in ids])
    cfg = {"cited_by_at_least": 2, "from_year": 2015, "types": ["article"], "not_a_paper": "erratum", "must_match": ["routing"]}
    found = ingest.follow_references(cfg, [{"openalex_id": "W1", "title": "x"}, {"openalex_id": "W2", "title": "y"}])
    assert [(r["title"], r["source"]) for r in found] == [("Neural routing", "references")]


@pytest.mark.parametrize("table", sorted(REVIEWS.glob("*/papers.parquet")), ids=lambda p: p.parent.name)
def test_public_table_has_no_private_columns(table):
    public = pd.read_parquet(table)
    assert not set(ingest.PRIVATE) & set(public.columns)
    assert public["id"].is_unique


def test_british_and_american_spellings_are_the_same_title():
    assert ingest.title_key("Modelling travelling patients") == ingest.title_key("Modeling traveling patients")
    assert ingest.title_key("A labelled dataset") == ingest.title_key("Labeled datasets")


def test_local_abstract_fills_gaps_and_stays_out_of_the_public_table(tmp_path):
    (tmp_path / "local" / "abstracts").mkdir(parents=True)
    for i in "ab":
        (tmp_path / "local" / "abstracts" / f"{i}.txt").write_text("private", encoding="utf8")
    public = pd.DataFrame({"id": ["a", "b"], "abstract": ["open", ""]})
    assert list(ingest.add_local(public, tmp_path).abstract) == ["open", "private"]
    assert list(public.abstract) == ["open", ""]


def test_seeds_need_only_a_doi_or_a_title(monkeypatch):
    work = {"title": "From OpenAlex", "publication_year": 2020, "authorships": []}
    monkeypatch.setattr(ingest, "fetch", lambda m, url, **kw: json.dumps(work) if url.endswith("10.1/known") else None)
    monkeypatch.setattr(ingest, "openalex", lambda flt: [])
    monkeypatch.setattr(ingest, "arxiv_search", lambda titles: {})
    seeds = pd.DataFrame([("", "", "10.1/known"), ("Only a title", "", ""), ("", "", "10.1/unknown")], columns=["title", "year", "doi"])
    assert [(r["title"], r["year"]) for r in ingest.resolve_seeds(seeds)] == [("From OpenAlex", 2020), ("Only a title", 0)]


def test_get_pdf_follows_the_link_of_a_landing_page(monkeypatch):
    def page(url, headers, timeout):
        body = b"%PDF-1.7" if url == "https://uni.edu/files/1.pdf?a=1&b=2" else b'<meta name="citation_pdf_url" content="/files/1.pdf?a=1&amp;b=2">'
        return SimpleNamespace(ok=True, url=url, content=body, text=body.decode(), headers={"Content-Type": "text/html"})
    monkeypatch.setattr(ingest.requests, "get", page)
    monkeypatch.setattr(ingest.time, "sleep", lambda s: None)
    assert ingest.get_pdf("https://uni.edu/item/1") == b"%PDF-1.7"
