import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from litrag import ingest

REVIEW = Path(__file__).parents[1] / "reviews" / "neural-vrp"
TAGS = yaml.safe_load((REVIEW / "config.yaml").read_text(encoding="utf8"))["tags"]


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


@pytest.mark.parametrize("field, text, expected", [
    ("problem", "A multi-depot VRP", {"MDVRP", "VRP"}),
    ("problem", "VRP with time windows (VRPTW)", {"VRPTW", "VRP"}),
    ("problem", "The vehicle routing problem", {"VRP"}),
    ("problem", "Flexible job shop", {"JSSP"}),
    ("problem", "Adam: stochastic optimization", set()),
    ("method", "A Transformer trained with reinforcement learning", {"RL", "Transformer/attention"}),
])
def test_tags(field, text, expected):
    df = ingest.add_tags(pd.DataFrame({"title": [text], "abstract": [""]}), TAGS)
    assert set(df[field][0]) == expected


def test_ids_are_unique_and_readable():
    df = pd.DataFrame({"source": "seed", "year": 2019, "authors": [["Wouter Kool"], ["W. Kool"], []],
                       "title": ["Attention, learn", "Attention again", "The Thing"]})
    assert sorted(ingest.add_ids(df)["id"]) == ["anon2019thing", "kool2019attention", "kool2019attention-2"]


def test_public_table_has_no_private_columns():
    public = pd.read_parquet(REVIEW / "papers.parquet")
    assert not set(ingest.PRIVATE) & set(public.columns)
    assert public["id"].is_unique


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
