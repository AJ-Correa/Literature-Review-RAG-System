# litreview-rag

A RAG assistant over the literature on neural methods for vehicle routing. It is meant to cite the source papers for every claim and to refuse when the base has no answer.

**Status: ingestion only.** Retrieval, evaluation and the API are not built yet.

## The paper base

`data/papers.parquet` has one row per paper, from two sources:

- **Cited by my papers:** every paper cited by [FiLMMeD](https://arxiv.org/abs/2604.28102), TuneNSearch (Computers & Operations Research, 2026) and [Locally Augmented Preferences](https://arxiv.org/abs/2608.24859), plus these three papers (`data/seeds.csv`).
- **Found by search:** papers since 2015 with a routing term and a neural term in the title, from OpenAlex. The queries are in `config.yaml`.

Coverage, as printed by the ingest:

| field | cited by my papers (132) | found by search (872) | all (1004) |
|---|---|---|---|
| abstract | 121 (92%) | 690 (79%) | 811 (81%) |
| problem | 98 (74%) | 754 (86%) | 852 (85%) |
| method | 104 (79%) | 758 (87%) | 862 (86%) |
| benchmark | 5 (4%) | 56 (6%) | 61 (6%) |
| doi | 122 (92%) | 817 (94%) | 939 (94%) |
| notes | 0 (0%) | 0 (0%) | 0 (0%) |
| pdf_path | 80 (61%) | 326 (37%) | 406 (40%) |

Known limits:

- `problem`, `method` and `benchmark` are first-pass tags from regular expressions over title and abstract. Their accuracy has not been measured.
- The title search misses papers that do not name the problem in the title, and lets in a few off-topic ones.
- Missing abstracts are mostly Springer and Elsevier papers with no open abstract in OpenAlex, Semantic Scholar or arXiv.
- 186 papers have neither an abstract nor a PDF, only a title and metadata.

Only metadata, links and tags are published. Abstracts, PDFs, full text and notes stay in `data/local/`, which git ignores; running the ingest fetches the abstracts again. 18 of the 811 abstracts come from my own bibliography, so a fresh run gives 793.

## Reproduce

Python 3.11:

```
pip install -r requirements.txt -e .
python -m litrag.ingest          # rebuild the table; --pdfs also downloads open-access PDFs
pytest
```

OpenAlex gives a small free daily budget without a key. Finished calls are cached, so an interrupted run can be repeated. Results change as OpenAlex is updated.
