# litreview-rag

Build a searchable base of papers for your own literature review, from a list of papers you already have and a search of the open literature. The goal is an assistant that answers questions about those papers, cites the source of every claim, and refuses when the base has no answer.

**Status:** collecting papers and splitting them into chunks works. Search, answers, evaluation and the API are not built yet.

## Use it for your own review

You need Python 3.11. No API keys are needed.

1. **Install**

   ```
   git clone https://github.com/AJ-Correa/Literature-Review-RAG-System.git
   cd Literature-Review-RAG-System
   python -m venv .venv
   .venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
   pip install -r requirements.txt -e .
   ```

2. **Create your review:** copy `reviews/template` to `reviews/my-topic`.

3. **List the papers you already have** in `seeds.csv`. Each row needs a title or a DOI; a DOI is more reliable.

   ```
   title,year,doi
   "Attention, learn to solve routing problems!",2019,10.48550/arxiv.1803.08475
   ,,10.1038/s41746-020-00323-1
   ```

4. **Edit `config.yaml`:**

   | Setting | What it does |
   |---|---|
   | `search.queries` | Finds more papers, in [OpenAlex](https://docs.openalex.org) filter syntax. Delete the `search` block to use only your own list. |
   | `search.must_match` | Patterns that every search result must contain, to drop off-topic papers |
   | `tags` | Your own columns (method, population, dataset...), filled by patterns over title and abstract |
   | `chunks`, `embedding_model` | How text is split. The default model reads English only. |

5. **Run it**

   ```
   python -m litrag.ingest reviews/my-topic --pdfs    # metadata, abstracts, tags, open-access PDFs
   python -m litrag.chunk reviews/my-topic            # split everything into chunks
   ```

   The ingest prints a coverage table. Check it before going on: if few papers have abstracts or tags, improve the queries or patterns and run it again. Finished calls are cached in `.cache/`, so repeating a run is cheap. OpenAlex allows a small number of free searches per day.

6. **Add what is missing** (optional), in `reviews/my-topic/local/`, with files named by the paper's `id` in `papers.parquet`. Then run step 5 again.

   | File | Content |
   |---|---|
   | `pdfs/<id>.pdf` | A PDF you have access to |
   | `notes/<id>.md` | Your notes on the paper |
   | `abstracts/<id>.txt` | An abstract, used only when no open one was found |

### What you get

| File | Content | In git? |
|---|---|---|
| `papers.parquet` | One row per paper: id, title, authors, year, venue, DOI, link, citations and your tags | yes |
| `coverage.md` | The coverage table | yes |
| `local/papers.parquet` | The same table plus abstracts, notes and PDF paths | no |
| `local/chunks.parquet` | The chunks, each with its paper, section and page | no |

**Copyright:** abstracts, PDFs, full text and notes stay in `local/`, which git ignores. Keep it that way: open access does not always mean you may republish.

## Results on the example review

`reviews/neural-vrp` covers neural methods for vehicle routing: 132 seed papers, plus 872 found by search since 2015.

| field | seed papers (132) | found by search (872) | all (1004) |
|---|---|---|---|
| abstract | 121 (92%) | 690 (79%) | 811 (81%) |
| problem | 98 (74%) | 754 (86%) | 852 (85%) |
| method | 104 (79%) | 758 (87%) | 862 (86%) |
| benchmark | 5 (4%) | 56 (6%) | 61 (6%) |
| doi | 122 (92%) | 817 (94%) | 939 (94%) |
| notes | 0 (0%) | 0 (0%) | 0 (0%) |
| pdf_path | 80 (61%) | 326 (37%) | 406 (40%) |

- **Abstracts:** 18 of the 811 were added by hand, so a fresh run gives about 793.
- **PDFs:** 77 of the 483 open-access links failed, many of them at publishers that refuse scripts.
- **Chunks:** 17,496, from 818 papers, 402 of them with full text. The other 186 papers have only a title and metadata, and are left out.

Retrieval and answer quality have not been measured yet. Those results will go here, including what did not work.

## Known limits

- Tags come from patterns, and their accuracy has not been measured.
- A title search misses papers that do not name the topic in the title, and lets in a few off-topic ones.
- PDFs that are scanned, garbled or not in English are detected and skipped (4 of 406 in the example).
- Sections are found by pattern. Papers with unnumbered headings get coarse section names, some appendices are lost, and a few reference entries remain in the chunks.

## Tests

```
pytest
```

## License

The code is under the [MIT license](LICENSE). It does not cover the papers, which belong to their authors and publishers.
