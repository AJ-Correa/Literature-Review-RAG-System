# litreview-rag

Build a searchable base of papers for your own literature review, from a list of papers you already have and a search of the open literature. The goal is an assistant that answers questions about those papers, cites the source of every claim, and refuses when the base has no answer.

**Status:** you can ask questions on your own computer and get short answers with sources. The answers have not been evaluated yet, and the API is not built.

## Use it for your own review

You need Python 3.11, and [Ollama](https://ollama.com) to write the answers on your own computer (the default model needs about 6 GB of GPU memory). No API keys are needed.

1. **Install**

   ```
   git clone https://github.com/AJ-Correa/Literature-Review-RAG-System.git
   cd Literature-Review-RAG-System
   python -m venv .venv
   .venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
   pip install -r requirements.txt -e .
   ```

   An NVIDIA GPU makes indexing faster but is not required. To use it on Windows, first run `pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126`.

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
   | `search.cited_by_at_least` | Also adds papers that this many papers of your base cite, if they pass `must_match`. Finds landmark papers that a title search misses. |
   | `search.must_match` | Patterns that every search result must contain, to drop off-topic papers |
   | `search.exclude` | OpenAlex ids of off-topic or duplicate papers to leave out |
   | `tags` | Your own columns (method, population, dataset...), filled by patterns over title and abstract |
   | `chunks`, `embedding_model` | How text is split. The default model reads English only. |
   | `llm` | The Ollama model that writes the answers, its context size and number of tries |
   | `retrieval` | Search by meaning (`dense`), by words (`bm25`) or both (`hybrid`), and how many chunks to return. `names` adds method names that the papers do not use for themselves. |

5. **Run it**

   ```
   python -m litrag.ingest reviews/my-topic --pdfs    # metadata, abstracts, tags, open-access PDFs
   python -m litrag.chunk reviews/my-topic            # split everything into chunks
   python -m litrag.search reviews/my-topic           # build the search index
   ```

   The ingest prints a coverage table. Check it before going on: if few papers have abstracts or tags, improve the queries or patterns and run it again. Finished calls are cached in `.cache/`, so repeating a run is cheap. OpenAlex allows a small number of free searches per day.

6. **Ask questions**

   ```
   ollama pull qwen3:8b
   python -m litrag.ask reviews/my-topic                                # several questions in a row
   python -m litrag.ask reviews/my-topic "What learning rate does POMO use?"
   python -m litrag.search reviews/my-topic "What learning rate does POMO use?"    # only the passages, no LLM
   ```

   - **About one paper:** name the method or paper, and the answer comes from its text. This took 10 to 100 seconds on the same laptop.
   - **About many papers** ("How do papers handle..."): it reads the `llm.survey_papers` most relevant papers one by one and keeps only findings with an exact quote.
   - **For a number over many papers** ("What is the average gap of..."): it looks at twice as many papers, reads each number a second time without knowing what was claimed, and lists the results with their mean, median and range. The calculation is done in code, not by the model. This took 5 to 8 minutes on a laptop GPU (RTX 4060, 8 GB).
   - **If a question about a number is too open**, it asks you back, for example which problem type and instance size. Answer, or type "in general". You set these details in `ask_about` in `config.yaml`.

   Name the method or paper you mean ("POMO", a full title, "Kool et al. 2019"), and its own text is searched first.

7. **Add what is missing** (optional), in `reviews/my-topic/local/`, with files named by the paper's `id` in `papers.parquet`. Then run step 5 again.

   | File | Content |
   |---|---|
   | `pdfs/<id>.pdf` | A PDF you have access to |
   | `notes/<id>.md` | Your notes on the paper |
   | `abstracts/<id>.txt` | An abstract, used only when no open one was found |

### What you get

| File | Content | In git? |
|---|---|---|
| `papers.parquet` | One row per paper: id, title, authors, year, venue, DOI, link, citations and your tags | yes |
| `ids.csv` | Every paper id ever given, so that ids never change. Keep it. | yes |
| `coverage.md` | The coverage table | yes |
| `local/papers.parquet` | The same table plus abstracts, notes and PDF paths | no |
| `local/chunks.parquet` | The chunks, each with its paper, section and page | no |
| `local/chunks.faiss` | The search index | no |

**Copyright:** abstracts, PDFs, full text and notes stay in `local/`, which git ignores. Keep it that way: open access does not always mean you may republish.

## Results on the example review

`reviews/neural-vrp` covers neural methods for vehicle routing: 132 seed papers, 856 found by a title search since 2015, and 194 found because at least three papers of the base cite them.

| field | seed papers (132) | found by search (856) | found in references (194) | all (1182) |
|---|---|---|---|---|
| abstract | 121 (92%) | 678 (79%) | 188 (97%) | 987 (84%) |
| problem | 98 (74%) | 748 (87%) | 132 (68%) | 978 (83%) |
| method | 104 (79%) | 732 (86%) | 160 (82%) | 996 (84%) |
| doi | 122 (92%) | 805 (94%) | 188 (97%) | 1115 (94%) |
| notes | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) |
| pdf_path | 80 (61%) | 344 (40%) | 150 (77%) | 574 (49%) |

- **References find what titles miss.** The title search alone missed S2V-DQN, DIFUSCO, DIMES, DeepACO and RL4CO. Following references found them.
- **Full text:** usable for 569 of the 1,182 papers. Another 428 have only an abstract. The other 185 have only a title and metadata, and cannot be searched. Most papers without full text are behind a paywall.
- **Abstracts:** 18 of the 987 were added by hand, so a fresh run gives fewer.
- **Tags:** on 50 random papers, 88% of the tags given were right and 91% of the tags that should be there were found. An AI assistant (Claude) did the labelling from titles and abstracts, and no person has checked it yet. The patterns were tuned on a different 100 papers. `Exact`, `Neural improvement` and `multi-task VRP` did badly (none right in this sample, with 1 to 3 cases each), so do not rely on them.

Retrieval and answer quality have not been measured yet. Those results will go here, including what did not work.

## Known limits

- **A source is not yet a proof.** Every number in an answer about one paper is read again in its passage, without showing the model what was claimed. If it belongs to another method or setting, the system tries again without the misleading passage, then refuses or marks the number "NOT CONFIRMED". This caught wrong numbers for POMO, the Attention Model and Deudon et al. in practice questions, but it misses some: in 18 practice questions (not an evaluation), 2 answers with a wrong table column got through, 1 correct number was marked, and 1 question was refused although its paper has the answer. Numbers found only in a table row therefore get their own warning. Claims without numbers are not checked this way. Open the cited page before you use an answer.
- Questions over many papers read only the most relevant ones, so papers can be missing.
- **Tables:** for papers on arXiv, tables are read from the HTML that arXiv makes of the LaTeX source, so every value keeps its full column name. In the example review that covers 360 of the 569 papers with full text. For the others, the PDF text loses the columns, and numbers from such a table get a warning.
- Tags come from patterns over title and abstract, so they miss what only the full text says.
- Questions about details inside a paper can only work for papers with full text.
- A few off-topic papers remain, and recent papers that few others cite yet can be missing.
- PDFs that are scanned, garbled or not in English are detected and skipped (5 of 574 in the example).
- Sections are found by pattern. Papers with unnumbered headings get coarse section names, some appendices are lost, and a few reference entries remain in the chunks.

## Tests

```
pytest
```

## License

The code is under the [MIT license](LICENSE). It does not cover the papers, which belong to their authors and publishers.
