# litreview-rag

Build a searchable base of papers for your own literature review, from a list of papers you already have and a search of the open literature. The goal is an assistant that answers questions about those papers, cites the source of every claim, and refuses when the base has no answer.

**Status:** you can ask questions on your own computer and get short answers with sources. Every sentence is checked against the passage it cites. Answers have been scored on 245 questions; a final test on untouched questions is still to come, and the API is not built.

## Use it for your own review

You need Python 3.11 and one of two ways to write the answers. No API key is needed for either.

- **Local:** [Ollama](https://ollama.com) with a model on your own computer (the default needs about 6 GB of GPU memory). Free, and nothing leaves your computer.
- **Claude:** an installed and signed-in [Claude Code](https://code.claude.com). Better answers in our tests. It counts towards your own plan, and the passages needed for each answer are sent to Anthropic.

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
   | `about` | Your topic in one line, so that the model understands your questions |
   | `chunks`, `embedding_model` | How text is split. The default model reads English only. |
   | `retrieval` | Search by meaning (`dense`), by words (`bm25`) or both (`hybrid`), how many chunks to return, and the reranker |
   | `verifier` | The model that checks each sentence of an answer against its source |
   | `llm` | `use: local` or `use: claude`, and the settings of each |

5. **Run it**

   ```
   python -m litrag.ingest reviews/my-topic --pdfs    # metadata, abstracts, open-access PDFs, exact tables from arXiv
   python -m litrag.chunk reviews/my-topic            # split everything into chunks
   python -m litrag.search reviews/my-topic           # build the search index
   ```

   The ingest prints a coverage table. Check it before going on: if few papers have abstracts, improve the queries and run it again. Finished calls are cached in `.cache/`, so repeating a run is cheap. OpenAlex allows a small number of free searches per day.

6. **Ask questions**

   ```
   ollama pull qwen3:8b                                                 # only for the local model
   python -m litrag.ask reviews/my-topic                                # several questions in a row
   python -m litrag.ask reviews/my-topic "What learning rate does POMO use?"
   python -m litrag.ask reviews/my-topic --llm claude                   # for this run only, instead of the setting in config.yaml
   python -m litrag.search reviews/my-topic "What learning rate does POMO use?"    # only the passages, no LLM
   ```

   - **About one paper:** name the method or paper, and the answer comes from its text. It usually takes 6 to 25 seconds on a laptop.
   - **Every sentence is checked.** Below the answer you see the place in the source that supports each sentence, or "NOT VERIFIED". Trust verified sentences more, and open the source for the others.
   - **About many papers** ("How do papers handle..."): it reads the `survey_papers` most relevant papers, `read_together` at a time, and keeps only findings with an exact quote.
   - **For a number over many papers** ("What is the average gap of..."): it looks at twice as many papers, reads each number a second time without knowing what was claimed, and lists the results with their mean, median and range. The calculation is done in code, not by the model. This took 5 to 8 minutes on a laptop GPU (RTX 4060, 8 GB).
   - **If your question fits several values**, such as one per instance size, it shows the answer and asks which one you mean. For a number over many papers it asks first, because that takes minutes. Reply in a few words, or press Enter for "in general".
   - **If the base has no answer**, it says so.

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
| `papers.parquet` | One row per paper: id, title, authors, year, venue, DOI, link and citations | yes |
| `ids.csv` | Every paper id ever given, so that ids never change. Keep it. | yes |
| `coverage.md` | The coverage table | yes |
| `local/papers.parquet` | The same table plus abstracts, notes and PDF paths | no |
| `local/chunks.parquet` | The chunks, each with its paper, section and page | no |
| `local/chunks.faiss` | The search index | no |

**Copyright:** abstracts, PDFs, full text and notes stay in `local/`, which git ignores. Keep it that way: open access does not always mean you may republish.

## Results

### Answers

245 questions from papers of two reviews: vehicle routing, and job shop scheduling as a second topic that nothing was tuned for. The answers come from Claude Haiku 5.5.

| Questions | Right | 95% interval |
|---|---|---|
| Job shop scheduling | 20 of 23 (87%) | 66% to 97% |
| Routing, papers not used before (`fresh-3`) | 35 of 41 (85%) | 71% to 94% |
| Routing, `fresh-2` | 31 of 34 (91%) | 76% to 98% |
| Routing, `dev` | 57 of 59 (97%) | 88% to 100% |
| Routing, `practice` | 81 of 88 (92%) | 84% to 97% |
| **All** | **224 of 245 (91%)** | 87% to 95% |
| **Answers with every sentence verified** | **118 of 124 (95%)** | 90% to 98% |

Read this with care:

- **The last three routing sets look better than real use.** They were used to find and fix problems. The first two rows are closer to it, but the program was also corrected after a first look at them.
- **Scoring is by rule and strict.** An answer with the right value and any other number for the same thing counts as a miss, even when the extra number is a correct detail. Of the 21 misses, about 7 are real errors by the author's AI assistant's reading: 3 refusals, 2 wrong or incomplete answers, 1 value from another paper, and 1 answer to a question without one.
- **An AI assistant (Claude) wrote or checked the questions.** Reading the answers showed several mistakes in the references. They were corrected for every model alike, but no person has checked the questions yet.

### Local model against Claude

The same questions and references, before the latest fixes:

| | qwen3:8b on a laptop | Claude Haiku 5.5 |
|---|---|---|
| Practice, right | 73 of 88 | 81 of 88 |
| Practice, right when every sentence is verified | 47 of 55 | 51 of 51 |

### Search

How often the passage with the answer is among the results, on 206 questions with a known passage:

| | First 5 | First 12 (what the model reads) | MRR |
|---|---|---|---|
| Routing, `fresh-3` (34 questions) | 97% | 97% | 0.85 |
| All five sets (206 questions) | 93% (88% to 96%) | 97% (94% to 99%) | 0.78 |

Most of these questions name the paper or method, which makes the search easier.

### What did not work

- **A language model as judge of the answers** was too generous, so scoring is by rule.
- **Asking the model what each number means** before accepting it threw away right answers. Checking whole sentences with a small separate model replaced it.
- **Keeping the column positions of tables in PDF text** did not help: 85 against 86 of 102 right.
- **What did help** for such tables was adding the text before a piece of a table, where its column names are: 39 instead of 27 of 57 right.

### The papers

`reviews/neural-vrp` has 1,182 papers: 132 seeds, 856 found by a title search since 2015, and 194 found because at least three papers of the base cite them. `reviews/neural-jssp` has 930, found with a config file and no change to the code for the topic.

| | Routing | Job shop |
|---|---|---|
| Papers | 1,182 | 930 |
| With usable full text | 569 | 231 |
| With exact tables | 364 | 53 |
| With an abstract | 987 | 600 |

- **References find what titles miss.** The title search alone missed S2V-DQN, DIFUSCO, DIMES, DeepACO and RL4CO.
- Most papers without full text are behind a paywall. 185 routing papers have only a title and metadata, and cannot be searched.
- 18 of the 987 abstracts were added by hand, so a fresh run gives fewer.

## Known limits

- **Verified is not proven.** A few verified answers were still wrong or incomplete. Open the cited page before you use an answer.
- **Right answers are often "not verified"**, mainly values from tables.
- **Questions over many papers** choose the right way to answer (10 of 10 tested), but the quality of those answers has not been scored. They read only the most relevant papers, so some can be missing.
- **Tables:** for papers on arXiv, tables come from the HTML that arXiv makes, so every value keeps its column name. For the others, the PDF text loses the columns, and such values are refused or wrong more often.
- **English only**, and names of methods are linked to papers only through citations like "(Smith et al., 2020)", not "[12]".
- Questions about details inside a paper can only work for papers with full text.
- A few off-topic papers remain, and recent papers that few others cite yet can be missing.
- PDFs that are scanned, garbled or not in English are skipped (5 of 574 in routing).
- Papers with unnumbered headings get coarse section names, and some appendices are lost.

## Tests

```
pytest
```

To score your own questions, see the top of `eval/answers.py` (answers), `eval/retrieval.py` (search) and `eval/routes.py` (one paper or many). `eval/generate.py` drafts questions from your papers. Check each of them in its paper: many drafts are wrong.

## License

The code is under the [MIT + No Claude license (MITNC-1.0)](LICENSE): MIT terms for everyone except Anthropic. It does not cover the papers, which belong to their authors and publishers.
