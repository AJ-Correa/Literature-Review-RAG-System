# litreview-rag

![ci](https://github.com/AJ-Correa/Literature-Review-RAG-System/actions/workflows/ci.yml/badge.svg)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MITNC-1.0](https://img.shields.io/badge/license-MITNC--1.0-green)

Ask questions about a whole literature review and get answers that cite the page they come from. Code checks every citation, a separate model checks every sentence against its source, and the system refuses when the papers have no answer.

It works for any research field. You describe the review in one config file. Here it runs on 1,182 papers on learning methods for vehicle routing, and on 930 papers on job-shop scheduling.

On 48 test questions that were written before any tuning and run once at the end, it answered all 36 answerable ones right and refused all 12 that the papers cannot answer.

```
$ python -m litrag.ask reviews/neural-vrp "What optimality gap does the original attention model of Kool et al. reach on TSP100 with greedy decoding?"

In Kool et al.'s Table 1, the attention model (AM) with greedy decoding reaches an optimality gap of 4.53% on TSP100 (n=100),
where the gap is measured with respect to the best value across all methods in that table. [1]

Check of each sentence against its source:
  1. supported by [1] "TSP | AM (greedy) | n=100 Gap: 4.53%"

  [1] Kool et al. (2019). Attention, learn to solve routing problems!. Table 1, p. 7. [kool2019attention]
```

## Results

One final run (`eval/results/final-run.txt`), with Claude Haiku writing the answers. Each set ran once, and nothing changed after the scores came in. The intervals are exact 95% binomial intervals.

|                                           | Untouched test set (48 questions) | Final set (40 questions on papers no earlier question used) |
| ----------------------------------------- | --------------------------------- | ----------------------------------------------------------- |
| Answerable questions answered right       | 36 of 36 (90% to 100%)            | 14 of 15 (68% to 100%), 1 refused                           |
| Unanswerable questions refused            | 12 of 12 (74% to 100%)            | 5 of 5 (48% to 100%)                                        |
| Right passage in the first 5 / first 12   | 94% / 100%                        | 93% / 93%                                                   |
| MRR                                       | 0.89                              | 0.86                                                        |
| Passages that help / average precision    | 13% / 0.83                        | 15% / 0.91                                                  |
| Time per answer, median (95th percentile) | 19 to 21 s (28 s); refusals 33 s  | 21 to 25 s (33 s); refusals 34 s                            |

Search takes about 10 seconds of that (13 s at the 95th percentile). Most of it goes to the two Claude requests that split the question and pick the paper. Recall is counted on the 36 and 15 questions whose answer passage is known. Usually only one or two of the 12 passages hold the answer, so the share of helpful passages stays low; the average precision shows that those passages come first.

The final set also has 10 questions that ask for a list of papers and 10 that ask for a summary across papers:

| Check                                                             | Result                                                           |
| ----------------------------------------------------------------- | ---------------------------------------------------------------- |
| List questions: papers named from a hand-built list               | 93%                                                              |
| List questions: named papers that are on the list                 | at least 55% (the lists missed relevant papers the system found) |
| Summary questions on topic, scored by hand                        | 10 of 10                                                         |
| Answer sentences backed by the passage they cite, checked by hand | 101 of 106; 5 miss a minor detail, none contradicts its source   |
| Citations pointing to the wrong passage                           | 0 of 106                                                         |
| Answers checked by the author against the papers                  | 19 of 19 right                                                   |

## How it works

```mermaid
flowchart TD
    A[config.yaml + seeds.csv] --> B[OpenAlex search, open PDFs,<br/>exact tables from arXiv HTML]
    B --> C["Chunks of 500 tokens by section;<br/>[12] becomes (Kool et al., 2019)"]
    C --> D[(FAISS + BM25,<br/>fused, then reranked)]
    Q[/Question/] --> R{One paper<br/>or many?}
    R -- one --> S[Split into paper + detail;<br/>Claude picks the paper among 30]
    S --> D
    D --> T[12 passages, 8 from that paper]
    T --> U[Answer as JSON,<br/>passage number per sentence]
    U --> V{{Code checks citations and numbers;<br/>NLI model checks each sentence}}
    V -- no answer --> X[Read the next 12 passages once,<br/>else refuse]
    R -- many --> M[Read 80 papers, 10 per request]
    M --> N{{Keep a finding only if its quote<br/>is in the paper}}
    N --> O[Summary, or mean and median<br/>computed in code]
    V -- answer --> Z[/Answer with sources<br/>and a check per sentence/]
    O --> Z
```

- **Hybrid search.** `bge-small-en-v1.5` embeddings in FAISS and BM25, merged by reciprocal rank fusion and reordered by the `bge-reranker-v2-m3` cross-encoder.
- **Questions that describe a paper without naming it** ("the solver that learns from easier instances") go through two extra Claude requests. One splits the question into the paper and the detail, and one picks the paper among 30 candidates. That paper gets 8 of the 12 places.
- **Code enforces citations.** The model answers in JSON with a passage number for every sentence. A cited passage that does not exist means a retry, then a refusal. A number that appears in no passage is flagged as not confirmed.
- **A separate NLI model checks every sentence.** DeBERTa-v3-large compares each sentence with the passage it cites. You see the supporting quote, or "NOT VERIFIED".
- **Questions about many papers** are planned as JSON validated against a schema, with year limits. Claude reads 80 papers, 10 per request and 5 requests at once, and keeps a finding only if its quote is in the paper. For averages, Claude reads each number again without the claim, and the system keeps it only if it is the paper's own result for the conditions in the question. The mean, median and range come from code.
- **Numbered citations** such as "[12]" are replaced by "(Kool et al., 2019)" from the paper's reference list, so the model can tell which work a sentence is about.
- **Two ways to write answers:** Claude Haiku through Claude Code, or a local model through Ollama. Everything else runs on your computer.

## Use it for your own review

You need Python 3.11 and one of two ways to write the answers. Neither needs an API key.

- **Local:** [Ollama](https://ollama.com) running, with `ollama pull qwen3:8b` (about 6 GB of GPU memory). Free, and nothing leaves your computer.
- **Claude:** [Claude Code](https://code.claude.com), installed and signed in. Better answers in our tests. It counts towards your own plan, and the passages for each answer are sent to Anthropic.

The first run downloads the embedding model, the reranker and the verifier from Hugging Face. An NVIDIA GPU makes indexing and reranking faster but is not required.

1. **Install**
  ```
   git clone https://github.com/AJ-Correa/Literature-Review-RAG-System.git
   cd Literature-Review-RAG-System
   python -m venv .venv
   .venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
   pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126   # NVIDIA GPU; use .../whl/cpu without one
   pip install -r requirements.txt -e .
  ```
2. **Create your review.** Copy `reviews/template` to `reviews/my-topic`.
3. **List the papers you already have** in `seeds.csv`. Each row needs a title or a DOI; a DOI is more reliable.
  ```
   title,year,doi
   "Attention, learn to solve routing problems!",2019,10.48550/arxiv.1803.08475
   ,,10.1038/s41746-020-00323-1
  ```
4. **Edit `config.yaml`.** Set at least `about`, `search.queries`, `search.must_match` and `search.from_year`, and `llm.use`.

  | Setting                                   | What it does                                                                                                                           |
  | ----------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
  | `about`                                   | Your topic in one line, so that the model understands your questions                                                                   |
  | `search.queries`                          | Finds more papers, in [OpenAlex](https://docs.openalex.org) filter syntax. Delete the `search` block to use only your own list.        |
  | `search.from_year`, `search.types`        | Publication years and kinds of work to keep                                                                                            |
  | `search.cited_by_at_least`                | Also adds papers that this many papers of your base cite, if they pass `must_match`. Finds landmark papers that a title search misses. |
  | `search.must_match`, `search.not_a_paper` | Patterns that every result must contain, and titles that are not papers                                                                |
  | `search.exclude`                          | OpenAlex ids of off-topic or duplicate papers to leave out                                                                             |
  | `chunks`, `embedding_model`               | How text is split, and the embedding model. The default reads English only. Changing either means running steps 5b and 5c again.       |
  | `retrieval`                               | Dense, BM25 or hybrid search, how many passages the model reads, the reranker                                                          |
  | `verifier`                                | The model that checks each sentence against its source                                                                                 |
  | `llm`                                     | `use: local` or `use: claude`, and for each, how many papers questions about many papers read                                          |

5. **Build the base**
  ```
   python -m litrag.ingest reviews/my-topic --pdfs    # a: metadata, abstracts, open-access PDFs, exact tables from arXiv
   python -m litrag.chunk reviews/my-topic            # b: split everything into chunks
   python -m litrag.search reviews/my-topic           # c: build the search index
  ```
   The ingest prints a coverage table. Check it before going on: if few papers have abstracts, improve the queries and run it again. Finished calls are cached in `.cache/`, so repeating a run is cheap. OpenAlex allows a small number of free searches per day.
6. **Ask questions**
  ```
   python -m litrag.ask reviews/my-topic                                     # several questions in a row
   python -m litrag.ask reviews/my-topic "What learning rate does POMO use?"
   python -m litrag.ask reviews/my-topic --llm claude                        # this run only, instead of config.yaml
   python -m litrag.search reviews/my-topic "What learning rate does POMO use?"   # only the passages, no LLM
  ```
  - **About one paper:** name it ("POMO", a title, "Kool et al. 2019") or describe it. With Claude an answer takes about 20 seconds.
  - **About many papers** ("Which papers since 2022 apply learning to orienteering problems?", "How do neural solvers handle time windows?"): with Claude it takes 30 seconds to 3 minutes. It says how many papers it read, and it can miss papers outside those.
  - **A number over many papers** ("What optimality gap do learned solvers report on TSP100?"): it lists each paper's result with the mean, median and range. With the local model this took 5 to 8 minutes on a laptop GPU (RTX 4060, 8 GB).
  - **If your question fits several values**, such as one per instance size, the answer names each with what it is for, and the program asks which one you mean. Reply in a few words, or press Enter for "in general".
  - **If the base has no answer**, it says so.
7. **Add what is missing** (optional), in `reviews/my-topic/local/`, with files named by the paper's `id` in `papers.parquet`. Create the folders if needed, then run step 5 again.

  | File                 | Content                                           |
  | -------------------- | ------------------------------------------------- |
  | `pdfs/<id>.pdf`      | A PDF you have access to                          |
  | `notes/<id>.md`      | Your notes on the paper                           |
  | `abstracts/<id>.txt` | An abstract, used only when no open one was found |

**Copyright.** Abstracts, PDFs, full text, chunks and notes stay in `local/`, which git ignores. Keep it that way: open access does not always mean you may republish. To reproduce the results here, build the index yourself from `papers.parquet`, which lists every paper with a link.

| File                                         | Content                                                                          | In git? |
| -------------------------------------------- | -------------------------------------------------------------------------------- | ------- |
| `papers.parquet`                             | One row per paper: id, title, authors, year, venue, DOI, link and citation count | yes     |
| `ids.csv`                                    | Every paper id ever given, so that ids never change. Keep it.                    | yes     |
| `coverage.md`                                | The coverage table                                                               | yes     |
| `local/papers.parquet`                       | The same table plus abstracts, notes and PDF paths                               | no      |
| `local/chunks.parquet`, `local/chunks.faiss` | The chunks and the search index                                                  | no      |

## How it was evaluated

**Six measures.** Recall@k counts a hit when a passage from the right paper that contains the expected text is among the first k, so it still works when the chunks change; MRR rewards ranking that passage high. For context precision, Claude judges which of the 12 passages help answer the question. Faithfulness and citation correctness were checked by hand, sentence by sentence. Answer correctness is scored by rule: an answer is right when it gives every expected value. A question that the papers cannot answer counts as right only when it is refused. Latency is wall-clock time per question.

**A judge for the answers the rules cannot read.** Answers that give the expected value and also other values, each labelled with its setting or source, fail the rules. Claude judges only those. On 35 such answers that were also judged by hand, it agreed on 32 and was stricter on the other 3. In the final run it judged 14 answers and called all 14 right, which matched the hand check.

**Keeping the tests clean.** All tuning used separate question sets. The 48-question test set was written before tuning and not looked at until the final run. The final 40 questions came from papers that no earlier question used; the author checked every expected answer and every list before the run.

**What changed the results.** On 72 questions that describe a paper without naming it, the right passage was at first in the first 12 for 81% to 88%. Splitting the question and letting Claude pick the paper raised that to 97% on the 40 tuning questions and 94% on the 32 kept aside, which were checked once. By hand, 67 of those 72 answers were right, and the 5 misses were all refusals. The job-shop review, which nothing was tuned for, got 22 and then 23 of 23 right in its last two runs.

**Tried and dropped.**

| Change                                                      | Measured effect                                                  |
| ----------------------------------------------------------- | ---------------------------------------------------------------- |
| Chunks of 250 tokens instead of 500                         | Right passage in the first 12: 80% against 88%                   |
| `bge-m3` embeddings instead of `bge-small`                  | No clear gain, and about 1.5 hours to index                      |
| 8 passages instead of 12                                    | 32 against 35 of 40 passages found                               |
| A local LLM as the judge                                    | Too generous                                                     |
| Asking the model what each number means before accepting it | Threw away right answers; a sentence-level NLI check replaced it |
| Keeping the column layout of tables in PDF text             | 85 of 102 right with it, 86 without                              |

## Tests

```
pytest
```

117 tests cover ingestion, chunking, search, the citation and number checks, and the schemas. To score your own questions, see the top of `eval/answers.py` (answers), `eval/retrieval.py` (search), `eval/context.py` (context precision) and `eval/lists.py` (list questions). `eval/generate.py` drafts questions from your papers; check each one in its paper before using it.

## License

The code is under the [MIT + No Claude license (MITNC-1.0)](LICENSE): MIT terms for everyone except Anthropic. It does not cover the papers, which belong to their authors and publishers.