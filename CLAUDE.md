# litreview-rag

A question-answering system over research papers that must work for **any research field**. The vehicle routing review in
`reviews/neural-vrp` is only an example.

## Never hardcode solutions

- No code, prompt or setting may depend on facts of one field or one paper: no lists of method names, problem types, sizes,
  metrics or paper ids, and no patterns that only fit one topic.
- When a question fails, do not patch that case. Find the general cause and let the system work it out from the papers, the
  question or the data.
- Test: would this still work, unchanged, for a review on medicine or history? If not, it is hardcoded.
- The user of a review describes the topic and what to search for in its `config.yaml`. That is input. How the system finds,
  reads, checks and answers must not need any tuning per topic.
- Examples in prompts must not favour one field.
- If existing code breaks this rule, replace it, and show on the practice questions that the replacement is at least as good.
- Check a fix on new questions from papers that were not used to make it.
