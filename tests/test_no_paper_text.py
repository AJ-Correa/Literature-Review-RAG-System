import json
from pathlib import Path

RESULTS = Path(__file__).parents[1] / "eval" / "results"


def test_committed_results_hold_no_quotes_from_papers():
    """Quotes of passages are other authors' text: keep full results in a review's local/ folder, not in git."""
    for path in RESULTS.glob("*.jsonl"):
        for line in path.read_text(encoding="utf8").splitlines():
            row = json.loads(line)
            assert "quotes" not in row, path.name
            assert "Check of each sentence" not in row.get("answer", ""), path.name
            assert "\n\n" not in row.get("note", ""), path.name  # the quoted findings come after the first paragraph
