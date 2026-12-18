"""Check whether a cited passage really supports a sentence of an answer, and find the words that a reader can check.

    Verifier(cfg).check(question, sentence, passages) -> Check(label, score, passage number, quote)

Text is judged by a small entailment model on the CPU. Table rows are judged by code: the model cannot tell columns apart.
"verified" is meant to be nearly always right. "not verified" means "not sure", not "wrong".
"""
import math
import re
from collections import Counter, namedtuple

from litrag.ask import values
from litrag.tables import cells, initials, terms

# not conditions: references "[12]" and "(Lee et al. 2023)", and footnote marks "∗2"
REFERENCE = re.compile(r"\[[\d,;\s–-]+\]|\([^()]*\b(?:1[5-9]|20)\d\d[a-z]?\)|[*∗†‡§]\d+")
WINDOWS = 2  # stretches of each passage that the model reads
SURE = 0.95  # chosen on labelled pairs with MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli; another model needs its own value
Check = namedtuple("Check", "label score passage quote")  # passage counts from 1; 0 when no passage comes near


def numbers(text):
    """The numbers in a text with their sign: a gap of -3.9% is not a gap of 3.9%."""
    return set(values(text))


def unknown_names(sentence, text):
    """Names written with capitals or digits inside, such as ASPREE or GPT-4, that the passage has neither as they are nor spelled out."""
    names = {re.sub(r"(?<=[A-Z])s$", "", n) for n in re.findall(r"(?<![\w-])[A-Z][\w-]*[A-Z0-9][\w-]*", sentence)}  # TSPs is TSP
    return [n for n in names if not terms(n) <= terms(text) and n.lower() not in initials(text)]


def sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z\[(•0-9])", " ".join(text.split())) if s]


def weights(wanted, texts):
    """How much each wanted word tells the texts apart: words that are in few of them count more."""
    used = Counter(t for words in texts for t in words & wanted)
    return {t: math.log(1 + len(texts) / n) for t, n in used.items()}


def windows(sentence, text, n):
    """The n stretches of 1 to 3 sentences of a passage that share the most rare words with the sentence."""
    parts = sentences(text)
    words = [terms(p) for p in parts]
    weight, found = weights(terms(sentence), words), []
    for size in (1, 2, 3):
        for i in range(len(parts) - size + 1):
            shared = set().union(*words[i:i + size]) & weight.keys()
            found.append((sum(weight[t] for t in shared) - 0.3 * (size - 1), -size, " ".join(parts[i:i + size])))  # a longer one must add something
    return [w for *_, w in sorted(found, reverse=True)[:n]]


NEGATION = re.compile(r"\b(not|no|never|neither|nor|none|without|cannot)\b|n't\b|\bw/o\b", re.I)


def spelled(term, names):
    """The spellings of a term that the names of a table use: the same, or cut short as in "obj" and "avg len"."""
    if term in names or len(term) < 3 or not term.isalpha():
        return {term} & names
    return {n for n in names if len(n) >= 3 and n.isalpha() and (n.startswith(term) or term.startswith(n) or len(n) >= 4 and term.endswith(n))}


def unit(text):
    """What stands right after the first number: "%", "h", "hours"."""
    found = re.search(r"\d[\d.,]*\s*([^\W\d_]+|[%‰°€$£])", text)
    return found[1].lower() if found else ""


def in_tables(question, sentence, passages):
    """(passage number, quote) of the table cell that states the sentence, or None.

    The cell must have the number of the sentence, and no cell with another number may fit its words as well or better.
    So a wrong row, a wrong column and a left out condition all fail: every number in the names of the cell must be in the
    sentence or the question, but references such as [12] need not be. shortcut: sentences that compare several cells are
    never confirmed, upgrade when answers often compare values."""
    found = [(i, row, column, value, terms(f"{row} {column}"), numbers(value))
             for i, text in enumerate(passages, 1) if is_table(text) for row, column, value in cells(text)]
    claimed = numbers(sentence)
    if not claimed or not any(claimed & cell[5] for cell in found):
        return None
    heads = {cell[0]: terms(" ".join(passages[cell[0] - 1].split("\n")[:2])) for cell in found}
    titles = {i: (lambda t: terms(t) | initials(t))(passages[i - 1].split("\n")[0].rsplit(" | ", 1)[0]) for i in heads}
    in_title = set().union(*titles.values())
    names = set().union(*(cell[4] for cell in found))
    wanted = {n for t in terms(f"{question} {sentence}") | (initials(sentence) - in_title) for n in spelled(t, names)}  # the answer replies to the question
    weight = weights(wanted, [cell[4] for cell in found])

    def fits(cell):
        return sum(weight[t] for t in cell[4] & wanted) - 0.1 * len(cell[4] - wanted)

    best = max((cell for cell in found if claimed & cell[5]), key=fits)
    written = [unit(sentence[m.start():]) for m in re.finditer(r"(?<![\w.])\d", sentence) if numbers(sentence[m.start():].split()[0]) & best[5]]
    same_unit = unit(best[3]) and any(w.startswith(unit(best[3])) for w in written)

    def rival(cell):
        if claimed & cell[5] or fits(cell) < fits(best) - 1e-9:
            return False
        if same_unit and unit(cell[3]) != unit(best[3]) and not (cell[4] - best[4]) & wanted:  # the unit tells "Gap" from "Time"
            return False
        more, less = (cell[4] - best[4]) & wanted, (best[4] - cell[4]) & wanted
        return not (more and less and more <= in_title)  # "in the POMO paper" does not ask for the row of POMO

    _, row, column, value, own, has = best
    known = heads[best[0]] | own | in_title
    sizes = {t for t in terms(re.sub(r"(?<![\w.])\d[\d.,]*", " ", sentence)) if t[0].isdecimal()}  # 5000 in "Random5000"
    unexplained = [n for n in claimed if n not in has and f"{n:g}" not in known] or sizes - known
    said = f"{question} {sentence}"
    stated = numbers(said) | {float(t) for t in terms(said) if t.isdecimal()}  # also 100 in "TSP100"
    conditions = values(re.sub(REFERENCE, " ", f"{row} {column}"))  # "N 100 | s=1000" is about 100 nodes
    if any(not any(abs(n - s) < 1e-9 for s in stated) for n in conditions) or unexplained or bool(NEGATION.search(sentence)) != bool(NEGATION.search(f"{row} {column}")) or any(map(rival, found)):
        return None
    return best[0], f"{row} | {column}: {value}"


def is_table(text):
    return text.split("\n")[0].rsplit(" | ", 1)[-1].startswith("Table")


class Verifier:
    """Loads the model at the first use. Without a "verifier" in the config nothing is checked."""

    def __init__(self, cfg):
        self.name, self.model = cfg.get("verifier"), None

    def judge(self, pairs):
        """[(support, contradiction)]: how sure the model is, from 0 to 1, that each first text states the second, or denies it."""
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        if self.model is None:
            self.tokenizer = AutoTokenizer.from_pretrained(self.name)
            # on the CPU: the GPU is full. Not in int8: that is twice as fast, but ruins the scores of this model
            self.model = AutoModelForSequenceClassification.from_pretrained(self.name, dtype=torch.float32).eval()
        labels = {label.lower()[:6]: i for i, label in self.model.config.id2label.items()}
        out, order = [None] * len(pairs), sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]))  # alike lengths together: less padding
        for start in range(0, len(order), 8):
            batch = order[start:start + 8]
            inputs = self.tokenizer(*zip(*(pairs[i] for i in batch)), truncation="only_first", max_length=512, padding=True, return_tensors="pt")
            with torch.inference_mode():
                scores = self.model(**inputs).logits.softmax(-1)[:, [labels["entail"], labels["contra"]]].tolist()
            for i, score in zip(batch, scores):
                out[i] = tuple(score)
        return out

    def check(self, question, sentence, passages):
        """One passage has to support the whole sentence, and none may deny it. The quote is the best place to look, also when the label is "not verified"."""
        if not self.name:
            return Check("not checked", 0.0, 0, "")
        if (cell := in_tables(question, sentence, passages)) and not unknown_names(sentence, passages[cell[0] - 1]):
            return Check("verified", 1.0, *cell)
        found, claimed = [], numbers(sentence) - numbers(question)  # "(2025)" or "100 customers" only repeat the question
        for i, text in enumerate(passages, 1):
            if not is_table(text):
                head, body = text.split("\n", 1)
                same_names = not unknown_names(sentence, text)  # else it may be about another method
                found += [(i, same_names and claimed <= numbers(f"{head} {w}"), w, f"{head}: {w}") for w in windows(sentence, body, WINDOWS)]
        possible = [(i, quote, source) for i, ok, quote, source in found if ok]
        if not possible:  # no need to ask the model
            return Check("not verified", 0.0, *(found[0][0], found[0][2]) if found else (0, ""))
        scores = self.judge([(source, sentence) for *_, source in possible])
        denied = max(contradiction for _, contradiction in scores) >= SURE  # then the reader should see that stretch
        (support, _), (i, quote, _) = max(zip(scores, possible), key=lambda x: x[0][denied])
        return Check("verified" if support >= SURE and not denied else "not verified", round(support, 3), i, quote)
