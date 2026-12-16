"""Build the paper table of one review: seeds.csv + literature search -> OpenAlex metadata -> parquet.

    python -m litrag.ingest reviews/neural-vrp          # metadata, abstracts, tags, coverage report
    python -m litrag.ingest reviews/neural-vrp --pdfs   # also download open-access PDFs (local only)

A review is a folder with config.yaml and seeds.csv. Writes papers.parquet (public) and
local/papers.parquet (adds abstract, notes and pdf_path) into it.
"""
import argparse
import hashlib
import json
import re
import time
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import requests
import yaml

CACHE = Path(__file__).resolve().parents[2] / ".cache"
PRIVATE = ["abstract", "notes", "pdf_path"]  # other authors' text and the user's own notes stay local

OPENALEX = "https://api.openalex.org/works"
FIELDS = ("id,doi,title,publication_year,type,authorships,primary_location,best_oa_location,"
          "locations,abstract_inverted_index,cited_by_count")
HEADERS = {"User-Agent": "litreview-rag/0.1"}


def fetch(method, url, pause=0.15, **kw):
    """Cached HTTP call. Returns text, or None on 404. Raises on any other failure."""
    key = hashlib.sha1(json.dumps([method, url, kw], sort_keys=True).encode()).hexdigest()
    path = CACHE / key
    if path.exists():
        return path.read_text(encoding="utf8") or None
    for attempt in range(6):
        time.sleep(pause)
        try:
            r = requests.request(method, url, headers=HEADERS, timeout=90, **kw)
        except requests.ConnectionError:
            time.sleep(5 * (attempt + 1))
            continue
        if r.status_code == 429 or r.status_code >= 500:
            if r.headers.get("X-RateLimit-Remaining") == "0":
                raise RuntimeError("OpenAlex daily budget used up; rerun tomorrow (finished calls are cached)")
            time.sleep(5 * (attempt + 1))
            continue
        break
    else:
        raise RuntimeError(f"gave up after 6 attempts: {url}")
    if r.status_code != 404:
        r.raise_for_status()
    CACHE.mkdir(parents=True, exist_ok=True)
    text = "" if r.status_code == 404 else r.text
    path.write_text(text, encoding="utf8")
    return text or None


# ---------- normalization ----------

def norm(title):
    ascii_ = unicodedata.normalize("NFKD", title or "").encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", ascii_.lower())


def title_key(title):
    """Title without articles, plurals and punctuation: equal keys mean the same paper."""
    words = re.findall(r"\w+", unicodedata.normalize("NFKD", title or "").lower().replace("travell", "travel"))
    return norm("".join(re.sub(r"(?<=\w{3})s$", "", w) for w in words if w not in {"a", "an", "the"}))


def same_title(a, b):
    """Strict on purpose: fuzzy matching confuses "2-opt" with "3-opt" and gives a paper the wrong abstract."""
    def variants(t):
        # "NAME: long title" and "long title: subtitle" also match the long part alone
        parts = [p for p in re.split(r":\s", t or "") if len(p.split()) >= 6]
        return {title_key(x) for x in [t, *parts]} - {""}
    return title_key(a) in variants(b) or title_key(b) in variants(a)


def clean(text):
    text = re.sub(r"<[^>]+>", " ", text or "")
    text = re.sub(r"\s+", " ", text).strip()
    return re.sub(r"^abstract[:.\s]+", "", text, flags=re.I)


def abstract_text(inverted):
    if not inverted:
        return ""
    words = sorted((pos, word) for word, positions in inverted.items() for pos in positions)
    text = clean(" ".join(w for _, w in words))
    return text if len(text) >= 150 else ""  # shorter ones are "158 p.", thesis notes, repeated titles


def arxiv_id(work):
    for loc in work.get("locations") or []:
        m = re.search(r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})", f"{loc.get('landing_page_url')} {loc.get('pdf_url')}")
        if m:
            return m[1]
    m = re.search(r"10\.48550/arxiv\.(\d{4}\.\d{4,5})", (work.get("doi") or "").lower())
    return m[1] if m else ""


def to_row(work):
    oa = work.get("best_oa_location") or {}
    source = (work.get("primary_location") or {}).get("source") or {}
    ax = arxiv_id(work)
    return {
        "openalex_id": (work.get("id") or "").rsplit("/", 1)[-1],
        "title": clean(work["title"]),
        "authors": [a["author"]["display_name"] for a in work["authorships"] if a["author"].get("display_name")],
        "year": work["publication_year"],
        "venue": source.get("display_name") or "",
        "doi": (work.get("doi") or "").replace("https://doi.org/", "").lower(),
        "abstract": abstract_text(work.get("abstract_inverted_index")),
        "cited_by_count": work.get("cited_by_count") or 0,
        # export.arxiv.org is the host arXiv asks scripts to use
        "pdf_url": f"https://export.arxiv.org/pdf/{ax}" if ax else oa.get("pdf_url") or "",
    }


# ---------- sources ----------

def openalex(flt):
    """All results of one OpenAlex filter. Page numbers, because cursor paging needs an API key."""
    out, page, total = [], 1, 1
    while len(out) < total:
        data = json.loads(fetch("GET", OPENALEX, pause=1.1, params={
            "filter": flt, "select": FIELDS, "per-page": 100, "page": page, "sort": "publication_date:desc"}))
        if not data["results"]:
            break
        out += data["results"]
        total, page = data["meta"]["count"], page + 1
    return [w for w in out if w.get("title")]


def arxiv_search(titles):
    """Title search on arXiv, 10 titles per request (it throttles scripts hard). Returns {title: row} for matches."""
    ns, found = {"a": "http://www.w3.org/2005/Atom"}, {}
    for i in range(0, len(titles), 10):
        chunk = titles[i:i + 10]
        query = " OR ".join(f'ti:"{" ".join(re.findall(r"[A-Za-z0-9]+", t))}"' for t in chunk)
        try:
            xml = fetch("GET", "https://export.arxiv.org/api/query", pause=4,
                        params={"search_query": query, "max_results": 50})
        except (RuntimeError, requests.RequestException) as e:
            print(f"  WARNING arXiv stopped answering, {len(titles) - i} titles not checked, rerun later: {e}")
            break
        for e in ET.fromstring(xml).findall("a:entry", ns):
            name = clean(e.findtext("a:title", "", ns))
            ax = re.search(r"abs/(.+?)(v\d+)?$", e.findtext("a:id", "", ns))[1]
            row = {
                "openalex_id": "", "title": name,
                "authors": [a.findtext("a:name", "", ns) for a in e.findall("a:author", ns)],
                "year": int(e.findtext("a:published", "", ns)[:4]), "venue": "arXiv",
                "doi": f"10.48550/arxiv.{ax}", "abstract": clean(e.findtext("a:summary", "", ns)),
                "cited_by_count": 0, "pdf_url": f"https://export.arxiv.org/pdf/{ax}",
            }
            found |= {t: row for t in chunk if same_title(name, t)}
    return found


def best(works):
    """Of several versions of a paper: prefer one with an abstract, then the most cited."""
    return max(works, key=lambda w: (bool(w.get("abstract_inverted_index")), w.get("cited_by_count") or 0))


def resolve_seeds(seeds):
    by_title = []
    titles = [re.sub(r"[^\w\s-]", " ", t) for t in seeds.loc[seeds.doi == "", "title"]]
    for i in range(0, len(titles), 8):  # one paid search covers 8 titles
        by_title += openalex("title.search:" + " OR ".join(f'"{" ".join(t.split())}"' for t in titles[i:i + 8]))
    rows = []
    for s in seeds.itertuples():
        row = None
        if s.doi:
            text = fetch("GET", f"{OPENALEX}/doi:{s.doi}", params={"select": FIELDS})
            if text:
                row = to_row(json.loads(text))
                if s.title and not same_title(row["title"], s.title):
                    print(f"  DOI/title mismatch, kept DOI: {s.title!r} -> {row['title']!r}")
        else:
            hits = [w for w in by_title if same_title(w["title"], s.title)]
            if hits:
                row = to_row(best(hits))
        if row is None and not s.title:
            print(f"  WARNING skipped, DOI not found and no title given: {s.doi or 'empty row'}")
            continue
        if row is None:
            row = arxiv_search([s.title]).get(s.title)
        if row is None:
            print(f"  not found online, metadata from seeds.csv only: {s.title}")
            row = {"openalex_id": "", "year": 0, "authors": [], "venue": "", "doi": s.doi, "abstract": "",
                   "cited_by_count": 0, "pdf_url": ""}
        # the user's bibliography is right about title and year; OpenAlex often has the preprint's
        rows.append(row | {"title": s.title or row["title"], "year": int(s.year or row["year"]), "source": "seed"})
    return rows


def search_literature(cfg, seed_rows):
    known_ids = {r["openalex_id"] for r in seed_rows} - {""}
    groups, dropped = {}, []
    for q in cfg["queries"]:
        for w in openalex(f"{' '.join(q.split())},from_publication_date:{cfg['from_year']}-01-01"):
            text = f"{w['title']} {abstract_text(w.get('abstract_inverted_index'))}"
            not_paper = w["type"] not in cfg["types"] or re.match(cfg["not_a_paper"], w["title"], re.I)
            if not_paper or not all(re.search(p, text, re.I) for p in cfg["must_match"]):
                dropped.append(w["title"])
            elif w["id"].rsplit("/", 1)[-1] not in known_ids and not any(same_title(w["title"], r["title"]) for r in seed_rows):
                groups.setdefault(title_key(w["title"]), []).append(w)
    print(f"  search: {len(groups)} new papers, {len(dropped)} off-topic hits dropped")
    return [to_row(best(g)) | {"source": "search"} for g in groups.values()]


def fill_abstracts(rows):
    """Abstracts from Semantic Scholar by DOI, then abstracts and free PDFs from arXiv by title."""
    missing = [r for r in rows if not r["abstract"] and r["doi"]]
    for i in range(0, len(missing), 400):
        chunk = missing[i:i + 400]
        try:
            text = fetch("POST", "https://api.semanticscholar.org/graph/v1/paper/batch", pause=3,
                         params={"fields": "abstract"}, json={"ids": [f"DOI:{r['doi']}" for r in chunk]})
        except (RuntimeError, requests.HTTPError) as e:
            print(f"  Semantic Scholar skipped: {e}")
            break
        for r, hit in zip(chunk, json.loads(text)):
            r["abstract"] = clean((hit or {}).get("abstract"))
    missing = [r for r in rows if not (r["abstract"] and r["pdf_url"])]
    hits = arxiv_search([r["title"] for r in missing])
    for r in missing:
        if hit := hits.get(r["title"]):
            r["abstract"] = r["abstract"] or hit["abstract"]
            r["pdf_url"] = r["pdf_url"] or hit["pdf_url"]
    print(f"  arXiv has {len(hits)} of the {len(missing)} papers still missing an abstract or a PDF link")


# ---------- table ----------

def add_ids(df):
    """Readable, stable ids such as kool2019attention; these are what answers cite."""
    stop = {"a", "an", "the", "on", "of", "for", "to", "and", "in", "with"}

    def make(r):
        last = norm(r.authors[0].split()[-1]) if len(r.authors) else "anon"
        words = [w for w in re.findall(r"[a-z0-9]+", r.title.lower()) if w not in stop]
        return f"{last or 'anon'}{r.year}{words[0] if words else ''}"

    df = df.sort_values(["source", "year", "title"], ascending=[True, True, True]).reset_index(drop=True)
    ids = df.apply(make, axis=1)
    n = ids.groupby(ids).cumcount()
    df.insert(0, "id", ids + n.map(lambda k: f"-{k + 1}" if k else ""))
    return df


def tag(text, patterns):
    return [name for name, p in patterns.items() if re.search(p, text, re.I)]


def add_tags(df, tags):
    text = df.title + ". " + df.abstract
    for field, patterns in tags.items():
        df[field] = [tag(t, patterns) for t in text]
    return df


def download_pdfs(df, review):
    folder = review / "local" / "pdfs"
    folder.mkdir(parents=True, exist_ok=True)
    failed = 0
    todo = [r for r in df.itertuples() if r.pdf_url and not (folder / f"{r.id}.pdf").exists()]
    for i, r in enumerate(todo, 1):
        time.sleep(3 if "arxiv.org" in r.pdf_url else 1)
        try:
            resp = requests.get(r.pdf_url, headers=HEADERS, timeout=60)
            ok = resp.ok and resp.content.startswith(b"%PDF")
        except requests.RequestException:
            ok = False
        if ok:
            (folder / f"{r.id}.pdf").write_bytes(resp.content)
        failed += not ok
        if i % 50 == 0:
            print(f"  pdfs {i}/{len(todo)}, {failed} failed", flush=True)
    print(f"  pdfs: {len(todo) - failed} downloaded, {failed} failed")


def add_local(df, review):
    """Files in <review>/local named by paper id: notes/<id>.md, pdfs/<id>.pdf, abstracts/<id>.txt (only used when no open one exists)."""
    def read(folder, name):
        p = review / "local" / folder / name
        return p.read_text(encoding="utf8").strip() if p.exists() else ""

    def pdf(i):
        p = review / "local" / "pdfs" / f"{i}.pdf"
        return p.relative_to(review).as_posix() if p.exists() else ""
    return df.assign(abstract=[a or read("abstracts", f"{i}.txt") for i, a in zip(df.id, df.abstract)],
                     notes=[read("notes", f"{i}.md") for i in df.id], pdf_path=df.id.map(pdf))


def coverage(df, tags):
    groups = {"seed papers": df[df.source == "seed"], "found by search": df[df.source == "search"], "all": df}
    out = ["| field | " + " | ".join(f"{k} ({len(g)})" for k, g in groups.items()) + " |", "|---" * 4 + "|"]
    for f in ["abstract", *tags, "doi", "notes", "pdf_path"]:
        cells = [f"{(n := int((g[f].str.len() > 0).sum()))} ({100 * n / max(len(g), 1):.0f}%)" for g in groups.values()]
        out.append(f"| {f} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("review", type=Path, help="folder with config.yaml and seeds.csv")
    ap.add_argument("--pdfs", action="store_true", help="download open-access PDFs to <review>/local/pdfs")
    args = ap.parse_args()
    cfg = yaml.safe_load((args.review / "config.yaml").read_text(encoding="utf8"))

    seeds = pd.read_csv(args.review / "seeds.csv", dtype=str, keep_default_na=False)
    rows = resolve_seeds(seeds)
    if cfg.get("search"):
        rows += search_literature(cfg["search"], rows)
    fill_abstracts(rows)
    df = add_tags(add_ids(pd.DataFrame(rows)), cfg["tags"])
    if args.pdfs:
        download_pdfs(df, args.review)
    df = add_local(df, args.review)

    (args.review / "local").mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.review / "local" / "papers.parquet", index=False)
    df.drop(columns=PRIVATE).to_parquet(args.review / "papers.parquet", index=False)
    report = coverage(df, cfg["tags"])
    (args.review / "coverage.md").write_text(report + "\n", encoding="utf8")
    print(report)


if __name__ == "__main__":
    main()
