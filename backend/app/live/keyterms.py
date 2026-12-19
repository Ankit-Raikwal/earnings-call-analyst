"""Words the speech recognizer should expect on a company's call, picked from its 10-K.

Generic speech models mishear what they rarely hear: company and product names, and an
industry's own words ("fabless" comes out as "fabulous", "quartz" as "course"). Deepgram's
keyterm prompting takes a list of such terms and favours them while decoding. The list is
picked by a fixed rule, not by hand or by an LLM, so it is the same on every run and owes
nothing to the errors already seen on these calls:

- a word is a candidate if the filing's prose uses it at least MIN_COUNT times, everyday
  English rarely does (wordfreq Zipf frequency under MAX_ZIPF), and few other companies'
  10-Ks use it at all (at most MAX_BACKGROUND_SHARE of them), which drops filing
  boilerplate such as "goodwill" or "indemnify";
- candidates are ranked by count times how much more often the filing uses the word than
  everyday English does (log ratio), so a word has to be both frequent and unusual;
- the principal executive and financial officers come first, named from the signatures;
- the list stops at MAX_TERMS terms or TOKEN_BUDGET tokens (Deepgram allows 500 tokens and
  suggests 20-50 terms).

Terms come from the 10-K filed before the call (the fiscal year before it), so the list
holds nothing the call's listeners couldn't have known. The background is the other
companies' 10-Ks for the same year: the other calls' companies plus large companies
across sectors, in data/raw/10k/background.

Lists are built offline and stored in app/live/keyterms/<TICKER>.json, so live mode needs
neither the filings nor wordfreq (a dev dependency).

    uv run python -m app.live keyterms SITM HSY COP              # print the lists
    uv run python -m app.live keyterms SITM HSY COP --write      # store them
"""

import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from app.calls import earnings21
from app.config import settings
from app.filings.edgar import load_ref
from app.filings.tenk import text_blocks

STORE = Path(__file__).resolve().parent / "keyterms"

MIN_COUNT = 3
MAX_ZIPF = 4.0
MAX_BACKGROUND_SHARE = 0.15
MAX_TERMS = 50
TOKEN_BUDGET = 400

# Letters with inner apostrophes; hyphenated words count as their parts ("MEMS-based").
_WORD = re.compile(r"[A-Za-z](?:[A-Za-z']*[A-Za-z])?")
# Two lower-to-upper steps means words run together by a table ("LowerTotalAsia").
_RUN_TOGETHER = re.compile(r"[a-z][A-Z].*[a-z][A-Z]")
# Long all-caps tokens are units and labels ("MBOED"), not words people say.
_LONG_CAPS = re.compile(r"^[A-Z]{5,}$")

_SIGNATURE = re.compile(r"/s/\s*(.{0,200}?)(?=/s/|$)", re.S)
_NAME_PART = re.compile(r"[A-Z][A-Za-z'\-]*\.?$")
_TITLE_WORDS = {
    "chairman", "chairwoman", "chief", "director", "president", "executive", "vice",
    "senior", "lead", "principal", "controller", "treasurer", "secretary", "general",
}  # fmt: skip
_OFFICER = re.compile(r"(principal|chief)\s+(executive|financial)\s+officer", re.I)


@dataclass(frozen=True)
class Candidate:
    term: str
    count: int
    zipf: float
    background_share: float
    score: float


@dataclass(frozen=True)
class Keyterms:
    ticker: str
    # The filing the terms come from.
    accession: str
    fiscal_year: int
    filed: str
    officers: list[str]
    terms: list[str]


def filing_path(ticker: str, fiscal_year: int) -> Path:
    return Path(settings.raw_data_dir) / "10k" / f"{ticker}_10-K_FY{fiscal_year}.htm"


def background_paths(ticker: str, fiscal_year: int) -> list[Path]:
    """Other companies' 10-Ks for the same year: the other calls' and the background set."""
    root = Path(settings.raw_data_dir) / "10k"
    own = filing_path(ticker, fiscal_year)
    pattern = f"*_10-K_FY{fiscal_year}.htm"
    paths = [*root.glob(pattern), *(root / "background").glob(pattern)]
    return sorted(p for p in paths if p != own)


def words(blocks: Iterable[tuple[str, str]]) -> tuple[Counter, dict[str, Counter]]:
    """Word counts in the prose (tables skipped), keyed by lowercase with any "'s"
    dropped, and how each was written."""
    counts: Counter = Counter()
    forms: dict[str, Counter] = defaultdict(Counter)
    for kind, text in blocks:
        if kind == "table":
            continue
        for word in _WORD.findall(text.replace("\u2019", "'")):
            word = word.removesuffix("'s").removesuffix("'S")
            # Run-together table text, and abbreviations nobody says as written ("Int'l").
            if _RUN_TOGETHER.search(word) or "'" in word:
                continue
            key = word.lower()
            counts[key] += 1
            forms[key][word] += 1
    return counts, forms


def document_frequency(paths: Iterable[Path]) -> tuple[Counter, int]:
    """In how many of the filings each word appears, and how many filings there were."""
    df: Counter = Counter()
    n = 0
    for path in paths:
        counts, _ = words(text_blocks(path.read_bytes()))
        df.update(counts.keys())
        n += 1
    return df, n


def officers(blocks: Iterable[tuple[str, str]]) -> list[str]:
    """The principal executive and financial officers, from the signatures, as "First
    Last" (initials and suffixes dropped, all-caps names in title case)."""
    text = "\n".join(t for _, t in blocks)
    found: list[str] = []
    for match in _SIGNATURE.finditer(text):
        signed = match.group(1)
        parts: list[str] = []
        for raw_token in signed.split():
            token = raw_token.rstrip(",")
            if not _NAME_PART.match(token) or token.lower().strip(".") in _TITLE_WORDS:
                break
            if parts and token == parts[0]:
                break  # the name printed again under the signature
            parts.append(token)
            # "Don E. Wallette, Jr.": a comma ends the name, before any suffix.
            if len(parts) == 4 or raw_token.endswith(","):
                break
        rest = signed[len(" ".join(parts)) :]
        if not _OFFICER.search(rest):
            continue
        name = [p for p in parts if len(p.rstrip(".")) > 1 and p.rstrip(".").lower() != "jr"]
        if len(name) < 2:
            continue
        name = [p.capitalize() if p.isupper() else p for p in name]
        full = " ".join(p.rstrip(".") for p in name)
        if full not in found:
            found.append(full)
    return found


def candidates(
    counts: Counter, forms: dict[str, Counter], df: Counter, n_background: int
) -> list[Candidate]:
    from wordfreq import zipf_frequency

    total = sum(counts.values())
    out = []
    for key, count in counts.items():
        if count < MIN_COUNT or len(key) < 3:
            continue
        share = df[key] / n_background if n_background else 0.0
        if share > MAX_BACKGROUND_SHARE:
            continue
        zipf = zipf_frequency(key, "en")
        if zipf >= MAX_ZIPF:
            continue
        written = forms[key]
        form = written.most_common(1)[0][0]
        # Mostly lowercase means a common noun capitalized only at sentence starts.
        if written[key] >= 0.4 * count:
            form = key
        if _LONG_CAPS.match(form):
            continue
        # Zipf is log10 of uses per billion words; wordfreq gives 0 for unknown words.
        log_ratio = math.log10(count / total) + 9 - zipf
        out.append(Candidate(form, count, zipf, round(share, 3), round(count * log_ratio, 1)))
    return sorted(out, key=lambda c: -c.score)


def tokens(term: str) -> int:
    """A generous guess at a term's tokens: about one per three letters of each word."""
    return sum(math.ceil(len(w) / 3) for w in term.split())


def choose(ticker: str, names: list[str], ranked: list[Candidate]) -> list[str]:
    """Officers first, then the best candidates, within MAX_TERMS and TOKEN_BUDGET."""
    terms: list[str] = []
    # Words already covered, by a term or an officer's name ("Vashist").
    covered: set[str] = {ticker.lower()}  # the ticker is read out letter by letter, if at all
    budget = TOKEN_BUDGET
    for term in [*names, *(c.term for c in ranked)]:
        if len(terms) == MAX_TERMS or tokens(term) > budget:
            break
        if term.lower() in covered:
            continue
        terms.append(term)
        covered.update(term.lower().split())
        budget -= tokens(term)
    return terms


def pick(ticker: str, fiscal_year: int) -> tuple[Keyterms, list[Candidate]]:
    path = filing_path(ticker, fiscal_year)
    blocks = text_blocks(path.read_bytes())
    ref = load_ref(path)
    df, n_background = document_frequency(background_paths(ticker, fiscal_year))
    counts, forms = words(blocks)
    ranked = candidates(counts, forms, df, n_background)
    names = officers(blocks)
    terms = choose(ticker, names, ranked)
    return (
        Keyterms(
            ticker=ticker,
            accession=ref.accession if ref else "",
            fiscal_year=fiscal_year,
            filed=ref.filed if ref else "",
            officers=names,
            terms=terms,
        ),
        ranked,
    )


def save(keyterms: Keyterms, extra: dict[str, Any] | None = None) -> Path:
    STORE.mkdir(exist_ok=True)
    path = STORE / f"{keyterms.ticker}.json"
    rule = {
        "min_count": MIN_COUNT,
        "max_zipf": MAX_ZIPF,
        "max_background_share": MAX_BACKGROUND_SHARE,
        "max_terms": MAX_TERMS,
        "token_budget": TOKEN_BUDGET,
        **(extra or {}),
    }
    record = {**asdict(keyterms), "rule": rule}
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def load(ticker: str) -> tuple[str, ...]:
    """The stored terms for a company's calls, or none if there is no list."""
    try:
        data = json.loads((STORE / f"{ticker}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ()
    return tuple(data.get("terms") or ())


def for_audio(audio: Path) -> tuple[str, ...]:
    """The terms for an Earnings-21 call's audio file, or none for any other audio."""
    ticker = next((t for t, f in earnings21.CALLS.items() if f == audio.stem), None)
    return load(ticker) if ticker else ()
