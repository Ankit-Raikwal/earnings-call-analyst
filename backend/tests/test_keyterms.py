from collections import Counter

import pytest

from app.live import keyterms
from app.live.keyterms import Candidate, choose, officers, words

SIGNATURES = [
    ("text", "Pursuant to the requirements of the Securities Exchange Act of 1934..."),
    (
        "table",
        "/s/ Rajesh Vashist | Chief Executive Officer and Director (Principal Executive "
        "Officer) | March 2, 2020 /s/ Don E. Wallette, Jr. | Executive Vice President and "
        "Chief Financial Officer (Principal Financial Officer) | March 2, 2020 "
        "/s/ MICHELE G. BUCK | Chairman of the Board, President and Chief Executive Officer "
        "/s/ Edward H. Frank | Director | March 2, 2020",
    ),
]


def candidate(term: str, score: float = 1.0) -> Candidate:
    return Candidate(term, 5, 1.0, 0.0, score)


def test_words_count_prose_only_and_skip_table_runs_and_abbreviations() -> None:
    counts, forms = words(
        [
            ("text", "SiTime's MEMS-based resonators. MEMS resonators, Int'l sales."),
            ("table", "MegaChips 2019 2018"),
            ("text", "LowerTotalAsia Pacific"),
        ]
    )
    assert counts["sitime"] == 1  # "'s" dropped
    assert counts["mems"] == 2  # hyphenated words count as their parts
    assert counts["resonators"] == 2
    assert "megachips" not in counts  # tables skipped
    assert "int'l" not in counts and "lowertotalasia" not in counts
    assert forms["mems"]["MEMS"] == 2


def test_officers_come_from_the_signatures_as_first_and_last_name() -> None:
    # Directors are left out; initials and "Jr." dropped; all-caps names in title case.
    assert officers(SIGNATURES) == ["Rajesh Vashist", "Don Wallette", "Michele Buck"]


def test_candidates_keep_frequent_unusual_words_the_background_rarely_uses() -> None:
    pytest.importorskip("wordfreq")
    counts = {"megachips": 30, "quartz": 6, "goodwill": 20, "company": 50, "fabless": 2}
    forms = {
        "megachips": Counter({"MegaChips": 30}),
        "quartz": Counter({"quartz": 5, "Quartz": 1}),
        "goodwill": Counter({"goodwill": 20}),
        "company": Counter({"company": 50}),
        "fabless": Counter({"fabless": 2}),
    }
    background = {"goodwill": 18}  # in 18 of 20 other 10-Ks: boilerplate
    ranked = keyterms.candidates(Counter(counts), forms, Counter(background), 20)
    # "company" is everyday English; "fabless" is used too few times.
    assert [c.term for c in ranked] == ["MegaChips", "quartz"]


def test_choose_puts_officers_first_and_skips_covered_words() -> None:
    ranked = [candidate("SiTime"), candidate("sitm"), candidate("Vashist"), candidate("MEMS")]
    assert choose("SITM", ["Rajesh Vashist"], ranked) == ["Rajesh Vashist", "SiTime", "MEMS"]


def test_choose_stops_at_the_term_limit(monkeypatch) -> None:
    monkeypatch.setattr(keyterms, "MAX_TERMS", 2)
    assert choose("X", [], [candidate("alpha"), candidate("beta"), candidate("gamma")]) == [
        "alpha",
        "beta",
    ]


def test_stored_lists_load_by_ticker_and_by_earnings21_audio(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(keyterms, "STORE", tmp_path)
    (tmp_path / "SITM.json").write_text('{"terms": ["SiTime", "quartz"]}', encoding="utf-8")
    assert keyterms.load("SITM") == ("SiTime", "quartz")
    assert keyterms.load("HSY") == ()
    assert keyterms.for_audio(tmp_path / "4385072.mp3") == ("SiTime", "quartz")
    assert keyterms.for_audio(tmp_path / "other.mp3") == ()
