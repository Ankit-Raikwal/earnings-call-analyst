import asyncio
import json
from dataclasses import replace

import pytest

from app.contradictions.check import Claim as CheckedClaim
from app.contradictions.check import ClaimCheck, PairCheck
from app.live.analyst import analyze_window, render
from app.live.copilot import Copilot
from app.live.flags import CallContext
from app.live.stt import LiveWord, Update
from app.live.windows import Planner, Triggers
from app.llm.client import LLMClient
from app.retrieval.search import Hit
from tests.fakes import FakeProvider, FakeTime, result

pytestmark = pytest.mark.anyio

SMALL = Triggers(
    min_new_words=5,
    min_gap=5.0,
    pause=0.8,
    max_wait=30.0,
    context_seconds=60.0,
    max_context_words=50,
    max_new_words=40,
)
CALL = CallContext(1, "ACME", "Acme Corp", "Q3 2020 earnings call")


def words(text: str, start: float, speaker: int | None = 0, step: float = 0.5) -> list[LiveWord]:
    """One word every `step` seconds from `start`, each lasting most of its step."""
    return [
        LiveWord(w, start + i * step, start + i * step + 0.4, speaker)
        for i, w in enumerate(text.split())
    ]


def final(ws: list[LiveWord], received: float | None = None) -> Update:
    return Update("final", ws[0].start, ws[-1].end, ws, received=received or ws[-1].end + 1)


# 14 words over 0-6.9 s, then 13 over 9.0-15.4 s.
OPERATOR = "Good afternoon and welcome to the Acme third quarter call. Over to our CEO."
CEO = "Revenue grew 38% to $32.7 million. We expect margins near 50% next year."


def test_a_window_is_cut_at_a_pause_once_enough_words_and_time_have_passed() -> None:
    planner = Planner(SMALL)
    # 14 words over 7 s, no pause: nothing is due yet.
    assert not planner.add(words(OPERATOR, 0.0), 8.0)
    # A pause before the next words (and a new label) cuts a window.
    assert planner.add(words(CEO, 9.0, speaker=1), 15.0)
    window = planner.take()
    assert window is not None and not planner.due
    assert (window.number, window.new_words, window.start) == (1, 14, 0.0)
    assert [(ln.turn, ln.new) for ln in window.lines] == [(1, True)]
    assert [t.label for t in planner.turns] == [0, 1]


def test_no_pause_for_a_long_while_cuts_anyway() -> None:
    planner = Planner(SMALL)
    long_talk = " ".join(f"w{i}" for i in range(70))  # 35 s without a pause
    assert planner.add(words(long_talk, 0.0), 36.0)
    # Cut after the word that ended 30 s in (w60), in windows of at most 40 new words.
    assert [planner.take().new_words, planner.take().new_words] == [40, 21]
    assert not planner.due


def test_take_covers_every_cut_since_the_last_window_and_caps_its_size() -> None:
    planner = Planner(replace(SMALL, max_new_words=30))
    planner.add(words(OPERATOR, 0.0), 8.0)
    planner.add(words(CEO, 9.0, speaker=1), 15.0)  # cut 1
    planner.add(words("Thanks. Next question please, operator, if there is one.", 17.0), 22.0)
    assert planner.add(words(OPERATOR, 23.0, speaker=2), 31.0)  # cut 2, before word 37
    window = planner.take()
    # Both cuts in one window, capped at 30 new words; the other 6 stay due.
    assert window.new_words == 30 and planner.due
    rest = planner.take()
    assert rest.new_words == 6 and not planner.due
    # What the capped window covered is the next one's context.
    assert not rest.lines[0].new and rest.lines[-1].new


def test_a_turn_split_by_the_window_start_shows_as_context_then_new() -> None:
    planner = Planner(SMALL)
    planner.add(words(OPERATOR, 0.0), 8.0)
    planner.add(words(CEO, 9.0, speaker=1), 15.0)
    planner.take()  # the operator
    # The CEO pauses mid-turn: a cut inside the turn.
    assert planner.add(words("And cash flow was strong.", 17.0, speaker=1), 20.0)
    planner.take()  # the CEO's first sentences
    planner.add(words("Thank you very much indeed everyone.", 30.0, speaker=1), 34.0)
    planner.flush()
    window = planner.take()
    assert [(ln.turn, ln.new) for ln in window.lines] == [(1, False), (2, False), (2, True)]
    assert window.lines[2].text == "And cash flow was strong. Thank you very much indeed everyone."


def planner_with_turns() -> Planner:
    planner = Planner(SMALL)
    planner.add(words(OPERATOR, 0.0, speaker=0), 8.0)
    planner.add(words(CEO, 9.0, speaker=1), 15.0)
    planner.add(words("What drove the margin outlook?", 17.0, speaker=2), 20.0)
    planner.flush()
    return planner


def client(*outputs: dict) -> tuple[LLMClient, FakeProvider]:
    provider = FakeProvider(*(result(json.dumps(o), tokens=500) for o in outputs))
    return LLMClient(provider, default_model="fake-model"), provider


def output(speakers=(), claims=(), suggestions=()) -> dict:
    return {"speakers": list(speakers), "claims": list(claims), "suggestions": list(suggestions)}


def speaker(turn: str, role: str, name: str = "", affiliation: str = "") -> dict:
    return {"turn": turn, "role": role, "name": name, "affiliation": affiliation}


def ask(question: str, turn: str, quote: str) -> dict:
    return {"question": question, "why": "", "turn": turn, "quote": quote}


def test_render_marks_new_text_and_unidentified_speakers() -> None:
    planner = planner_with_turns()
    planner.turns[1].role, planner.turns[1].name = "company", "Jane Roe"
    window = planner.take()
    text = render(window, planner, company="Acme Corp", call="Q3 2020 earnings call", asked=["Q?"])
    assert "Identified so far:\n- Jane Roe: company" in text
    assert "[T1] S0, 0:00, who?, NEW:" in text
    assert "[T2] S1, 0:09, company (Jane Roe), NEW:" in text
    assert text.endswith("Questions you already suggested:\n- Q?")


async def test_quotes_are_located_and_kept_only_from_the_companys_new_words() -> None:
    planner = planner_with_turns()
    window = planner.take()
    llm, _ = client(
        output(
            speakers=[
                speaker("T1", "operator"),
                speaker("T2", "company", "Jane Roe", "CEO"),
                speaker("T3", "analyst", "Ann Lee", "Bank"),
            ],
            claims=[
                {"type": "metric", "claim": "Revenue grew 38%.", "turn": "T2",
                 "quote": "Revenue grew 38% to $32.7 million."},
                {"type": "guidance", "claim": "Made up.", "turn": "T2", "quote": "never said"},
                {"type": "risk", "claim": "Analyst view.", "turn": "T3",
                 "quote": "What drove the margin outlook?"},
            ],
            suggestions=[
                ask("What sets the 50% margin?", "[T2]", "We expect margins near 50% next year."),
                ask("Again?", "T1", "Over to our CEO."),
            ],
        )
    )  # fmt: skip
    r = await analyze_window(llm, planner, window, company="Acme", call="call", asked=[])

    assert r.identified == [1, 2, 3]
    assert (planner.turns[1].role, planner.turns[1].name) == ("company", "Jane Roe")
    [claim] = r.claims
    assert (claim.speaker, claim.quote.turn, claim.quote.new) == ("Jane Roe", 2, True)
    # Quote times come from its words: "Revenue" at 9.0 to "million." at 9.0 + 5 * 0.5.
    assert (claim.quote.start, claim.quote.end) == (9.0, 11.9)
    [suggestion] = r.suggestions
    assert suggestion.quote.text == "We expect margins near 50% next year."
    assert len(r.dropped) == 3  # quote not found, analyst claim, operator suggestion


class FakeChecker:
    def __init__(self, *outcomes: str | Exception) -> None:
        self.outcomes = list(outcomes)

    async def check(self, claim) -> ClaimCheck:
        item = self.outcomes.pop(0)
        if isinstance(item, Exception):
            raise item
        hit = Hit(7, "ACME", "filing", 3, None, "Item 7 · MD&A", "Revenue fell 5% in 2020.",
                  "7", ["7-3"], None, None, None, None, None, 0.5)  # fmt: skip
        pair = PairCheck(1, hit, item)
        if item == "contradiction":
            pair = PairCheck(1, hit, item, "They differ.", "Revenue fell 5%", "exact", 0, 15,
                             "Revenue fell 5%", "7-3")  # fmt: skip
        check = ClaimCheck(CheckedClaim(claim.type, claim.claim, claim.speaker, claim.quote.text))
        check.pairs.append(pair)
        return check


# The first window is the operator's turn alone; the CEO comes in the second.
OPERATOR_OUTPUT = output(speakers=[speaker("T1", "operator")])
CEO_OUTPUT = output(
    speakers=[speaker("T2", "company", "Jane Roe", "CEO")],
    claims=[
        {"type": "metric", "claim": "Revenue grew 38%.", "turn": "T2",
         "quote": "Revenue grew 38% to $32.7 million."},
        {"type": "guidance", "claim": "Margins near 50%.", "turn": "T2",
         "quote": "We expect margins near 50% next year."},
    ],
    suggestions=[ask("What sets the 50% margin?", "T2", "margins near 50% next year.")],
)  # fmt: skip


async def test_a_recorded_stream_publishes_speakers_suggestions_and_checked_claims() -> None:
    llm, provider = client(OPERATOR_OUTPUT, CEO_OUTPUT)
    events: list[dict] = []
    checker = FakeChecker("contradiction", RuntimeError("search is down"))
    copilot = Copilot(llm, CALL, publish=events.append, checker=checker, triggers=SMALL)
    await copilot.run([final(words(OPERATOR, 0.0)), final(words(CEO, 9.0, speaker=1))])

    assert len(provider.requests) == 2
    by_type: dict[str, list[dict]] = {}
    for e in events:
        by_type.setdefault(e["type"], []).append(e)
    assert [t["role"] for e in by_type["speakers"] for t in e["turns"]] == ["operator", "company"]
    [suggestion] = by_type["suggestion"]
    assert suggestion["quote"]["turn"] == 2 and suggestion["timing"]["spoken"] is None
    flagged, failed = by_type["claim"]
    assert flagged["outcome"] == "contradiction"
    assert (flagged["flag"]["quote"], flagged["flag"]["paragraph_id"]) == ("Revenue fell 5%", "7-3")
    # One claim failing to check doesn't stop the rest, and it's still reported.
    assert (failed["outcome"], failed["error"]) == ("unchecked", "search is down")
    window = by_type["window"][-1]
    assert (window["suggestions"], window["claims"], window["tokens"]) == (1, 2, 1000)


async def test_live_suggestions_that_repeat_a_quote_or_are_stale_are_skipped() -> None:
    time = FakeTime()
    twice = replace_suggestions(
        CEO_OUTPUT,
        ask("What sets the 50% margin?", "T2", "margins near 50% next year."),
        ask("Same words again?", "T2", "near 50% next"),
    )
    late = output(suggestions=[ask("Why 38%?", "T2", "Revenue grew 38%")])
    llm, _ = client(OPERATOR_OUTPUT, twice, late)
    events: list[dict] = []
    copilot = Copilot(
        llm, CALL, publish=events.append, triggers=SMALL, clock=time.clock, spoken=lambda t: t
    )
    time.now = 8.0
    copilot.on_final(final(words(OPERATOR, 0.0), 8.0))
    time.now = 15.0
    copilot.on_final(final(words(CEO, 9.0, speaker=1), 15.0))  # cut: the operator
    await asyncio.sleep(0)
    await copilot._windows
    time.now = 25.0
    copilot.on_final(final(words("To repeat: Revenue grew 38% overall.", 18.0, 1), 25.0))  # cut
    await asyncio.sleep(0)
    await copilot._windows  # the CEO's window
    # Much later, the last words come in: their suggestion arrives long after they were said.
    time.now = 200.0
    await copilot.finish()
    asked = [e["question"] for e in events if e["type"] == "suggestion"]
    assert asked == ["What sets the 50% margin?"]
    windows = [e for e in events if e["type"] == "window"]
    assert [w["skipped"] for w in windows] == [0, 1, 1]


def replace_suggestions(out: dict, *suggestions: dict) -> dict:
    return {**out, "suggestions": list(suggestions)}


async def test_windows_cut_while_the_model_is_busy_go_out_as_one() -> None:
    gate = asyncio.Event()

    class Slow(FakeProvider):
        async def complete(self, request):
            await gate.wait()
            return await super().complete(request)

    provider = Slow(*(result(json.dumps(output()), tokens=10) for _ in range(3)))
    llm = LLMClient(provider, default_model="fake-model")
    copilot = Copilot(llm, CALL, publish=lambda e: None, triggers=SMALL)
    copilot.on_final(final(words(OPERATOR, 0.0)))
    copilot.on_final(final(words(CEO, 9.0, speaker=1)))  # cut 1
    await asyncio.sleep(0)  # window 1 starts and waits on the model
    copilot.on_final(final(words("Thank you, and now to the next item please.", 17.0, 2)))
    copilot.on_final(final(words(OPERATOR, 23.0, speaker=0)))  # cuts 2 and 3 meanwhile
    gate.set()
    await copilot.finish()
    # Window 1, then one window for everything since: both cuts made while it ran, and
    # the last words, which the end of the call made due too.
    assert [r.window.new_words for r in copilot.results] == [14, 13 + 9 + 14]
