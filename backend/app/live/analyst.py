"""What the live model makes of each window: who's speaking, follow-up questions worth
asking, and claims to check against the 10-K. One call per window.

- Speakers: each turn not yet identified gets a role (the company, an analyst or the
  operator) and a name, from how people are introduced, and a turn still being heard
  can be corrected. Diarization labels are shown as a hint only, since one label can
  cover several people.
- Suggestions: up to two follow-up questions an analyst on the call could ask about what
  was just said, each tied to a quote from the transcript.
- Claims: what the company's executives stated in the new words, in the same four types
  as the batch contradiction finder, each with its quote.

Every quote has to be found in the turn it names (app.analysis.grounding.locate) or the
item is dropped. Claims and suggestions both count only from the company's turns and
only from the new words: the context was looked at last time, and a first run that let
suggestions quote it asked the same questions window after window.
"""

import logging
import re
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from app.analysis.extract import ClaimType
from app.analysis.grounding import MatchKind, locate
from app.live.windows import Line, Planner, Role, Window
from app.llm import Completion, LLMClient, Message, TruncatedOutputError

logger = logging.getLogger(__name__)

PROMPT_VERSION = 1
MAX_SUGGESTIONS = 2


class SpeakerOutput(BaseModel):
    turn: str = Field(description="Turn label, e.g. T7")
    role: Literal["company", "analyst", "operator", "unknown"]
    name: str = Field(description="The person's name as introduced; empty if not known")
    affiliation: str = Field(description="Their title or firm, e.g. CFO or Morgan Stanley")


class ClaimOutput(BaseModel):
    type: ClaimType
    claim: str = Field(description="The claim in one plain sentence that stands on its own")
    turn: str
    quote: str = Field(description="Exact words from that turn's NEW text")


class SuggestionOutput(BaseModel):
    question: str = Field(description="The question, as an analyst would ask it")
    why: str = Field(description="What in the quote makes it worth asking, in a few words")
    turn: str
    quote: str = Field(description="Exact words from that turn's NEW text it follows up on")


class WindowOutput(BaseModel):
    speakers: list[SpeakerOutput]
    claims: list[ClaimOutput]
    suggestions: list[SuggestionOutput]


SYSTEM_PROMPT = """\
You follow a company's earnings call while it happens, as an analyst's assistant. Every \
half minute or so you get the latest stretch of the machine transcript, split into \
turns (T1, T2, ...). Turns marked NEW are what was said since you last looked; the rest \
is context. Do three things.

1. speakers: for each turn marked "who?", say who is talking; and if what a NEW turn \
says shows its identification is wrong, correct it. role is "company" for the \
company's executives and investor-relations staff, "analyst" for the analysts who ask \
questions, "operator" for the call operator, "unknown" if you can't tell yet. Use the \
introductions: someone who says "I'll now turn the call over to X" is not X, and the \
next speaker usually is; an analyst's turn usually starts right after the operator \
names them ("our next question comes from ... with ..."), and an executive answers. \
The safe-harbor statement is usually read by investor relations or the operator. The \
S-numbers come from automatic speaker separation and are often wrong (one S-number can \
be two people), so use them only as a weak hint. Give the name and title or firm as \
introduced; leave them empty if unknown.

2. claims: what the company's speakers state in the NEW text that an analyst could \
check against the company's annual report (Form 10-K):
- guidance: forward-looking targets, plans or expectations.
- metric: a reported financial or operating result with a number.
- risk: a specific risk or problem they say affects or could affect the business.
- event: a completed or announced corporate action (acquisition, divestiture, \
dividend or buyback change, restructuring, impairment, financing, a plant opening or \
closing).
Only claims from company turns. The safe-harbor statement (forward-looking statements, \
results may differ, risk factors in our filings) is never a claim. Skip greetings, \
thanks, vague optimism with nothing to check, and anything in the context: it was \
looked at last time.

3. suggestions: at most two follow-up questions an analyst on the call could ask about \
what the company just said in the NEW text: a number given without the context to \
judge it, a change from an earlier statement, a cause or plan left unexplained, a vague \
or sidestepped answer. Each must be specific to what was said, not a generic question \
any company would get, and not something already answered or already suggested, even \
in other words. Most windows deserve none; return an empty list rather than a weak \
question.

Every claim and suggestion needs the turn it comes from and a quote copied exactly, \
character for character, from that turn's NEW text as written here (errors and all), \
at most about 30 words, from a single turn. claim restates the claim in one plain \
sentence naming the company, the period and the number or direction.\
"""


@dataclass(frozen=True)
class Quote:
    """A quote found in the transcript."""

    turn: int
    text: str  # as transcribed
    match: MatchKind
    new: bool
    # Recording time of the first and last quoted word, and session time the final with
    # the last quoted word arrived.
    start: float
    end: float
    received: float


@dataclass(frozen=True)
class Suggestion:
    question: str
    why: str
    quote: Quote


@dataclass(frozen=True)
class Claim:
    type: str
    claim: str
    speaker: str  # name as identified, or "" if not known
    quote: Quote


@dataclass
class WindowResult:
    window: Window
    suggestions: list[Suggestion] = field(default_factory=list)
    claims: list[Claim] = field(default_factory=list)
    # Turns identified in this window.
    identified: list[int] = field(default_factory=list)
    # Why items were dropped, for the log and the eval.
    dropped: list[str] = field(default_factory=list)
    completion: Completion | None = None


def render(window: Window, planner: Planner, *, company: str, call: str, asked: list[str]) -> str:
    """The user message for one window."""
    people: dict[tuple[str, str], str] = {}
    for turn in planner.turns:
        if turn.role in ("company", "analyst") and turn.name:
            people.setdefault((turn.name, turn.role), turn.affiliation)
    lines = [f"Company: {company}. {call}, in progress.", ""]
    if people:
        lines.append("Identified so far:")
        lines += [
            f"- {name}: {role}{f', {aff}' if aff else ''}" for (name, role), aff in people.items()
        ]
        lines.append("")
    lines.append("Transcript:")
    seen: set[int] = set()
    for line in window.lines:
        turn = planner.turn(line.turn)
        assert turn is not None
        who = _who(turn.role, turn.name, turn.affiliation)
        mark = "NEW" if line.new else "context"
        head = f"[T{turn.number}] S{turn.label}, {_clock(line.words[0].start)}, {who}, {mark}"
        if line.turn in seen:
            head = f"[T{turn.number}] continued, {mark}"
        seen.add(line.turn)
        lines.append(f"\n{head}:\n{line.text}")
    if asked:
        lines.append("\nQuestions you already suggested:")
        lines += [f"- {q}" for q in asked]
    return "\n".join(lines)


def _who(role: Role | None, name: str, affiliation: str) -> str:
    if role is None or role == "unknown":
        return "who?"
    if role == "operator":
        return "operator"
    detail = ", ".join(p for p in (name, affiliation) if p)
    return f"{role} ({detail})" if detail else role


def _clock(seconds: float) -> str:
    return f"{int(seconds // 60)}:{int(seconds % 60):02d}"


def find_quote(window: Window, turn_label: str, quote: str) -> Quote | None:
    """Locate a quote in the lines of the turn it names; NEW lines first."""
    m = re.fullmatch(r"\s*\[?T?(\d+)\]?\s*", turn_label, re.IGNORECASE)
    if not m:
        return None
    number = int(m.group(1))
    lines = sorted((ln for ln in window.lines if ln.turn == number), key=lambda ln: not ln.new)
    for line in lines:
        if (found := locate(quote, line.text)) is not None:
            first, last = _word_span(line, found.start, found.end)
            return Quote(
                turn=number,
                text=line.text[found.start : found.end],
                match=found.kind,
                new=line.new,
                start=line.words[first].start,
                end=line.words[last].end,
                received=line.received[last],
            )
    return None


def _word_span(line: Line, start: int, end: int) -> tuple[int, int]:
    """Indices of the first and last words a character span of `line.text` touches."""
    first = last = None
    offset = 0
    for i, w in enumerate(line.words):
        w_end = offset + len(w.text)
        if w_end > start and offset < end:
            first = i if first is None else first
            last = i
        offset = w_end + 1
    return first or 0, last if last is not None else len(line.words) - 1


async def analyze_window(
    llm: LLMClient,
    planner: Planner,
    window: Window,
    *,
    company: str,
    call: str,
    asked: list[str],
    model: str | None = None,
    use_cache: bool = True,
) -> WindowResult:
    prompt = render(window, planner, company=company, call=call, asked=asked)
    messages: list[Message] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    try:
        # Windows use up to about 1,100 output tokens. The rate limiter reserves
        # max_tokens up front, so a tight cap is what lets two windows a minute fit the
        # free tier's 8K tokens a minute.
        parsed = await llm.complete_json(
            messages, WindowOutput, model=model, max_tokens=1500, use_cache=use_cache
        )
    except TruncatedOutputError:
        # Now and then the model reasons at length before answering; give it room once.
        parsed = await llm.complete_json(
            messages, WindowOutput, model=model, max_tokens=3000, use_cache=use_cache
        )
    out = parsed.value
    result = WindowResult(window, completion=parsed.completion)
    in_window = {ln.turn for ln in window.lines}

    for s in out.speakers:
        m = re.fullmatch(r"\s*\[?T?(\d+)\]?\s*", s.turn, re.IGNORECASE)
        turn = planner.turn(int(m.group(1))) if m else None
        if turn is None or turn.number not in in_window or s.role == "unknown":
            continue
        identity = (s.role, s.name.strip(), s.affiliation.strip())
        if identity != (turn.role, turn.name, turn.affiliation):
            # New, or corrected now that more of the turn has been heard.
            result.identified.append(turn.number)
            turn.role, turn.name, turn.affiliation = identity

    for c in out.claims:
        quote = find_quote(window, c.turn, c.quote)
        if quote is None:
            result.dropped.append(f"claim quote not found in {c.turn}: {c.quote!r}")
            continue
        turn = planner.turn(quote.turn)
        assert turn is not None
        if turn.role != "company":
            result.dropped.append(f"claim from a {turn.role or 'unidentified'} turn: {c.quote!r}")
            continue
        if not quote.new:
            result.dropped.append(f"claim quote is context, not new: {c.quote!r}")
            continue
        result.claims.append(Claim(str(c.type), c.claim, turn.name, quote))

    for s in out.suggestions[:MAX_SUGGESTIONS]:
        quote = find_quote(window, s.turn, s.quote)
        if quote is None:
            result.dropped.append(f"suggestion quote not found in {s.turn}: {s.quote!r}")
            continue
        turn = planner.turn(quote.turn)
        assert turn is not None
        if turn.role != "company":
            who = turn.role or "unidentified"
            result.dropped.append(f"suggestion on a {who} turn: {s.quote!r}")
            continue
        if not quote.new:
            result.dropped.append(f"suggestion quote is context, not new: {s.quote!r}")
            continue
        if s.question.strip() in asked:
            result.dropped.append(f"suggestion repeated: {s.question!r}")
            continue
        result.suggestions.append(Suggestion(s.question.strip(), s.why.strip(), quote))

    if result.dropped:
        logger.info("window %d dropped: %s", window.number, result.dropped)
    return result
