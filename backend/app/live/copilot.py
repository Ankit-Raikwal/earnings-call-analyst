"""Live analysis while the call is under way: the transcript is cut into windows
(app.live.windows), each goes to the live model (app.live.analyst), and the claims it
finds go to the 10-K check (app.live.flags). Results are published as events next to the
transcript's.

One window is analyzed at a time. Windows are cut on the recording's clock, so a replay
of a recorded stream asks the same questions and hits the response cache. When the model
falls behind (a quota wait, a slow response), the next window covers everything said in
the meantime, and a suggestion that comes more than a minute after the words it follows
up on is skipped: the conversation has moved on. Claims queue for the verifier and are
never dropped.

Suggestion and claim events carry the session times the latency report needs: when the
quoted words were spoken and their final transcript arrived, when the window was cut,
when the model started and finished (and how long the provider itself took, the rest
being quota waits and retries), and when the verifier finished.

Events:
    speakers    turns identified: role, name, affiliation
    suggestion  a follow-up question and the quote it follows up on
    claim       a claim checked against the 10-K: its outcome, and the 10-K side if flagged
    window      what a window cost and produced, or why it failed
"""

import asyncio
import logging
from collections.abc import Callable
from contextlib import suppress
from typing import Any, Protocol

from app.contradictions.check import ClaimCheck
from app.live.analyst import Claim, Quote, WindowResult, analyze_window
from app.live.flags import CallContext
from app.live.stt import Update
from app.live.windows import Planner, Triggers, Window
from app.llm import LLMClient, LLMError

logger = logging.getLogger(__name__)

# A suggestion this long after its words were spoken has missed its moment.
STALE_AFTER = 60.0


class Checker(Protocol):
    async def check(self, claim: Claim) -> ClaimCheck: ...


def quote_json(q: Quote) -> dict[str, Any]:
    return {
        "turn": q.turn,
        "text": q.text,
        "start": round(q.start, 3),
        "end": round(q.end, 3),
        "match": q.match,
    }


def outcome(check: ClaimCheck) -> str:
    if check.contradictions:
        return "contradiction"
    if any(p.verdict == "consistent" and p.match is not None for p in check.pairs):
        return "consistent"
    return "unrelated"


def _overlap(a: Quote, b: Quote) -> bool:
    return a.turn == b.turn and a.start < b.end and b.start < a.end


def _r(seconds: float | None) -> float | None:
    return None if seconds is None else round(seconds, 3)


class Copilot:
    def __init__(
        self,
        llm: LLMClient,
        call: CallContext,
        *,
        publish: Callable[[dict[str, Any]], None],
        checker: Checker | None = None,
        model: str | None = None,
        triggers: Triggers | None = None,
        clock: Callable[[], float] | None = None,
        spoken: Callable[[float], float] | None = None,
        stale_after: float | None = STALE_AFTER,
        use_cache: bool = True,
    ) -> None:
        """`clock` is session time now; without one (a replay run as fast as possible),
        time is taken from the transcript as it arrives and nothing goes stale.
        `spoken` maps a time in the recording to the session time it was spoken."""
        self._llm = llm
        self.call = call
        self._publish = publish
        self._checker = checker
        self._model = model
        self._clock = clock
        self._spoken = spoken
        self._stale_after = stale_after if clock is not None else None
        self._use_cache = use_cache
        self.planner = Planner(triggers)
        # Questions already suggested, so the model doesn't repeat them, and what they
        # quoted, so a second question on the same words is skipped.
        self.asked: list[str] = []
        self._quoted: list[Quote] = []
        # Everything produced, for runs that report on it afterwards.
        self.results: list[WindowResult] = []
        self.checks: list[tuple[Claim, ClaimCheck | None]] = []
        self._now = 0.0
        self._due_since: float | None = None
        self._windows: asyncio.Task | None = None
        self._claims: asyncio.Queue[tuple[str, Claim, dict[str, Any]]] = asyncio.Queue()
        self._verifier: asyncio.Task | None = None
        self._ids = 0

    def now(self) -> float:
        return self._clock() if self._clock is not None else self._now

    def on_final(self, update: Update) -> None:
        """Take a final transcript update, and start a window when one is due."""
        self._now = update.received
        if self.planner.add(update.words, update.received):
            if self._due_since is None:
                self._due_since = self.now()
            if self._windows is None or self._windows.done():
                self._windows = asyncio.create_task(self._drain(), name="live-windows")

    async def run(self, updates: list[Update]) -> None:
        """Analyze a recorded stream as fast as the model allows, window by window."""
        for update in updates:
            if update.kind != "final":
                continue
            self._now = update.received
            if self.planner.add(update.words, update.received):
                self._due_since = self.now()
                await self._drain()
        await self.finish()

    async def finish(self) -> None:
        """The call is over: analyze what's left and wait for every check."""
        if self.planner.flush() and self._due_since is None:
            self._due_since = self.now()
        if self._windows is not None:
            await self._windows
        await self._drain()
        await self._claims.join()
        await self.aclose()

    async def aclose(self) -> None:
        for task in (self._windows, self._verifier):
            if task is not None and not task.done():
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task

    async def _drain(self) -> None:
        while self.planner.due:
            cut = self._due_since if self._due_since is not None else self.now()
            window = self.planner.take()
            assert window is not None
            # A window capped at its size leaves the rest due since the same cut.
            self._due_since = cut if self.planner.due else None
            await self._process(window, cut)

    async def _process(self, window: Window, cut: float) -> None:
        started = self.now()
        try:
            result = await analyze_window(
                self._llm,
                self.planner,
                window,
                company=self.call.company,
                call=self.call.name,
                asked=self.asked,
                model=self._model,
                use_cache=self._use_cache,
            )
        except LLMError as e:
            logger.warning("window %d failed: %s", window.number, e)
            self._publish(self._window_event(window, error=str(e)))
            return
        done = self.now()
        self.results.append(result)
        c = result.completion
        timing = {
            "cut": _r(cut),
            "started": _r(started),
            "done": _r(done),
            # The provider's own time; the rest of started..done waited on quota or retries.
            "llm": _r(c.latency_ms / 1000) if c is not None and not c.cached else 0.0,
        }

        if result.identified:
            self._publish({"type": "speakers", "turns": [self._turn(n) for n in result.identified]})
        skipped = 0
        for s in result.suggestions:
            if self._stale(s.quote) or any(_overlap(s.quote, q) for q in self._quoted):
                skipped += 1
                continue
            self.asked.append(s.question)
            self._quoted.append(s.quote)
            self._publish(
                {
                    "type": "suggestion",
                    "id": self._id("s"),
                    "window": window.number,
                    "question": s.question,
                    "why": s.why,
                    "quote": quote_json(s.quote),
                    "timing": {**self._quote_timing(s.quote), **timing},
                }
            )
        for claim in result.claims:
            timing_c = {**self._quote_timing(claim.quote), **timing}
            self._claims.put_nowait((self._id("c"), claim, {"window": window.number, **timing_c}))
        if result.claims and (self._verifier is None or self._verifier.done()):
            self._verifier = asyncio.create_task(self._verify(), name="live-verifier")
        self._publish(
            self._window_event(
                window,
                suggestions=len(result.suggestions) - skipped,
                skipped=skipped,
                claims=len(result.claims),
                dropped=len(result.dropped),
                tokens=c.total_tokens if c is not None else 0,
                cached=bool(c and c.cached),
                timing=timing,
            )
        )

    async def _verify(self) -> None:
        while True:
            claim_id, claim, timing = await self._claims.get()
            try:
                self._publish(await self._check(claim_id, claim, timing))
            finally:
                self._claims.task_done()

    async def _check(self, claim_id: str, claim: Claim, timing: dict[str, Any]) -> dict[str, Any]:
        event: dict[str, Any] = {
            "type": "claim",
            "id": claim_id,
            "window": timing.pop("window"),
            "kind": claim.type,
            "claim": claim.claim,
            "speaker": claim.speaker,
            "quote": quote_json(claim.quote),
            "outcome": "unchecked",
            "flag": None,
            "error": None,
        }
        if self._checker is None:
            self.checks.append((claim, None))
            return {**event, "timing": timing}
        started = self.now()
        try:
            check = await self._checker.check(claim)
        except Exception as e:
            # One claim failing (quota, search, a bad response) mustn't stop the others.
            logger.warning("checking claim %s failed: %s", claim_id, e)
            self.checks.append((claim, None))
            return {**event, "error": str(e), "timing": {**timing, "verify_started": _r(started)}}
        self.checks.append((claim, check))
        event["outcome"] = outcome(check)
        if flagged := check.contradictions:
            pair = flagged[0]
            event["flag"] = {
                "reason": pair.reason,
                "quote": pair.source_text,
                "match": pair.match,
                "title": pair.hit.title,
                "section": pair.hit.section,
                "document_id": pair.hit.document_id,
                "paragraph_id": pair.paragraph_id,
            }
        event["timing"] = {
            **timing,
            "verify_started": _r(started),
            "verify_done": _r(self.now()),
            "verify_llm": _r(check.llm_ms / 1000) if not check.cached else 0.0,
        }
        return event

    def _stale(self, quote: Quote) -> bool:
        if self._stale_after is None or self._spoken is None:
            return False
        return self.now() - self._spoken(quote.end) > self._stale_after

    def _quote_timing(self, quote: Quote) -> dict[str, Any]:
        spoken = self._spoken(quote.end) if self._spoken is not None else None
        return {"spoken": _r(spoken), "received": _r(quote.received)}

    def _turn(self, number: int) -> dict[str, Any]:
        turn = self.planner.turn(number)
        assert turn is not None
        return {
            "turn": number,
            "start": round(turn.start, 3),
            "label": turn.label,
            "role": turn.role,
            "name": turn.name,
            "affiliation": turn.affiliation,
        }

    def _window_event(self, window: Window, **fields: Any) -> dict[str, Any]:
        return {
            "type": "window",
            "number": window.number,
            "start": round(window.start, 3),
            "end": round(window.end, 3),
            "new_words": window.new_words,
            **fields,
        }

    def _id(self, prefix: str) -> str:
        self._ids += 1
        return f"{prefix}{self._ids}"
