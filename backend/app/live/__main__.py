"""Stream an Earnings-21 call into live speech-to-text, as if it were happening now, and
run the live copilot over a recorded stream.

uv run python -m app.live listen COP --minutes 2              # 1x, first two minutes
uv run python -m app.live listen SITM --start 30 --minutes 5 --no-cache   # fresh run
uv run python -m app.live analyze SITM --minutes 10           # suggestions and flags
uv run python -m app.live keyterms SITM HSY COP --write       # terms from each 10-K
"""

import argparse
import asyncio
import json
import logging
import statistics
import sys
from collections import Counter
from contextlib import aclosing
from pathlib import Path
from typing import Any

from app.calls import earnings21
from app.config import settings
from app.live import keyterms
from app.live.replay import Replay
from app.live.stt import StreamRequest, Update, get_live_transcriber


def _request(model: str, ticker: str, use_keyterms: bool) -> StreamRequest:
    terms = keyterms.load(ticker) if use_keyterms and settings.live_stt_keyterms else ()
    return StreamRequest(model=model, keyterms=terms)


def _clock(seconds: float) -> str:
    return f"{int(seconds // 60):02d}:{seconds % 60:04.1f}"


def _print_final(update: Update) -> None:
    runs: list[tuple[int | None, list[str]]] = []
    for w in update.words:
        if runs and runs[-1][0] == w.speaker:
            runs[-1][1].append(w.text)
        else:
            runs.append((w.speaker, [w.text]))
    for speaker, words in runs:
        label = "S?" if speaker is None else f"S{speaker}"
        print(f"[{_clock(update.start)}] {label}: {' '.join(words)}", flush=True)


async def _listen(args: argparse.Namespace) -> None:
    file_id = earnings21.CALLS[args.ticker]
    replay = Replay(
        earnings21.audio_path(file_id).read_bytes(),
        speed=args.speed,
        start=args.start * 60,
        duration=args.minutes * 60 if args.minutes else None,
    )
    transcriber = get_live_transcriber()
    request = _request(args.model, args.ticker, not args.no_keyterms)
    finals: list[Update] = []
    print(
        f"{args.ticker} ({file_id}): {replay.duration / 60:.1f} min from "
        f"{_clock(replay.offset)} at {args.speed:g}x, {transcriber.provider.name} {args.model}, "
        f"{len(request.keyterms)} keyterms"
    )
    stream = transcriber.stream(replay, request, use_cache=not args.no_cache)
    async with aclosing(stream) as updates:
        async for update in updates:
            if update.kind == "final":
                finals.append(update)
                _print_final(update)
            elif update.kind == "interim" and args.interim:
                print(f"  ~ {update.text}", flush=True)
            elif update.kind == "utterance_end" and args.interim:
                print("  -- utterance end", flush=True)

    words = [w for u in finals for w in u.words]
    # How long after the end of its audio each final arrived (from the recorded run).
    lags = sorted(u.received - (u.end - replay.offset) / args.speed for u in finals)
    print(
        f"\n{len(words)} words in {len(finals)} finals, {len({w.speaker for w in words})} speakers"
    )
    if len(lags) >= 2:
        p95 = statistics.quantiles(lags, n=20)[-1]
        print(f"final arrives after its audio: p50 {statistics.median(lags):.2f}s, p95 {p95:.2f}s")


async def _analyze(args: argparse.Namespace) -> None:
    from app import db
    from app.embeddings import get_embedding_client
    from app.live.copilot import Copilot
    from app.live.flags import FlagChecker, call_context
    from app.llm import get_llm_client

    file_id = earnings21.CALLS[args.ticker]
    replay = Replay(earnings21.audio_path(file_id).read_bytes())
    transcriber = get_live_transcriber()
    request = _request(settings.live_stt_model, args.ticker, not args.no_keyterms)
    if not transcriber.has_recording(replay, request):
        raise SystemExit(f"no recorded stream of {args.ticker}: run `python -m app.live listen`")
    async with aclosing(transcriber.stream(replay, request)) as stream:
        updates = [u async for u in stream]
    if args.minutes:
        updates = [u for u in updates if u.end <= args.minutes * 60]

    events: list[dict[str, Any]] = []
    pool = await db.create_pool()
    try:
        async with pool.acquire() as conn:
            source = f"earnings21:{file_id}"
            call_id = await conn.fetchval("select id from calls where source = $1", source)
            call = await call_context(conn, call_id) if call_id else None
        if call is None:
            raise SystemExit(f"{args.ticker} isn't stored: run `python -m app.calls load`")
        llm, embeddings = get_llm_client(), get_embedding_client()
        checker = None
        if not args.no_check:
            checker = FlagChecker(pool, llm, embeddings, call, model=settings.verifier_model)
        copilot = Copilot(llm, call, publish=events.append, checker=checker, model=args.model)
        await copilot.run(updates)
    finally:
        await pool.close()

    for e in events:
        at = _clock(e["quote"]["start"]) if "quote" in e else ""
        if e["type"] == "suggestion":
            print(f'[{at}] ASK {e["question"]}\n          on: "{e["quote"]["text"]}"')
        elif e["type"] == "claim":
            print(f"[{at}] {e['outcome'].upper()} {e['kind']}: {e['claim']}")
            if e["flag"]:
                print(f'          10-K ({e["flag"]["title"]}): "{e["flag"]["quote"]}"')
        elif e["type"] == "window" and e.get("error"):
            print(f"window {e['number']} failed: {e['error']}")
    windows = [e for e in events if e["type"] == "window"]
    outcomes = Counter(e["outcome"] for e in events if e["type"] == "claim")
    print(
        f"\n{len(windows)} windows,{sum(e.get('tokens', 0) for e in windows):,} tokens on "
        f"{args.model}; {sum(e.get('suggestions', 0) for e in windows)} suggestions, "
        f"{sum(e.get('dropped', 0) for e in windows)} items dropped; claims {dict(outcomes)}"
    )
    out = Path(settings.live_log_dir).parent / "live_analysis" / f"{args.ticker}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(events, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"events saved to {out}")


def _keyterms(args: argparse.Namespace) -> None:
    for ticker in args.tickers:
        picked, ranked = keyterms.pick(ticker, args.year)
        used = sum(keyterms.tokens(t) for t in picked.terms)
        print(
            f"{ticker}: {len(picked.terms)} terms (~{used} tokens) from the FY{picked.fiscal_year} "
            f"10-K filed {picked.filed}; officers {', '.join(picked.officers) or 'none found'}"
        )
        print("  " + ", ".join(picked.terms))
        shown = {t.lower() for t in picked.terms}
        if rest := [c.term for c in ranked if c.term.lower() not in shown][:15]:
            print("  next in line: " + ", ".join(rest))
        if args.write:
            print(f"  -> {keyterms.save(picked)}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    parser = argparse.ArgumentParser(prog="python -m app.live")
    commands = parser.add_subparsers(dest="command", required=True)
    listen = commands.add_parser("listen", help="replay a call into streaming speech-to-text")
    listen.add_argument("ticker", type=str.upper, choices=earnings21.CALLS)
    listen.add_argument("--speed", type=float, default=1.0, help="times real time (default 1)")
    listen.add_argument("--start", type=float, default=0.0, help="minutes into the call")
    listen.add_argument("--minutes", type=float, help="how much to play (default: the rest)")
    listen.add_argument("--model", default=settings.live_stt_model)
    listen.add_argument("--interim", action="store_true", help="also print interim results")
    listen.add_argument("--no-cache", action="store_true", help="stream even if recorded")
    analyze = commands.add_parser("analyze", help="run the copilot over a recorded stream")
    analyze.add_argument("ticker", type=str.upper, choices=earnings21.CALLS)
    analyze.add_argument("--minutes", type=float, help="only the first minutes of the call")
    analyze.add_argument("--model", default=settings.live_model)
    analyze.add_argument("--no-check", action="store_true", help="skip the 10-K check")
    for command in (listen, analyze):
        command.add_argument(
            "--no-keyterms", action="store_true", help="don't send the company's 10-K terms"
        )
    terms = commands.add_parser("keyterms", help="pick each company's terms from its 10-K")
    terms.add_argument("tickers", nargs="+", type=str.upper, choices=earnings21.CALLS)
    terms.add_argument(
        "--year",
        type=int,
        default=earnings21.FISCAL_YEAR - 1,
        help="the 10-K's fiscal year (default: the one filed before the calls)",
    )
    terms.add_argument("--write", action="store_true", help=f"store in {keyterms.STORE}")
    args = parser.parse_args()
    if args.command == "keyterms":
        _keyterms(args)
    else:
        asyncio.run(_listen(args) if args.command == "listen" else _analyze(args))


if __name__ == "__main__":
    main()
