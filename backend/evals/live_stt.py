"""Word error rate of live (streaming) speech-to-text, next to the batch transcript.

Each call is replayed into the streaming provider from start to end, the way live mode
hears it, and the final results are joined into one transcript. That transcript is
scored exactly like the batch one (evals.wer): same references, same normalizer, same
number and name checks. The table puts it under the batch Whisper row from
results/stt.json.

Two live configurations are scored. The one live mode uses writes numbers and dates
the way a reader expects ("$32.7 million", "11/04/2020"); the other writes them as
spoken. The normalizer turns both "$32.7 million" and "thirty two point seven million
dollars" into the same digits, but not every date or code, so the gap between the two
rows shows how much of the live WER is formatting.

A third configuration sends each company's terms from its last 10-K (app.live.keyterms)
as keyterms. Two numbers say whether they help: how many of the times a term's words were
said came out right ("company terms right"), and how many times a term's words appear in
the transcript where the speaker said something else ("terms not said", the known risk
of biasing a recognizer). Both are counted on every configuration, with the same list.
The dataset's own name tags (people, companies, products) give a check that doesn't
depend on the list.

The provider can change its model between runs, and Deepgram did: a run from October and
one from December without keyterms differ by 3-7% of their words. So configurations are
only compared on streams from the same day. Every row says when its streams were
recorded, and a second table compares the first 15 minutes of each call streamed on the
same day with and without keyterms (the keyterm run cut at 15 minutes; the reference,
which has no word times, cut where it lines up with that run).

Live mode labels speakers with the provider's diarization (speaker 0, 1, ...) instead
of the dataset's reference turns. Each provider speaker is matched to the one reference
speaker it shares the most correctly transcribed words with, no two to the same person,
and the score is the share of correctly transcribed words whose matched speaker is
right. Splitting one person into two labels or merging two people costs words.

Calls stream at 1x, as live mode hears them, all at once: a full run takes as long as
the longest call (63 minutes). Faster replay doesn't help: Deepgram works through a
stream at about 1.25x real time, so audio sent faster only queues up. Streams are
recorded (.cache/live_stt), so a re-run costs no STT credit.

    uv run python -m evals.live_stt
    uv run python -m evals.live_stt --readme
"""

import argparse
import asyncio
import json
import logging
import sys
from collections import Counter
from contextlib import aclosing
from dataclasses import replace
from pathlib import Path
from typing import Any

import jiwer

from app.calls import earnings21
from app.calls.earnings21 import RefToken
from app.calls.transcript import LabeledSegment
from app.config import settings
from app.live import keyterms
from app.live.replay import Replay
from app.live.stt import LiveTranscriber, LiveWord, StreamRequest, get_live_transcriber
from evals.readme import replace_block
from evals.wer import RESULTS as BATCH_RESULTS
from evals.wer import Score, aligned_speakers, normalize, reference_words, score

RESULTS = Path(__file__).resolve().parent / "results" / "live_stt.json"
SAME_DAY_RESULTS = RESULTS.with_name("live_stt_same_day.json")
# The stretch at the start of each call that the same-day comparison covers.
SAME_DAY_SECONDS = 900.0


def variants(model: str, tickers: list[str]) -> dict[str, dict[str, StreamRequest]]:
    """Each configuration's request for each call."""
    request = StreamRequest(model=model)
    return {
        model: {t: request for t in tickers},
        f"{model}, numbers as spoken": {t: replace(request, smart_format=False) for t in tickers},
        f"{model}, company keyterms": {
            t: replace(request, keyterms=keyterms.load(t)) for t in tickers
        },
    }


def _bare(word: str) -> str:
    """A word without "'s" or a final "s", so "SiTimes" (as the reference writes
    "SiTime's") and "oscillators" count as the term. Applied to both sides alike; short
    words ("is", "us") keep theirs."""
    word = word.removesuffix("'s")
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def term_score(tokens: list[RefToken], hypothesis: str, terms: tuple[str, ...]) -> dict[str, Any]:
    """How the words of a call's keyterms fared: per word, how often it was said, how
    often that came out right, and how often it was transcribed where it wasn't said."""
    # Each term word, keyed by its bare form, as the list writes it.
    vocab: dict[str, str] = {}
    for term in terms:
        for w in normalize(term):
            if len(w) > 1:
                vocab.setdefault(_bare(w), w)
    # Aligned on bare forms, so "SiTime's" (normalized to "sitime is") lines up with the
    # reference's "SiTimes" rather than with the "is".
    ref = [_bare(w) for w in reference_words(tokens)[0]]
    hyp = [_bare(w) for w in normalize(hypothesis)]
    out = jiwer.process_words(" ".join(ref), " ".join(hyp))
    # Index into the words jiwer aligned, so the positions can't drift from ours.
    ref, hyp = out.references[0], out.hypotheses[0]
    ref_ok = [False] * len(ref)
    hyp_ok = [False] * len(hyp)
    for chunk in out.alignments[0]:
        if chunk.type == "equal":
            for i, j in zip(
                range(chunk.ref_start_idx, chunk.ref_end_idx),
                range(chunk.hyp_start_idx, chunk.hyp_end_idx),
                strict=True,
            ):
                ref_ok[i] = hyp_ok[j] = True
    per_word: dict[str, list[int]] = {}
    for word, ok in zip(ref, ref_ok, strict=True):
        if (w := vocab.get(word)) is not None:
            counts = per_word.setdefault(w, [0, 0, 0])
            counts[0] += 1
            counts[1] += ok
    for word, ok in zip(hyp, hyp_ok, strict=True):
        if (w := vocab.get(word)) is not None and not ok:
            per_word.setdefault(w, [0, 0, 0])[2] += 1
    said = sum(c[0] for c in per_word.values())
    right = sum(c[1] for c in per_word.values())
    return {
        "term_words_said": said,
        "term_words_right": right,
        "term_words_not_said": sum(c[2] for c in per_word.values()),
        "term_accuracy": round(right / said, 4) if said else None,
        "by_word": dict(sorted(per_word.items())),
    }


def segments(words: list[LiveWord]) -> list[LabeledSegment]:
    """Runs of one diarization label, as transcript segments."""
    out: list[LabeledSegment] = []
    run: list[LiveWord] = []
    for i, w in enumerate(words):
        run.append(w)
        if i + 1 == len(words) or words[i + 1].speaker != w.speaker:
            label = "" if w.speaker is None else f"S{w.speaker}"
            n = len(out) + 1
            out.append(
                LabeledSegment(n, n, label, run[0].start, w.end, " ".join(x.text for x in run))
            )
            run = []
    return out


def match_speakers(pairs: list[tuple[str | None, str]]) -> dict[str, str]:
    """Each diarization label to the reference speaker it shares the most words with,
    taking the biggest overlaps first, no reference speaker twice."""
    mapping: dict[str, str] = {}
    taken: set[str] = set()
    for (ref, hyp), _ in Counter(pairs).most_common():
        if ref is not None and hyp not in mapping and ref not in taken:
            mapping[hyp] = ref
            taken.add(ref)
    return mapping


def diarization_accuracy(pairs: list[tuple[str | None, str]]) -> float:
    mapping = match_speakers(pairs)
    return sum(mapping.get(hyp) == ref for ref, hyp in pairs) / len(pairs) if pairs else 0.0


async def _final_words(
    transcriber: LiveTranscriber, replay: Replay, request: StreamRequest
) -> list[LiveWord]:
    words: list[LiveWord] = []
    async with aclosing(transcriber.stream(replay, request)) as updates:
        async for update in updates:
            if update.kind == "final":
                words.extend(update.words)
    return words


async def stream_calls(
    transcriber: LiveTranscriber,
    runs: list[tuple[StreamRequest, str]],
    speed: float,
    duration: float | None = None,
) -> list[list[LiveWord]]:
    """Final words of each (request, Earnings-21 file) run, all streamed at once: whole
    calls, or their first `duration` seconds."""
    audio = {f: earnings21.audio_path(f).read_bytes() for _, f in runs}
    # Cut every file into chunks before the first stream starts, so none waits on it.
    replays = [(r, Replay(audio[f], speed=speed, duration=duration)) for r, f in runs]
    # A stream that fails doesn't stop the others, so the ones that finish are recorded.
    words = await asyncio.gather(
        *(_final_words(transcriber, replay, r) for r, replay in replays), return_exceptions=True
    )
    if errors := [w for w in words if isinstance(w, BaseException)]:
        raise errors[0]
    return words  # type: ignore[return-value]


def evaluate(
    name: str,
    requests: dict[str, StreamRequest],
    provider: str,
    transcripts: list[list[LiveWord]],
    speed: float,
    recorded_on: list[str | None] | None = None,
) -> dict[str, Any]:
    overall, calls, audio_seconds = Score(), {}, 0.0
    speaker_right = speaker_total = 0.0
    terms_said = terms_right = terms_not_said = 0
    for (ticker, request), words in zip(requests.items(), transcripts, strict=True):
        file_id = earnings21.CALLS[ticker]
        tokens = earnings21.reference(file_id)
        text = " ".join(w.text for w in words)
        call_score = score(tokens, text)
        overall.add(call_score)
        # The same list on every configuration, whether or not it was sent.
        terms = term_score(tokens, text, keyterms.load(ticker))
        terms_said += terms["term_words_said"]
        terms_right += terms["term_words_right"]
        terms_not_said += terms["term_words_not_said"]
        pairs = aligned_speakers(tokens, earnings21.speaker_names(file_id), segments(words))
        accuracy = diarization_accuracy(pairs)
        speaker_right += accuracy * len(pairs)
        speaker_total += len(pairs)
        calls[ticker] = {
            "earnings21_id": file_id,
            **call_score.summary(),
            "speaker_accuracy": round(accuracy, 4),
            "speakers_found": len({w.speaker for w in words}),
            "speakers_in_reference": len({t.speaker for t in tokens}),
            "keyterms_sent": len(request.keyterms),
            **terms,
        }
        audio_seconds += earnings21.call_info(file_id).duration
    request = next(iter(requests.values()))
    return {
        "name": name,
        "provider": provider,
        "request": {
            "model": request.model,
            "smart_format": request.smart_format,
            "diarize": request.diarize,
            "endpointing_ms": request.endpointing_ms,
            "keyterms": any(r.keyterms for r in requests.values()),
        },
        "replay_speed": speed,
        "recorded_on": sorted({d for d in recorded_on or [] if d}),
        "calls": len(calls),
        "audio_minutes": round(audio_seconds / 60, 1),
        **overall.summary(),
        # Pooled over the calls' correctly transcribed words; each call is matched alone.
        "speaker_accuracy": round(speaker_right / speaker_total, 4) if speaker_total else 0.0,
        "term_words_said": terms_said,
        "term_words_right": terms_right,
        "term_words_not_said": terms_not_said,
        "term_accuracy": round(terms_right / terms_said, 4) if terms_said else None,
        "by_call": calls,
    }


def _pct(v: float | None) -> str:
    return "–" if v is None else f"{100 * v:.1f}%"


def table(batch: dict[str, Any] | None, live: list[dict[str, Any]]) -> str:
    tickers = list(live[0]["by_call"])
    rows = [
        "| Transcript | WER | "
        + " | ".join(f"{t} WER" for t in tickers)
        + " | Number words wrong | Name words wrong | Speakers right "
        + "| Company terms right | Terms not said |",
        "|---|---|" + "---|" * len(tickers) + "---|---|---|---|---|",
    ]

    def row(label: str, r: dict[str, Any], speakers: str, terms: str, not_said: str) -> str:
        per_call = " | ".join(_pct(r["by_call"][t]["wer"]) for t in tickers)
        return (
            f"| {label} | {_pct(r['wer'])} | {per_call} | {_pct(r['numbers_error'])} "
            f"| {_pct(r['names_error'])} | {speakers} | {terms} | {not_said} |"
        )

    if batch is not None:
        rows.append(row(f"Batch: {batch['model']}", batch, "reference turns", "–", "–"))
    for r in live:
        terms = (
            f"{_pct(r['term_accuracy'])} ({r['term_words_right']}/{r['term_words_said']})"
            if r.get("term_words_said")
            else "–"
        )
        not_said = str(r["term_words_not_said"]) if "term_words_not_said" in r else "–"
        label = f"Live: {r['name']}{_when(r)}"
        rows.append(row(label, r, _pct(r["speaker_accuracy"]), terms, not_said))
    return "\n".join(rows)


def _when(r: dict[str, Any]) -> str:
    days = r.get("recorded_on") or []
    return f" ({', '.join(days)})" if days else ""


def reference_until(
    tokens: list[RefToken], words: list[LiveWord], seconds: float
) -> list[RefToken]:
    """The reference tokens spoken in the first `seconds`. The reference has no word
    times, so it ends at the last token that lines up with a transcript word ending by
    then."""
    ref: list[str] = []
    owner: list[int] = []
    for k, token in enumerate(tokens):
        for w in normalize(token.text + token.punctuation):
            ref.append(w)
            owner.append(k)
    hyp: list[str] = []
    ends: list[float] = []
    for word in words:
        for w in normalize(word.text):
            hyp.append(w)
            ends.append(word.end)
    out = jiwer.process_words(" ".join(ref), " ".join(hyp))
    last = -1
    for chunk in out.alignments[0]:
        if chunk.type == "equal":
            for i, j in zip(
                range(chunk.ref_start_idx, chunk.ref_end_idx),
                range(chunk.hyp_start_idx, chunk.hyp_end_idx),
                strict=True,
            ):
                if ends[j] <= seconds:
                    last = max(last, owner[i])
    return tokens[: last + 1]


def same_day(
    tickers: list[str],
    runs: list[tuple[str, list[list[LiveWord]], list[str | None]]],
    cut_by: list[list[LiveWord]],
    seconds: float,
) -> dict[str, Any]:
    """Scores of each run's first `seconds` of every call against the same stretch of the
    reference. `runs` gives a name, each call's words and their recording days; `cut_by`
    is the transcript the reference is cut against."""
    stretches = {
        t: reference_until(earnings21.reference(earnings21.CALLS[t]), words, seconds)
        for t, words in zip(tickers, cut_by, strict=True)
    }
    rows = []
    for name, transcripts, days in runs:
        overall = Score()
        said = right = not_said = 0
        for ticker, words in zip(tickers, transcripts, strict=True):
            text = " ".join(w.text for w in words if w.end <= seconds)
            overall.add(score(stretches[ticker], text))
            terms = term_score(stretches[ticker], text, keyterms.load(ticker))
            said += terms["term_words_said"]
            right += terms["term_words_right"]
            not_said += terms["term_words_not_said"]
        rows.append(
            {
                "name": name,
                "recorded_on": sorted({d for d in days if d}),
                **overall.summary(),
                "term_words_said": said,
                "term_words_right": right,
                "term_words_not_said": not_said,
                "term_accuracy": round(right / said, 4) if said else None,
            }
        )
    return {
        "seconds": seconds,
        "ref_words": rows[0]["ref_words"] if rows else 0,
        "rows": rows,
    }


def same_day_table(result: dict[str, Any]) -> str:
    rows = [
        f"| First {result['seconds'] / 60:g} minutes of each call | WER | Number words wrong "
        "| Name words wrong | Company terms right | Terms not said |",
        "|---|---|---|---|---|---|",
    ]
    for r in result["rows"]:
        terms = f"{_pct(r['term_accuracy'])} ({r['term_words_right']}/{r['term_words_said']})"
        rows.append(
            f"| Live: {r['name']}{_when(r)} | {_pct(r['wer'])} | {_pct(r['numbers_error'])} "
            f"| {_pct(r['names_error'])} | {terms} | {r['term_words_not_said']} |"
        )
    return "\n".join(rows)


def term_changes(before: dict[str, Any], after: dict[str, Any], limit: int = 12) -> list[str]:
    """The term words whose transcription changed most between two configurations."""
    lines = []
    for ticker, call in after["by_call"].items():
        was = before["by_call"][ticker]["by_word"]
        moves = []
        for word, (said, right, not_said) in call["by_word"].items():
            _, b_right, b_not_said = was.get(word, [said, 0, 0])
            change = (right - b_right) - (not_said - b_not_said)
            if change:
                extra = f" (not said {b_not_said}->{not_said})" if not_said or b_not_said else ""
                moves.append((abs(change), f"{word} {b_right}/{said}->{right}/{said}{extra}"))
        moves.sort(reverse=True)
        lines.append(f"{ticker}: " + ", ".join(m for _, m in moves[:limit]))
    return lines


def _batch_row() -> dict[str, Any] | None:
    try:
        rows = json.loads(BATCH_RESULTS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return next((r for r in rows if r["model"] == settings.stt_model), None)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(prog="python -m evals.live_stt")
    parser.add_argument("--model", default=settings.live_stt_model)
    parser.add_argument("--speed", type=float, default=1.0, help="replay speed (default 1x)")
    parser.add_argument("--readme", action="store_true", help="update the README table")
    args = parser.parse_args()
    tickers = list(earnings21.CALLS)

    named = variants(args.model, tickers)
    transcriber = get_live_transcriber()
    runs = [(r, earnings21.CALLS[t]) for requests in named.values() for t, r in requests.items()]
    words = asyncio.run(stream_calls(transcriber, runs, args.speed))
    audio = {f: earnings21.audio_path(f).read_bytes() for f in earnings21.CALLS.values()}
    days = [transcriber.recorded_on(Replay(audio[f], speed=args.speed), r) for r, f in runs]
    # The same-day comparison: the first minutes streamed without keyterms on the day the
    # keyterm run was, next to that run and the full run without keyterms, cut alike.
    plain = named[args.model]
    short = [(plain[t], earnings21.CALLS[t]) for t in tickers]
    short_words = asyncio.run(stream_calls(transcriber, short, args.speed, SAME_DAY_SECONDS))
    short_days = [
        transcriber.recorded_on(Replay(audio[f], speed=args.speed, duration=SAME_DAY_SECONDS), r)
        for r, f in short
    ]
    # Scored only once every stream is done: scoring is CPU work that would stall them.
    n = len(tickers)
    live = [
        evaluate(
            name,
            requests,
            transcriber.provider.name,
            words[i * n : (i + 1) * n],
            args.speed,
            days[i * n : (i + 1) * n],
        )
        for i, (name, requests) in enumerate(named.items())
    ]
    keyed_at = list(named).index(f"{args.model}, company keyterms")
    keyed_words = words[keyed_at * n : (keyed_at + 1) * n]
    compared = same_day(
        tickers,
        [
            (args.model, words[:n], days[:n]),
            (args.model, short_words, short_days),
            (
                f"{args.model}, company keyterms",
                keyed_words,
                days[keyed_at * n : (keyed_at + 1) * n],
            ),
        ],
        keyed_words,
        SAME_DAY_SECONDS,
    )
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(live, indent=2) + "\n", encoding="utf-8")
    SAME_DAY_RESULTS.write_text(json.dumps(compared, indent=2) + "\n", encoding="utf-8")
    batch = _batch_row()
    print(table(batch, live))
    print()
    print(same_day_table(compared))
    for r in live:
        found = ", ".join(
            f"{t} {c['speakers_found']} of {c['speakers_in_reference']}"
            for t, c in r["by_call"].items()
        )
        print(f"{r['name']}: speakers found {found}")
    print("\nTerm words that changed most, without -> with keyterms (right/said):")
    for line in term_changes(live[0], live[-1]):
        print("  " + line)
    if args.readme:
        r = live[0]
        note = (
            f"{r['calls']} calls, {r['audio_minutes']:.0f} minutes of audio, each streamed "
            f"start to end at {r['replay_speed']:g}x. Same references and normalizer as above."
        )
        same = (
            f"{len(tickers)} calls, {compared['ref_words']:,} reference words. The keyterm row is "
            f"the full-call run cut at {SAME_DAY_SECONDS / 60:g} minutes; the reference is cut "
            "where it lines up with that run."
        )
        replace_block(
            "live-stt",
            f"{table(batch, live)}\n\n{note}\n\n{same_day_table(compared)}\n\n{same}",
        )


if __name__ == "__main__":
    main()
