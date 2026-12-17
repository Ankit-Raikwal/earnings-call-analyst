"""Cut a live transcript into windows for the live model.

Final words are grouped into turns: a new turn wherever the diarization label changes.
Labels can't be trusted to mean one person (see the live transcription eval), so a turn
is only "someone talking without a label change"; who it is gets worked out from the
words (app.live.analyst).

A window is due when a speaker seems to have finished (a pause, or the label changing)
once enough new words have come in since the last window and enough time has passed.
A long stretch without a pause cuts a window anyway. Each window holds the new words
plus a couple of minutes before them as context.

Cuts depend only on the recording's clock, never on how long the model takes, so a
replay of the same stream cuts the same windows (and hits the response cache). When the
model falls behind, `take` covers every cut made in the meantime in one window instead
of queueing them.
"""

from dataclasses import dataclass, field
from typing import Literal

from app.live.stt import LiveWord

Role = Literal["company", "analyst", "operator", "unknown"]


@dataclass(frozen=True)
class Triggers:
    # New words a window needs: about half a minute of speech.
    min_new_words: int = 80
    # Seconds of the call between cuts. At 30 s a 45-minute call is about 70 windows,
    # which fits a day of Groq's free tier on the live model.
    min_gap: float = 30.0
    # Silence that counts as a speaker finishing.
    pause: float = 0.8
    # Cut anyway after this long without a pause or label change.
    max_wait: float = 90.0
    # Context before the new words.
    context_seconds: float = 120.0
    max_context_words: int = 300
    # A window that has to catch up covers at most this many new words; the rest wait for
    # the next one.
    max_new_words: int = 600


@dataclass
class Turn:
    number: int  # 1-based: T1, T2, ...
    label: int | None  # diarization label
    words: list[LiveWord] = field(default_factory=list)
    # Session time the final carrying each word arrived.
    received: list[float] = field(default_factory=list)
    # Who's speaking, once the live model has said.
    role: Role | None = None
    name: str = ""
    affiliation: str = ""

    @property
    def start(self) -> float:
        return self.words[0].start


@dataclass(frozen=True)
class Line:
    """Consecutive words of one turn in a window, all context or all new."""

    turn: int
    new: bool
    words: list[LiveWord]
    received: list[float]

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)


@dataclass(frozen=True)
class Window:
    number: int
    lines: list[Line]
    # Recording time of the first and last new word.
    start: float
    end: float
    new_words: int


class Planner:
    def __init__(self, triggers: Triggers | None = None) -> None:
        self.triggers = triggers or Triggers()
        self.turns: list[Turn] = []
        # (turn index, word index in turn) of every word, in order.
        self._index: list[tuple[int, int]] = []
        # Words before this position are in a window already.
        self._taken = 0
        # A window is due for the words before this position.
        self._due: int | None = None
        # Recording time of the last cut.
        self._last_cut: float | None = None
        self.windows = 0

    @property
    def due(self) -> bool:
        return self._due is not None

    def add(self, words: list[LiveWord], received: float) -> bool:
        """Take a final's words; True when a window is due."""
        t = self.triggers
        for w in words:
            if self._index:
                prev = self._word(len(self._index) - 1)
                if w.speaker != prev.speaker or w.start - prev.end >= t.pause:
                    self._cut(len(self._index), prev.end, t.min_gap)
            if not self.turns or self.turns[-1].label != w.speaker:
                self.turns.append(Turn(len(self.turns) + 1, w.speaker))
            turn = self.turns[-1]
            turn.words.append(w)
            turn.received.append(received)
            self._index.append((len(self.turns) - 1, len(turn.words) - 1))
            # No pause for a long while: cut after this word.
            self._cut(len(self._index), w.end, t.max_wait)
        return self.due

    def flush(self) -> bool:
        """The call is over: whatever is left is due."""
        if len(self._index) > self._taken:
            self._due = len(self._index)
        return self.due

    def take(self) -> Window | None:
        """The window that's due, covering every cut since the last one."""
        if self._due is None:
            return None
        start = self._taken
        end = min(self._due, start + self.triggers.max_new_words)
        if end >= self._due:
            self._due = None
        self._taken = end
        self.windows += 1
        return self._window(self.windows, start, end)

    def turn(self, number: int) -> Turn | None:
        return self.turns[number - 1] if 1 <= number <= len(self.turns) else None

    def _cut(self, position: int, at: float, gap: float) -> None:
        last = self._due if self._due is not None else self._taken
        if position - last < self.triggers.min_new_words:
            return
        since = self._last_cut if self._last_cut is not None else self._word(0).start
        if at - since < gap:
            return
        self._due = position
        self._last_cut = at

    def _word(self, position: int) -> LiveWord:
        t, i = self._index[position]
        return self.turns[t].words[i]

    def _window(self, number: int, start: int, end: int) -> Window:
        t = self.triggers
        first_new = self._word(start)
        context = start
        while (
            context > 0
            and start - context < t.max_context_words
            and self._word(context - 1).end >= first_new.start - t.context_seconds
        ):
            context -= 1
        lines: list[Line] = []
        for position in range(context, end):
            turn_i, word_i = self._index[position]
            turn = self.turns[turn_i]
            new = position >= start
            if lines and lines[-1].turn == turn.number and lines[-1].new == new:
                lines[-1].words.append(turn.words[word_i])
                lines[-1].received.append(turn.received[word_i])
            else:
                lines.append(Line(turn.number, new, [turn.words[word_i]], [turn.received[word_i]]))
        return Window(number, lines, first_new.start, self._word(end - 1).end, end - start)
