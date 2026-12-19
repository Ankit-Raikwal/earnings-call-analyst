import pytest

from app.calls.earnings21 import RefToken
from app.live.stt import LiveWord
from evals.live_stt import diarization_accuracy, match_speakers, segments
from evals.wer import aligned_speakers


def ref(text: str, speaker: int) -> list[RefToken]:
    return [RefToken(w, speaker, "", ()) for w in text.split()]


def words(text: str, speaker: int) -> list[LiveWord]:
    return [LiveWord(w, 0.0, 0.0, speaker) for w in text.split()]


def test_segments_follow_diarization_labels() -> None:
    out = segments(words("Good afternoon.", 1) + words("Thanks.", 0) + words("Yes", 0))
    assert [(s.speaker, s.text) for s in out] == [("S1", "Good afternoon."), ("S0", "Thanks. Yes")]


def test_labels_match_the_speaker_they_share_most_words_with_one_to_one() -> None:
    # S0 carries the operator and the CEO (merged); S1 is the CEO's second half (split).
    pairs = [("Operator", "S0")] * 3 + [("CEO", "S0")] * 2 + [("CEO", "S1")] * 4
    assert match_speakers(pairs) == {"S1": "CEO", "S0": "Operator"}
    # The CEO's words under S0 are wrong: 7 of 9 right.
    assert diarization_accuracy(pairs) == pytest.approx(7 / 9)


def test_labels_are_scored_on_correctly_transcribed_words() -> None:
    tokens = ref("welcome to the call", 0) + ref("thank you", 1)
    names = {0: "Operator", 1: "CEO"}
    hyp = words("Welcome to the call.", 3) + words("Thank you.", 7)
    pairs = aligned_speakers(tokens, names, segments(hyp))
    assert diarization_accuracy(pairs) == 1.0
    assert diarization_accuracy([]) == 0.0


def test_term_words_are_scored_said_right_and_not_said() -> None:
    from evals.live_stt import term_score

    # The reference writes "SiTime's" as "SiTimes"; "quartz" is heard as "course" once and
    # inserted once where nobody said it.
    tokens = ref("SiTimes model beats quartz and quartz parts", 0)
    out = term_score(
        tokens, "SiTime's model beats course and quartz quartz parts", ("SiTime", "quartz")
    )
    assert out["by_word"] == {"sitime": [1, 1, 0], "quartz": [2, 1, 1]}
    assert (out["term_words_said"], out["term_words_right"], out["term_words_not_said"]) == (
        3,
        2,
        1,
    )


def test_term_scoring_keeps_its_place_past_short_words() -> None:
    from evals.live_stt import term_score

    # "s" and "is" must not vanish or shift the alignment of the words after them.
    tokens = ref("it is Michele s and Michele again", 0)
    out = term_score(tokens, "it is Michelle s and Michele again", ("Michele Buck",))
    assert out["by_word"]["michele"] == [2, 1, 0]


def test_the_reference_is_cut_where_it_lines_up_with_the_transcript() -> None:
    from evals.live_stt import reference_until

    tokens = ref("good afternoon and welcome to the call", 0)
    heard = [
        LiveWord(w, start, start + 0.4, 0)
        for w, start in [("good", 0.0), ("afternoon", 0.5), ("and", 1.0), ("welcome", 1.5)]
    ] + [LiveWord("to", 2.5, 2.9, 0), LiveWord("the", 3.0, 3.4, 0)]
    # Words ending by 2.0 s: "good afternoon and welcome".
    assert [t.text for t in reference_until(tokens, heard, 2.0)] == [
        "good", "afternoon", "and", "welcome",
    ]  # fmt: skip
