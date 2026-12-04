"""Transcript display boundaries; never modify recognized content."""

from dataclasses import dataclass
from functools import lru_cache
import re

from bunkai import Bunkai


@dataclass(frozen=True)
class Fragment:
    speaker: str
    start_ns: int
    end_ns: int
    text: str
    final: bool = True
    # Bubble lifecycle visual stage: 'stt_interim' | 'stt_final' | 'refining' | 'refined'
    stage: str = 'refined'


_ACK = re.compile(r"(?:うん+|うーん+|はい+|ああー*|あー+|ええー*|えー+|そう(?:だ|です)?(?:ね|よね)?|確かに(?:ね)?|なるほど|わかる)+")
_EN_ACK = re.compile(
    r"^(?:(?:oh|ah|uh|mm|well)[,.\s]+)?(?:uh[\-\s]?huh|mm[\-\s]?hmm|mhm|yeah|yep|yes|right|sure|okay|ok|got it|i see|makes sense|great|nice)(?:[,.\s]+(?:right|sure|okay|ok|got it|i see|makes sense|great|nice))*[.,!?\s]*$",
    re.IGNORECASE,
)
_TAG = re.compile(r"<[^<>]*>")
_END = re.compile(r"(?:[。！？!?]|(?<!\d)\.(?!\d))[」』）”\"\s]*$")


def backchannel(text: str) -> bool:
    stripped = _TAG.sub("", text).strip()
    if not stripped:
        return True
    if len(stripped) <= 28 and _EN_ACK.fullmatch(stripped):
        return True
    normalized = re.sub(r"[\s、。！？!?，,.ー]+", "", stripped)
    return not normalized or bool(_ACK.fullmatch(normalized))


def joined(previous: Fragment, current: Fragment, between: list[Fragment]) -> bool:
    if previous.speaker != current.speaker:
        return False
    gap = current.start_ns - previous.end_ns
    if between:
        return (gap <= 1_800_000_000 and all(backchannel(turn.text) for turn in between)
                and not _END.search(_TAG.sub("", previous.text).strip()) and not backchannel(previous.text))
    return gap <= 1_200_000_000


def layout(fragments: list[Fragment]):
    """Return each fragment and its continuation flag, still in playback order."""
    previous = {}
    for i, turn in enumerate(fragments):
        index = previous.get(turn.speaker)
        yield turn, index is not None and joined(fragments[index], turn, fragments[index + 1:i])
        previous[turn.speaker] = i


@lru_cache(maxsize=2048)
def _sentence_offsets_cached(text: str, splitter: Bunkai) -> tuple[int, ...]:
    parts = list(splitter(text))
    # Some splitter inputs can normalize whitespace. Never lose or change text.
    if ''.join(parts) != text:
        return ()
    offsets = []
    position = 0
    for part in parts[:-1]:
        position += len(part)
        if 0 < position < len(text) and (not offsets or offsets[-1] != position):
            offsets.append(position)
    return tuple(offsets)


def sentence_offsets(text: str, splitter: Bunkai) -> tuple[int, ...]:
    if len(text) < 2:
        return ()
    try:
        return _sentence_offsets_cached(text, splitter)
    except TypeError:
        parts = list(splitter(text))
        if ''.join(parts) != text:
            return ()
        offsets = []
        position = 0
        for part in parts[:-1]:
            position += len(part)
            if 0 < position < len(text) and (not offsets or offsets[-1] != position):
                offsets.append(position)
        return tuple(offsets)


def display_runs(fragments: list[Fragment]):
    """Combine contiguous continuations without moving an intervening speaker."""
    runs = []
    for turn, continuation in layout(fragments):
        if continuation and runs and runs[-1][1][-1].speaker == turn.speaker:
            runs[-1][1].append(turn)
        else:
            runs.append((continuation, [turn]))
    return runs