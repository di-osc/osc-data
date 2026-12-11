"""Speech annotation payloads and per-channel timelines."""

from typing import TypeAlias

from ._core import AudioEvent as AudioEvent
from ._core import Sentence as Sentence
from ._core import Speaker as Speaker
from ._core import Speech as Speech
from ._core import Timeline as Timeline
from ._core import Token as Token
from ._core import Transcript as Transcript
from ._core import Transcription as Transcription

Annotation: TypeAlias = AudioEvent

__all__ = [
    "Annotation", "AudioEvent", "Sentence", "Speaker", "Speech", "Timeline",
    "Token", "Transcript", "Transcription",
]
