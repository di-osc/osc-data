import asyncio
from pathlib import Path
from typing import Union
from weakref import ref

import av
import numpy as np
from docarray import BaseDoc
from docarray.typing import NdArray
from pydantic import ConfigDict, Field, PrivateAttr

from ._core import (
    AsrDataError,
    AudioChunk,
    AudioFormat,
    AudioInfo,
    AudioSource,
    AudioStream,
    StreamingResampler,
    Waveform,
    _AudioDocument,
)
from .annotation import Timeline

__all__ = [
    "AsrDataError", "Audio", "AudioChunk", "AudioFormat", "AudioInfo",
    "AudioSource", "AudioStream", "StreamingResampler", "Waveform",
]


class Audio(BaseDoc):
    """Audio object that represents an audio file.

    Args:
        uri (Union[str, Path]): URL of the audio file or local path.
        sample_rate (Optional[int], optional): Sample rate of the audio file. Defaults to None.
        data (Optional[NdArray], optional): Data of the audio file. Defaults to None.
    """

    model_config = ConfigDict(
        arbitrary_types_allowed=True, validate_assignment=True, extra="ignore"
    )
    uri: Union[str, Path] | None = Field(
        None, description="URL of the audio file or local path."
    )
    sample_rate: int | None = Field(None, description="Sample rate of the audio file.")
    data: NdArray = Field(None, description="Data of the audio file.")
    _document: _AudioDocument | None = PrivateAttr(default=None)
    _loaded_uri: str | None = PrivateAttr(default=None)

    def __getattr__(self, name):
        # DocArray overrides Pydantic's private attribute lookup for column views.
        if name in ("_document", "_loaded_uri"):
            private = object.__getattribute__(self, "__pydantic_private__")
            return private.get(name) if private is not None else None
        return super().__getattr__(name)

    @classmethod
    def _from_document(cls, document: _AudioDocument) -> "Audio":
        """Wrap a native document without decoding a lazy database record."""
        source = document.source
        uri = source.path or source.url
        audio = cls(id=document.id, uri=uri, sample_rate=document.info.sample_rate)
        data = document._loaded_array()
        if data is not None:
            audio.data = data
        audio._document = document
        audio._loaded_uri = uri
        return audio

    def _document_for_native(self) -> _AudioDocument:
        """Return the native document synchronized with the public NumPy data."""
        if self._document is None and self.data is None:
            self.load()
        if self.data is not None:
            if self.sample_rate is None:
                raise ValueError("Sample rate is not set")
            data = np.asarray(self.data, dtype=np.float32)
            if data.ndim not in (1, 2):
                raise ValueError("Audio data must be 1D or 2D (channels, samples)")
            data = np.atleast_2d(data)
            if self._document is None:
                self._document = _AudioDocument._from_array(str(self.id), data, self.sample_rate)
            else:
                self._document._set_array(data, self.sample_rate)
        assert self._document is not None
        if self._document.id != self.id:
            self._document._set_id(str(self.id))
        return self._document

    @classmethod
    def from_source(cls, source: AudioSource | str | Path, *, id: str | None = None) -> "Audio":
        """Decode a source into an Audio with timelines.

        Args:
            source: AudioSource, a path, or a URL.
            id: Optional document ID.
        Returns:
            Audio: The decoded document.
        Examples:
            >>> Audio.from_source(AudioSource.from_pcm(b"\\0\\0", 8000)).sample_rate
            8000
        """
        return cls._from_document(_AudioDocument(source, id))

    @classmethod
    async def afrom_source(cls, source: AudioSource | str | Path, *, id: str | None = None) -> "Audio":
        """Decode a source without blocking the asyncio loop.

        Args:
            source: AudioSource, a path, or a URL.
            id: Optional document ID.
        Returns:
            Audio: The decoded document.
        Examples:
            >>> audio = asyncio.run(Audio.afrom_source(AudioSource.from_pcm(b"\\0\\0", 8000)))
            >>> audio.sample_rate
            8000
        """
        return await asyncio.to_thread(cls.from_source, source, id=id)

    @classmethod
    def from_path(cls, path: str | Path, *, id: str | None = None) -> "Audio":
        """Decode a local file and initialize its timelines.

        Args:
            path: Local audio file.
            id: Optional document ID.
        Returns:
            The decoded Audio.
        Example: ``Audio.from_path("speech.wav", id="example")``.
        """
        return cls.from_source(AudioSource.from_path(path), id=id)

    @classmethod
    def from_url(cls, url: str, *, id: str | None = None) -> "Audio":
        """Decode audio from a URL and initialize its timelines.

        Args:
            url: HTTP, HTTPS, or file URL.
            id: Optional document ID.
        Returns:
            The decoded Audio.
        Example: ``Audio.from_url("https://example.com/speech.wav")``.
        """
        return cls.from_source(AudioSource.from_url(url), id=id)

    @classmethod
    def from_bytes(cls, data: bytes, *, id: str | None = None) -> "Audio":
        """Decode encoded audio bytes and initialize their timelines.

        Args:
            data: Encoded audio including its container header.
            id: Optional document ID.
        Returns:
            The decoded Audio.
        Example: ``Audio.from_bytes(Path("speech.wav").read_bytes())``.
        """
        return cls.from_source(AudioSource.from_bytes(data), id=id)

    @classmethod
    def from_base64(cls, data: str, *, id: str | None = None) -> "Audio":
        """Decode base64 audio and initialize its timelines.

        Args:
            data: Base64-encoded audio container, optionally a data URL.
            id: Optional document ID.
        Returns:
            The decoded Audio.
        Example: ``Audio.from_base64(base64.b64encode(Path("speech.wav").read_bytes()).decode())``.
        """
        return cls.from_source(AudioSource.from_base64(data), id=id)

    @classmethod
    def from_pcm(
        cls, data: bytes, sample_rate: int, channels: int = 1, *, id: str | None = None
    ) -> "Audio":
        """Decode interleaved little-endian i16 samples into an Audio.

        Args:
            data: Raw PCM bytes.
            sample_rate: Sample rate in Hz.
            channels: Number of interleaved channels.
            id: Optional document ID.
        Returns:
            Audio: The decoded document.
        Examples:
            >>> Audio.from_pcm(b"\\0\\0", 8000).as_waveform().frame_count
            1
        """
        return cls.from_source(AudioSource.from_pcm(data, sample_rate, channels), id=id)

    @classmethod
    def from_modelscope(
        cls, repo_id: str, file_path: str, *, revision: str | None = None, id: str | None = None
    ) -> "Audio":
        """Download and decode a ModelScope dataset audio file into an Audio.

        Args:
            repo_id: Dataset repository ID.
            file_path: File path within the repository.
            revision: Optional repository revision.
            id: Optional document ID.
        Returns:
            Audio: The decoded document.
        Example: ``Audio.from_modelscope("org/speech", "train/sample.wav")``.
        """
        return cls.from_source(AudioSource.from_modelscope(repo_id, file_path, revision=revision), id=id)

    @property
    def source(self) -> AudioSource:
        """The document's reconstructible source."""
        return self._document_for_native().source

    @property
    def info(self) -> AudioInfo:
        """Sample rate, channel count, and frame count of the effective waveform."""
        return self._document_for_native().info

    @property
    def metadata(self) -> dict:
        """Mutable JSON-compatible document metadata."""
        return self._document_for_native().metadata

    @property
    def timelines(self) -> dict[str, Timeline]:
        """Live timeline handles keyed by channel name."""
        timelines = self._document_for_native().timelines
        owner = ref(self)
        for timeline in timelines.values():
            timeline._bind_owner(owner)
        return timelines

    def timeline(self, channel: str | int | None = None) -> Timeline | None:
        """Look up a channel's current timeline.

        Args:
            channel: Channel name or zero-based index; None selects mono.
        Returns:
            A live Timeline, or None if it is absent.
        Example: ``Audio.from_pcm(b"\\0\\0", 8000).timeline("mono")``.
        """
        timeline = self._document_for_native().timeline(channel)
        if timeline is not None:
            timeline._bind_owner(ref(self))
        return timeline

    def ensure_timeline(self, channel: str | int, duration_ms: float | None = None) -> Timeline:
        """Look up a channel's timeline, creating it when absent.

        Args:
            channel: Channel name or zero-based index.
            duration_ms: Optional duration; must match the current audio duration.
        Returns:
            The live Timeline.
        Example: ``Audio.from_pcm(b"\\0\\0", 8000).ensure_timeline("mono")``.
        """
        timeline = self._document_for_native().ensure_timeline(channel, duration_ms)
        timeline._bind_owner(ref(self))
        return timeline

    def remove_timeline(self, channel: str | int) -> bool:
        """Remove a channel's timeline and its events.

        Args:
            channel: Channel name or zero-based index.
        Returns:
            True when a timeline existed.
        Example: ``Audio.from_pcm(b"\\0\\0", 8000).remove_timeline("mono")``.
        """
        return self._document_for_native().remove_timeline(channel)

    def as_waveform(self) -> Waveform:
        """Return the effective waveform, decoding any lazy source.

        Example: ``Audio.from_pcm(b"\\0\\0", 8000).as_waveform()``.
        """
        return self._document_for_native().as_waveform()

    def validate(self) -> None:
        """Raise AsrDataError if the document has invalid annotation or channel data.

        Example: ``Audio.from_pcm(b"\\0\\0", 8000).validate()``.
        """
        self._document_for_native().validate()

    def load(self, sample_rate: int | None = None, mono: bool | None = None) -> "Audio":
        """Load audio and optionally transform the current waveform.

        Once loaded, the same URI continues to use the current samples,
        including edits to ``data``. A different URI loads a new source.

        Args:
            sample_rate (int | None, optional): Target sample rate for resampling.
                If None, uses the native sample rate. Defaults to None.
            mono (bool | None, optional): If True, convert to mono channel.
                If None, keep original channels. Defaults to None.

        Returns:
            Audio: The loaded audio object with data populated.

        Raises:
            ValueError: If loading fails.

        Examples:
            >>> audio = Audio(uri="input.wav").load(sample_rate=16000, mono=True)
            >>> audio.sample_rate
            16000
        """
        try:
            uri = None if self.uri is None else str(self.uri)
            if (
                self._document is not None and uri == self._loaded_uri
            ) or (uri is None and self.data is not None):
                self._document_for_native()
                if sample_rate is not None or mono:
                    replacement = self._document._load_transformed(sample_rate, mono)
                    self._document._replace(replacement, True)
                self.data = self._document._load_array()
            elif uri is not None:
                replacement = _AudioDocument._load_uri(str(self.id), uri, sample_rate, mono)
                if self._document is None:
                    self._document = replacement
                else:
                    self._document._replace(replacement, False)
                self.data = self._document._loaded_array()
            else:
                raise ValueError("Audio URI is not set")
            self.sample_rate = self._document.info.sample_rate
            self._loaded_uri = uri
        except Exception as e:
            raise ValueError(f"Failed to load audio from {self.uri}. {e}")
        return self

    def load_example(self) -> "Audio":
        """Load the built-in example audio file.

        Returns:
            Audio: The loaded example audio.
        """
        example_path = Path(__file__).parent / "assets" / "audio" / "example.wav"
        self.uri = str(example_path)
        return self.load()

    @staticmethod
    def _float_audio_to_planar(raw: np.ndarray) -> tuple[np.ndarray, str, str]:
        """将 float 音频转为 PyAV 所需的平面 int16 与 frame 格式。

        Returns:
            tuple: (planar_int16, av_sample_format, layout)
        """
        data = np.asarray(raw, dtype=np.float32)
        if data.ndim == 1:
            clipped = np.clip(data, -1.0, 1.0)
            planar = (clipped * 32767.0).astype(np.int16).reshape(1, -1)
            return planar, "s16", "mono"
        if data.ndim != 2:
            raise ValueError(
                f"Audio data must be 1D or 2D (channels, samples), got shape {data.shape}"
            )
        if data.shape[0] in (1, 2):
            ch, _n = data.shape[0], data.shape[1]
            clipped = np.clip(data, -1.0, 1.0)
            planar = (clipped * 32767.0).astype(np.int16)
            if ch == 1:
                return planar, "s16", "mono"
            return planar, "s16p", "stereo"
        _n, ch = data.shape[0], data.shape[1]
        if ch not in (1, 2):
            raise ValueError(f"Unsupported channel count: {ch}")
        clipped = np.clip(data, -1.0, 1.0)
        planar = (clipped.T * 32767.0).astype(np.int16)
        if ch == 1:
            return planar, "s16", "mono"
        return planar, "s16p", "stereo"

    def _save_av(
        self,
        path: Path,
        planar: np.ndarray,
        av_sample_format: str,
        layout: str,
        fmt_upper: str,
    ) -> None:
        """使用 PyAV（FFmpeg）写入音频文件。"""
        fmt_upper = fmt_upper.upper()
        if fmt_upper == "MP3":
            open_kw: dict = {}
            codec = "libmp3lame"
        elif fmt_upper == "WAV":
            open_kw = {"format": "wav"}
            codec = "pcm_s16le"
        elif fmt_upper == "FLAC":
            open_kw = {"format": "flac"}
            codec = "flac"
        elif fmt_upper == "OGG":
            open_kw = {"format": "ogg"}
            codec = "libvorbis"
        else:
            raise ValueError(
                f"Unsupported format: {fmt_upper}. Use MP3, WAV, FLAC, or OGG."
            )

        container = av.open(str(path), mode="w", **open_kw)
        try:
            stream = container.add_stream(codec, rate=self.sample_rate, layout=layout)
            frame = av.AudioFrame.from_ndarray(
                planar, format=av_sample_format, layout=layout
            )
            frame.sample_rate = self.sample_rate
            for packet in stream.encode(frame):
                container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        finally:
            container.close()

    def save(self, path: str | Path, format: str | None = None) -> "Audio":
        """将音频数据写入本地文件（全部经 PyAV / FFmpeg 编码）。

        默认格式为 **MP3**（``libmp3lame``）。单声道为 ``(n_samples,)``；立体声使用
        ``(2, n_samples)``。

        Args:
            path (str | Path): 保存路径；文件已存在时抛出 FileExistsError。
                无后缀时自动追加 ``.mp3``。
            format (str | None): 容器格式，如 ``"MP3"``、``"WAV"``、``"FLAC"``、``"OGG"``。
                为 None 时根据路径后缀推断；无匹配后缀时默认为 MP3。

        Returns:
            Audio: 返回自身，便于链式调用。

        Raises:
            FileExistsError: 目标路径已存在文件。
            ValueError: 未设置 data 或 sample_rate，或不支持的格式。
            RuntimeError: 写入失败。

        Examples:
            >>> from osc_data.audio import Audio
            >>> audio = Audio(uri="input.wav").load()
            >>> audio.save("output.mp3")
            >>> audio.save("out.wav", format="WAV")
        """
        if self.data is None and self._document is not None:
            self.data = self._document._load_array()
        if self.data is None:
            raise ValueError("Audio data is not set")
        if self.sample_rate is None:
            raise ValueError("Sample rate is not set")

        path_obj = Path(path)
        if path_obj.suffix == "":
            path_obj = path_obj.with_suffix(".mp3")

        if path_obj.exists():
            raise FileExistsError(f"File {path_obj} already exists")
        path_obj.parent.mkdir(parents=True, exist_ok=True)

        planar, av_sample_format, layout = self._float_audio_to_planar(self.data)

        if format is None:
            format_map = {
                ".mp3": "MP3",
                ".wav": "WAV",
                ".flac": "FLAC",
                ".ogg": "OGG",
            }
            format = format_map.get(path_obj.suffix.lower(), "MP3")

        try:
            self._save_av(path_obj, planar, av_sample_format, layout, format.upper())
        except ValueError:
            raise
        except Exception as e:
            raise RuntimeError(f"Failed to save audio: {e}") from e

        return self

    def display(self, start_ms: int | None = None, end_ms: int | None = None, autoplay: bool = False):
        """Build a Jupyter audio player, or display a selected range directly.

        Args:
            start_ms: Optional start of the playback range.
            end_ms: Optional end of the playback range.
            autoplay: Whether to play automatically.
        Returns:
            The legacy player widget with no arguments; otherwise None.
        Example:
            >>> Audio.from_pcm(b"\\0\\0" * 100, 1000).display(end_ms=50)
        """
        if start_ms is not None or end_ms is not None or autoplay:
            return self._document_for_native().display(start_ms, end_ms, autoplay)
        from IPython.display import Audio as IPAudio

        data, sample_rate = self.data, self.sample_rate
        if data is None and self._document is not None:
            data = self._document._load_array()
        return IPAudio(
            data=data,
            rate=sample_rate,
        )

    def _repr_html_(self):
        """Render the waveform and timeline in a notebook when a document is available."""
        if self._document is None and self.data is None and self.uri is None:
            return None
        return self._document_for_native()._repr_html_()

    def __repr__(self):
        if self._document is not None:
            return repr(self._document)
        return super().__repr__()

    def __str__(self):
        if self._document is not None:
            return str(self._document)
        return super().__str__()

    @property
    def duration_s(self):
        """Get the duration of the loaded audio in seconds."""
        if self.data is None and self._document is not None:
            info = self._document.info
            return info.frame_count / info.sample_rate
        if self.data is None or self.sample_rate is None:
            raise ValueError("Audio data and sample rate must be set")
        data = np.asarray(self.data)
        if data.ndim == 1:
            sample_count = data.shape[0]
        elif data.ndim == 2:
            sample_count = data.shape[1]
        else:
            raise ValueError(f"Audio data must be 1D or 2D, got {data.ndim}D")
        return sample_count / self.sample_rate

    @property
    def duration_ms(self):
        """Get the duration of the audio file in milliseconds."""
        return self.duration_s * 1000


async def _source_aload(self, *, id=None):
    """Decode this source without blocking and return the public Audio.

    Example: ``await AudioSource.from_pcm(b"\\0\\0", 8000).aload(id="sample")``.
    """
    return await asyncio.to_thread(self.load, id=id)


async def _source_aprobe(self):
    """Read AudioInfo asynchronously without decoding the samples.

    Example: ``await AudioSource.from_pcm(b"\\0\\0", 8000).aprobe()``.
    """
    return await asyncio.to_thread(self.probe)


class _AsyncStreamIterator:
    def __init__(self, stream):
        self._stream = stream

    def __aiter__(self):
        return self

    async def __anext__(self):
        item = await asyncio.to_thread(self._stream._next_async)
        if item is None:
            raise StopAsyncIteration
        return item

    async def aclose(self):
        await asyncio.to_thread(self._stream.close)


def _stream_aiter(self):
    """Return a nonblocking iterator; do not mix it with synchronous iteration."""
    return _AsyncStreamIterator(self)


AudioSource.aload = _source_aload
AudioSource.aprobe = _source_aprobe
AudioStream.__aiter__ = _stream_aiter
