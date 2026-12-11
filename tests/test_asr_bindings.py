"""Integration tests for the native speech and media APIs."""

import asyncio
import base64
import io
from pathlib import Path
import struct
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from osc_data.audio import AsrDataError, Audio, AudioSource, AudioStream, StreamingResampler, Waveform
from osc_data.annotation import AudioEvent, Sentence, Speaker, Speech, Token, Transcription
from osc_data.audio_db import AudioDB, AudioDataset
from osc_data.speech_metrics import evaluate_dataset, normalize_zh

def test_normalize_zh_is_public():
    assert normalize_zh("2024年") == "二零二四年"
    assert normalize_zh("") == ""
    assert normalize_zh("花儿") == "花"
    assert normalize_zh("嗯啊呃你好") == "你好"
    assert normalize_zh("這是Ａ！") == "这是A"
    assert normalize_zh("花儿", remove_erhua=False) == "花儿"
    assert normalize_zh("嗯啊呃你好", remove_interjections=False) == "嗯啊呃你好"
    with pytest.raises(TypeError):
        normalize_zh(2024)

def test_audio_source_factories_and_variant_properties():
    source_type = AudioSource

    path = source_type.from_path("audio.wav")
    assert path.kind == "path"
    assert path.path == "audio.wav"
    assert path.url is None
    assert path.bytes is None
    assert path.base64 is None
    assert path.pcm is None
    assert path.sample_rate is None
    assert path.channels is None
    assert path.repo_id is None
    assert path.file_path is None
    assert path.revision is None

    url = source_type.from_url("https://example.com/audio.wav")
    assert url.kind == "url"
    assert url.url == "https://example.com/audio.wav"

    encoded = source_type.from_bytes(b"encoded")
    assert encoded.kind == "bytes"
    assert encoded.bytes == b"encoded"

    base64_source = source_type.from_base64("ZW5jb2RlZA==")
    assert base64_source.kind == "base64"
    assert base64_source.base64 == "ZW5jb2RlZA=="

    pcm = source_type.from_pcm(b"\0\0", sample_rate=16000)
    assert pcm.kind == "pcm"
    assert pcm.pcm == b"\0\0"
    assert pcm.sample_rate == 16000
    assert pcm.channels == 1

    with pytest.raises(TypeError):
        source_type()

    for old_name in ("AudioPath", "AudioUrl", "AudioBytes", "AudioBase64", "AudioPcm"):
        assert not hasattr(__import__("osc_data.audio", fromlist=["AudioSource"]), old_name)

def test_audio_db_create_and_open_are_explicit(tmp_path):
    path = tmp_path / "explicit.db"

    with pytest.raises(TypeError):
        AudioDB(str(path))
    with pytest.raises(FileNotFoundError):
        AudioDB.open(str(path))

    created = AudioDB.create(str(path))
    assert len(created) == 0
    with pytest.raises(FileExistsError):
        AudioDB.create(str(path))

    opened = AudioDB.open(str(path))
    readonly = AudioDB.open(str(path), read_only=True)
    assert len(opened) == len(readonly) == 0

def test_audio_dataset_wraps_optional_audio_databases(tmp_path):
    train = AudioDB.create(str(tmp_path / "train.db"))
    test = AudioDB.create(str(tmp_path / "test.db"))
    audio = Audio.from_source(
        AudioSource.from_pcm(b"\0\0" * 10, sample_rate=16000),
        id="sample-1",
    )
    train.insert(audio)

    dataset = AudioDataset(train=train, test=test)

    assert dataset.name == ""
    assert dataset.version == ""
    assert dataset.license == ""
    assert [item.id for item in dataset.train] == ["sample-1"]
    assert dataset.val is None
    assert len(dataset.test) == 0
    assert not hasattr(dataset, "split")
    assert not hasattr(dataset, "db")
    assert "AudioDataset" in repr(dataset)
    assert "val=None" in repr(dataset)
    assert str(dataset) == ""

    with pytest.raises(AttributeError):
        dataset.name = "other"

    empty = AudioDataset()
    assert empty.train is empty.val is empty.test is None

def test_audio_dataset_from_modelscope_validates_identity_before_download():
    with pytest.raises(ValueError, match="repository id"):
        AudioDataset.from_modelscope("")
    with pytest.raises(ValueError, match="revision"):
        AudioDataset.from_modelscope("di-osc/calls", revision="")

def test_audio_source_from_modelscope_keeps_identity_without_downloading():
    source = AudioSource.from_modelscope(" org/name ", " wav/a.wav ")
    assert source.kind == "modelscope"
    assert source.repo_id == "org/name"
    assert source.file_path == "wav/a.wav"
    assert source.revision == "master"
    assert source.path is None
    assert "org/name@master:wav/a.wav" in repr(source)

    with pytest.raises(ValueError, match="repository id"):
        AudioSource.from_modelscope(" ", "wav/a.wav")
    with pytest.raises(ValueError, match="file path"):
        AudioSource.from_modelscope("org/name", "")
    with pytest.raises(ValueError, match="revision"):
        AudioSource.from_modelscope("org/name", "wav/a.wav", revision=" ")

def test_audio_db_from_modelscope_validates_identity_before_download():
    with pytest.raises(ValueError, match="repository id"):
        AudioDB.from_modelscope("", "train.db")
    with pytest.raises(ValueError, match="file path"):
        AudioDB.from_modelscope("di-osc/calls", " ")
    with pytest.raises(ValueError, match="revision"):
        AudioDB.from_modelscope("di-osc/calls", "train.db", revision="")

def test_ensure_timeline_accepts_fractional_audio_duration():
    waveform = Waveform([0.0, 0.0], sample_rate=3)
    doc = Audio.from_source(AudioSource.from_pcm(b"\0\0" * 2, sample_rate=3), id="fractional")

    timeline = doc.ensure_timeline("mono", duration_ms=waveform.duration_ms)

    assert waveform.duration_ms == pytest.approx(1000 * 2 / 3)
    assert timeline.duration_ms == 667

    for invalid in (-1.0, float("nan"), float("inf")):
        invalid_doc = Audio.from_source(
            AudioSource.from_pcm(b"\0\0", sample_rate=3),
            id=f"invalid-{invalid}",
        )
        with pytest.raises(ValueError, match="finite non-negative"):
            invalid_doc.ensure_timeline("mono", duration_ms=invalid)

def test_audio_source_probe_and_audiodoc_initialize_timelines():
    source = AudioSource.from_pcm(b"\0\0" * 6, sample_rate=1000, channels=2)
    info = source.probe()
    doc = Audio.from_source(source, id="stereo")

    assert info.sample_rate == 1000
    assert info.channels == 2
    assert info.frame_count == 3
    assert info.duration_ms == pytest.approx(3)
    assert info.source_format.encoding == "pcm_s16le"
    assert doc.info.sample_rate == info.sample_rate
    assert doc.info.channels == info.channels
    assert doc.info.frame_count == info.frame_count
    assert doc.info.duration_ms == info.duration_ms
    assert list(doc.timelines) == ["left", "right"]
    assert doc.timeline("left").duration_ms == 3
    assert doc.timeline("right").duration_ms == 3
    assert doc.timeline("mono") is None

def test_audiodoc_uses_mono_and_indexed_multichannel_timelines():
    mono_doc = Audio.from_source(AudioSource.from_pcm(b"\0\0" * 2, sample_rate=3))

    assert list(mono_doc.timelines) == ["mono"]
    assert mono_doc.timeline("mono").duration_ms == 667
    assert mono_doc.timeline().id == mono_doc.timeline("mono").id

    multi_doc = Audio.from_source(AudioSource.from_pcm(b"\0\0" * 8, sample_rate=1000, channels=4))
    assert list(multi_doc.timelines) == ["left", "right", "2", "3"]

    with pytest.raises(AsrDataError, match="whole number"):
        AudioSource.from_pcm(b"\0\0\0", sample_rate=16000, channels=2).probe()

def test_audio_source_aprobe_and_aload():
    source = AudioSource.from_pcm(b"\0\0" * 4, sample_rate=1000, channels=2)

    async def run():
        return await source.aprobe(), await source.aload(id="async")

    info, doc = asyncio.run(run())
    assert (info.frame_count, info.channels) == (2, 2)
    assert doc.id == "async"
    assert list(doc.timelines) == ["left", "right"]

def test_audio_db_query_filters_cursor_and_lazy_iteration(tmp_path):
    db = AudioDB.create(str(tmp_path / "query.vasr"))
    for index in range(105):
        audio = Audio.from_source(
            AudioSource.from_pcm(b"\0\0" * (index * 10), sample_rate=1000),
            id=f"audio-{index:03}",
        )
        audio.metadata["split"] = "train" if index % 2 == 0 else "test"
        db.insert(audio)

    first = db.query(
        5,
        min_duration_ms=200,
        max_duration_ms=400,
        metadata={"split": "train"},
    )
    assert [audio.id for audio in first] == [
        "audio-020",
        "audio-022",
        "audio-024",
        "audio-026",
        "audio-028",
    ]

    second = db.query(
        limit=5,
        after=first[-1].id,
        min_duration_ms=200,
        max_duration_ms=400,
        metadata={"split": "train"},
    )
    assert [audio.id for audio in second] == [
        "audio-030",
        "audio-032",
        "audio-034",
        "audio-036",
        "audio-038",
    ]

    assert db["audio-104"].id == "audio-104"
    assert [audio.id for audio in db] == [f"audio-{index:03}" for index in range(105)]

def test_setting_timeline_audio_id_updates_the_whole_audio():
    audio = Audio.from_source(
        AudioSource.from_pcm(b"\0\0" * 200, sample_rate=1000, channels=2),
        id="old-id",
    )

    audio.timeline("left").audio_id = "new-id"

    assert audio.id == "new-id"
    assert audio.timeline("left").audio_id == "new-id"
    assert audio.timeline("right").audio_id == "new-id"

def test_timeline_duration_is_required_shared_and_read_only():
    audio = Audio.from_source(AudioSource.from_pcm(b"\0\0" * 4000, sample_rate=8000), id="duration")
    assert audio.duration_ms == 500

    mono = audio.timeline("mono")
    right = audio.ensure_timeline("right")
    assert mono.duration_ms == 500
    assert right.duration_ms == 500
    with pytest.raises(Exception, match="duration mismatch"):
        audio.ensure_timeline("left", duration_ms=600)
    with pytest.raises(AttributeError):
        mono.duration_ms = 600

    audio.validate()

def test_waveform_from_pcm_matches_source_load():
    pcm = struct.pack("<hhhh", 0, 1000, -1000, 2000)
    source = AudioSource.from_pcm(pcm, sample_rate=8000, channels=2)
    via_source = source.load().as_waveform()
    via_waveform = Waveform.from_pcm(pcm, sample_rate=8000, channels=2)
    assert via_waveform.sample_rate == via_source.sample_rate
    assert via_waveform.channels == via_source.channels
    np.testing.assert_allclose(via_waveform.samples, via_source.samples)

def test_all_audio_sources_stream_waveforms_without_padding(tmp_path):
    samples = (100, 1000, 200, 2000, 300, 3000, 400, 4000, 500, 5000)
    pcm = struct.pack("<" + "h" * len(samples), *samples)
    encoded = io.BytesIO()
    with wave.open(encoded, "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(1000)
        wav.writeframes(pcm)
    wav_bytes = encoded.getvalue()
    path = tmp_path / "stream.wav"
    path.write_bytes(wav_bytes)

    sources = [
        AudioSource.from_path(str(path)),
        AudioSource.from_url(path.as_uri()),
        AudioSource.from_bytes(wav_bytes),
        AudioSource.from_base64(base64.b64encode(wav_bytes).decode()),
        AudioSource.from_pcm(pcm, sample_rate=1000, channels=2),
    ]

    for source in sources:
        full = source.load().as_waveform()
        chunks = list(source.stream(chunk_size_ms=2))

        assert all(type(chunk).__name__ == "AudioChunk" for chunk in chunks)
        assert [chunk.info.frame_count for chunk in chunks] == [2, 2, 1]
        assert [chunk.offset_ms for chunk in chunks] == [0, 2, 4]
        assert [chunk.is_final for chunk in chunks] == [False, False, True]
        assert all(chunk.info.sample_rate == 1000 for chunk in chunks)
        assert all(chunk.info.channels == 2 for chunk in chunks)
        np.testing.assert_array_equal(
            np.concatenate([chunk.as_waveform().samples for chunk in chunks]),
            full.samples,
        )

        chunk_waveform = chunks[0].as_waveform()
        first_view = chunk_waveform.samples
        second_view = chunk_waveform.samples
        assert np.shares_memory(first_view, second_view)
        assert first_view.flags.writeable is False
        with pytest.raises(ValueError):
            first_view[0] = 0

    with pytest.raises(Exception, match="chunk_size_ms must be greater than zero"):
        list(sources[0].stream(chunk_size_ms=0))

def test_stream_chunks_can_be_transformed_as_waveforms(tmp_path):
    samples = (100, 1000, 200, 2000, 300, 3000, 400, 4000, 500, 5000)
    pcm = struct.pack("<" + "h" * len(samples), *samples)
    encoded = io.BytesIO()
    with wave.open(encoded, "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(1000)
        wav.writeframes(pcm)
    wav_bytes = encoded.getvalue()
    path = tmp_path / "stream-options.wav"
    path.write_bytes(wav_bytes)
    sources = [
        AudioSource.from_path(str(path)),
        AudioSource.from_url(path.as_uri()),
        AudioSource.from_bytes(wav_bytes),
        AudioSource.from_base64(base64.b64encode(wav_bytes).decode()),
        AudioSource.from_pcm(pcm, sample_rate=1000, channels=2),
    ]

    for source in sources:
        full = source.load().as_waveform().to_mono()
        chunks = list(source.stream(chunk_size_ms=2))
        transformed = [chunk.as_waveform("mono").resample(2000) for chunk in chunks]

        assert chunks
        assert all(chunk.info.sample_rate == 1000 for chunk in chunks)
        assert all(chunk.info.channels == 2 for chunk in chunks)
        assert [chunk.offset_ms for chunk in chunks] == sorted(
            chunk.offset_ms for chunk in chunks
        )
        assert [chunk.is_final for chunk in chunks[:-1]] == [False] * (len(chunks) - 1)
        assert chunks[-1].is_final is True
        streamed = np.concatenate([waveform.samples for waveform in transformed])
        original = np.concatenate(
            [chunk.as_waveform("mono").samples for chunk in chunks]
        )
        np.testing.assert_allclose(original, full.samples, atol=1e-6)
        assert all(waveform.sample_rate == 2000 for waveform in transformed)
        assert np.isfinite(streamed).all()
        assert np.abs(streamed).max(initial=0.0) <= 1.0

    with pytest.raises(Exception, match="sample rate"):
        sources[0].load().as_waveform().resample(0)

def test_source_stream_default_chunk():
    pcm = struct.pack("<" + "h" * 250, *range(250))

    source = AudioSource.from_pcm(pcm, sample_rate=1000)
    stream = source.stream()
    chunks = list(stream)

    assert [chunk.info.frame_count for chunk in chunks] == [100, 100, 50]
    assert [chunk.offset_ms for chunk in chunks] == [0, 100, 200]
    assert [chunk.is_final for chunk in chunks] == [False, False, True]
    assert type(stream).__name__ == "AudioStream"
    assert hasattr(source, "stream")
    assert not hasattr(source, "astream")
    assert not hasattr(source, "open")
    assert not hasattr(source, "aopen")

def test_audio_stream_can_resample_without_downmix():
    # 8 kHz stereo 250 ms → 16 kHz stereo, still two named channels.
    stream = AudioSource.from_pcm(b"\0\0" * 4000, sample_rate=8000, channels=2).stream(
        chunk_size_ms=250,
        sample_rate=16000,
    )
    assert "left" in stream.timelines
    assert "right" in stream.timelines
    assert "mono" not in stream.timelines
    chunks = list(stream)
    assert chunks
    assert all(chunk.as_waveform().sample_rate == 16000 for chunk in chunks)
    assert all(chunk.as_waveform().channels == 2 for chunk in chunks)
    assert stream.as_waveform().sample_rate == 16000
    assert stream.as_waveform().channels == 2

def test_streaming_resampler_can_flush_across_chunks():
    # 8 kHz 静音分成两块，最后一块冲刷后应对齐 16 kHz 帧数。
    resampler = StreamingResampler(8000, 16000)
    first = resampler.process([0.0] * 4000, is_final=False)
    rest = resampler.process([0.0] * 4000, is_final=True)
    assert len(first) + len(rest) == 16000

def test_audio_stream_close_prevents_conversion():
    stream = AudioSource.from_pcm(b"\0\0" * 250, sample_rate=1000).stream(100)
    next(stream)
    stream.close()

    assert stream.is_complete is False
    assert stream.is_closed is True
    assert list(stream) == []
    with pytest.raises(RuntimeError, match="completely consumed"):
        stream.to_audio()

def test_audio_stream_sync_and_async_iteration_cannot_be_mixed():
    stream = AudioSource.from_pcm(b"\0\0" * 500, sample_rate=1000).stream(100)
    next(stream)

    async def consume():
        return [chunk async for chunk in stream]

    with pytest.raises(RuntimeError, match="cannot mix"):
        asyncio.run(consume())

def test_audio_db_accepts_completed_audio_not_audio_stream(tmp_path):
    db = AudioDB.create(str(tmp_path / "stream.db"))
    stream = AudioSource.from_pcm(b"\0\0" * 100, sample_rate=1000).stream(
        50, id="stream"
    )

    with pytest.raises(TypeError):
        db.insert(stream)

    list(stream)
    audio = stream.to_audio()
    db.insert(audio)
    assert db["stream"].timeline("mono").duration_ms == 100

def test_waveform_split_at_low_energy_is_lossless_and_frame_aligned():
    samples = np.ones(62, dtype=np.float32)
    samples[50:56] = 0.0
    waveform = Waveform(samples, sample_rate=10, channels=2)

    chunks = waveform.split_at_low_energy(max_duration_ms=3000)

    assert len(chunks) == 2
    assert all(chunk.frame_count <= 30 for chunk in chunks)
    assert all(chunk.channels == 2 for chunk in chunks)
    np.testing.assert_array_equal(
        np.concatenate([chunk.samples for chunk in chunks]),
        samples,
    )

    with pytest.raises(Exception, match="chunk size must be greater than zero"):
        waveform.split_at_low_energy(max_duration_ms=0)

def test_normalization_api_is_removed():
    audio = Waveform(np.array([0.1, -0.25, 0.5], dtype=np.float32), sample_rate=16000)
    chunk = next(
        AudioSource.from_pcm(b"\0\0", sample_rate=16000).stream(chunk_size_ms=100)
    )

    assert not hasattr(audio, "normalize")
    assert not hasattr(audio, "is_normalized")
    assert not hasattr(chunk, "normalize")
    assert not hasattr(chunk, "is_normalized")

def test_waveform_from_base64_decodes_wav_bytes():
    wav = io.BytesIO()
    with wave.open(wav, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(8000)
        writer.writeframes(struct.pack("<hh", 0, 1000))
    encoded = base64.b64encode(wav.getvalue()).decode("ascii")

    waveform = Waveform.from_base64(encoded)

    assert waveform.sample_rate == 8000
    assert waveform.channels == 1
    assert waveform.source_format.encoding == "wav"

def test_source_aload_returns_loaded_audio():
    pcm = struct.pack("<hhhh", 0, 1000, -1000, 2000)
    source = AudioSource.from_pcm(pcm, sample_rate=8000, channels=2)

    async def load():
        return await source.aload()

    waveform = asyncio.run(load()).as_waveform()

    assert waveform.sample_rate == 8000
    assert waveform.channels == 2

def test_source_aload_from_path_returns_loaded_audio(tmp_path):
    wav_path = tmp_path / "audio.wav"
    with wave.open(str(wav_path), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(8000)
        writer.writeframes(struct.pack("<hh", 0, 1000))

    async def load():
        return await AudioSource.from_path(str(wav_path)).aload()

    waveform = asyncio.run(load()).as_waveform()

    assert waveform.sample_rate == 8000
    assert waveform.channels == 1
    assert waveform.source_format.encoding == "wav"

def test_audio_stream_async_iteration_matches_sync_stream():
    pcm = struct.pack("<" + "h" * 800, *[index % 1000 for index in range(800)])
    source = AudioSource.from_pcm(pcm, sample_rate=8000)

    async def collect():
        stream = source.stream(chunk_size_ms=20)
        chunks = []
        async for chunk in stream:
            chunks.append(chunk)
        assert stream.is_complete is True
        return chunks

    asynchronous = asyncio.run(collect())
    synchronous = list(source.stream(chunk_size_ms=20))

    assert [chunk.offset_ms for chunk in asynchronous] == [
        chunk.offset_ms for chunk in synchronous
    ]
    assert [chunk.is_final for chunk in asynchronous] == [
        chunk.is_final for chunk in synchronous
    ]
    np.testing.assert_array_equal(
        np.concatenate([chunk.as_waveform().samples for chunk in asynchronous]),
        np.concatenate([chunk.as_waveform().samples for chunk in synchronous]),
    )

def test_url_audio_stream_async_iteration_does_not_block_the_event_loop():
    wav = io.BytesIO()
    with wave.open(wav, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(8000)
        writer.writeframes(struct.pack("<" + "h" * 800, *([100] * 800)))
    payload = wav.getvalue()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            time.sleep(0.2)
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    source = AudioSource.from_url(f"http://127.0.0.1:{server.server_port}/audio.wav")

    async def collect_and_probe():
        async def collect():
            stream = await asyncio.to_thread(source.stream, 20)
            return [chunk async for chunk in stream]

        task = asyncio.create_task(collect())
        await asyncio.sleep(0.03)
        assert not task.done()
        return await task

    try:
        chunks = asyncio.run(collect_and_probe())
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=1)

    assert chunks
    assert chunks[-1].is_final is True

def test_url_aload_uses_async_download_and_blocking_decode():
    wav = io.BytesIO()
    with wave.open(wav, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(8000)
        writer.writeframes(struct.pack("<hhhh", 0, 1000, -1000, 2000))
    payload = wav.getvalue()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            time.sleep(0.2)
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    source = AudioSource.from_url(f"http://127.0.0.1:{server.server_port}/audio.wav")

    async def load_and_probe_loop():
        task = asyncio.create_task(source.aload())
        await asyncio.sleep(0.03)
        assert not task.done(), (
            "download should still be waiting on the delayed HTTP response"
        )
        return await task

    try:
        audio = asyncio.run(load_and_probe_loop())
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=1)

    waveform = audio.as_waveform()
    assert waveform.sample_rate == 8000
    assert waveform.channels == 1
    assert waveform.source_format.encoding == "wav"

def test_audio_display_builds_ipython_player_for_selected_range(monkeypatch):
    import IPython.display

    displayed = []
    players = []

    def make_player(**kwargs):
        players.append(kwargs)
        return object()

    monkeypatch.setattr(IPython.display, "Audio", make_player)
    monkeypatch.setattr(IPython.display, "display", displayed.append)
    audio = Waveform(np.arange(10, dtype=np.float32), sample_rate=10)

    audio.display(start_ms=200, end_ms=500, autoplay=True)

    assert len(displayed) == 1
    assert len(players) == 1
    np.testing.assert_array_equal(players[0]["data"], np.array([2.0, 3.0, 4.0]))
    assert players[0]["rate"] == 10
    assert players[0]["autoplay"] is True

    with pytest.raises(ValueError, match="end_ms must be greater"):
        audio.display(start_ms=500, end_ms=200)

def test_audio_source_url_repr_keeps_filename_and_hides_query():
    source = AudioSource.from_url(
        "https://audio.example.com/a/very/long/path/to/session_123456789.wav"
        "?token=secret&expires=never"
    )

    rendered = repr(source)
    assert rendered.startswith('AudioSource(url="https://audio.example.com/')
    assert rendered.endswith('session_123456789.wav?…")')
    assert "secret" not in rendered

def test_database_query_filters_automatic_creation_and_update_times(tmp_path):
    import time
    from datetime import datetime, timedelta, timezone

    db = AudioDB.create(str(tmp_path / "timestamps.db"))
    audio = Audio.from_source(
        AudioSource.from_pcm(b"\0\0" * 1000, sample_rate=1000),
        id="timestamped",
    )
    before_insert = datetime.now(timezone.utc) - timedelta(seconds=1)
    db.insert(audio)
    after_insert = datetime.now(timezone.utc)

    assert [
        doc.id
        for doc in db.query(
            created_from=before_insert,
            created_until=after_insert,
        )
    ] == ["timestamped"]
    assert db.query(created_until=before_insert) == []

    time.sleep(0.002)
    update_boundary = datetime.now(timezone.utc)
    assert db.update(audio) is False
    assert db.query(updated_from=update_boundary) == []

    time.sleep(0.002)
    audio.metadata["changed"] = True
    assert db.update(audio) is True
    assert [doc.id for doc in db.query(updated_from=update_boundary)] == ["timestamped"]
    assert db.query(created_from=update_boundary) == []

def test_database_query_validates_datetime_filters(tmp_path):
    from datetime import datetime, timedelta, timezone

    db = AudioDB.create(str(tmp_path / "timestamp-validation.db"))
    now = datetime.now(timezone.utc)

    with pytest.raises(ValueError, match="timezone-aware"):
        db.query(created_from=datetime.now())
    with pytest.raises(ValueError, match="created_from must not exceed created_until"):
        db.query(created_from=now, created_until=now - timedelta(seconds=1))
    with pytest.raises(ValueError, match="updated_from must not exceed updated_until"):
        db.query(updated_from=now, updated_until=now - timedelta(seconds=1))

def test_audio_and_audio_stream_convenience_factories(tmp_path):
    wav_path = tmp_path / "audio (1).wav"
    with wave.open(str(wav_path), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(8000)
        writer.writeframes(struct.pack("<hh", 0, 1000))

    encoded = wav_path.read_bytes()
    encoded_base64 = base64.b64encode(encoded).decode()
    from_file = Audio.from_path(wav_path, id="file")
    from_url = Audio.from_url(wav_path.as_uri(), id="url")
    from_bytes = Audio.from_bytes(encoded, id="bytes")
    from_base64 = Audio.from_base64(encoded_base64, id="base64")
    from_pcm = Audio.from_pcm(struct.pack("<hh", 0, 1000), 8000, id="pcm")
    assert isinstance(from_file.source, AudioSource)
    assert isinstance(from_bytes.source, AudioSource)
    assert {
        audio.id for audio in (from_file, from_url, from_bytes, from_base64, from_pcm)
    } == {"file", "url", "bytes", "base64", "pcm"}
    assert all(
        audio.as_waveform().channels == 1
        for audio in (from_file, from_url, from_bytes, from_base64, from_pcm)
    )

    streams = [
        AudioStream.from_path(wav_path, id="file-stream"),
        AudioStream.from_url(wav_path.as_uri(), id="url-stream"),
        AudioStream.from_bytes(encoded, id="bytes-stream"),
        AudioStream.from_base64(encoded_base64, id="base64-stream"),
        AudioStream.from_pcm(
            struct.pack("<hh", 0, 1000), 8000, id="pcm-stream"
        ),
    ]
    assert [stream.id for stream in streams] == [
        "file-stream",
        "url-stream",
        "bytes-stream",
        "base64-stream",
        "pcm-stream",
    ]
    assert all(len(list(stream)) == 1 for stream in streams)

    assert Waveform.from_path(wav_path).channels == 1
    assert Waveform.from_bytes(wav_path.read_bytes()).channels == 1
    assert Waveform.from_source(from_file.source).channels == 1
    assert not hasattr(Audio, "from_file")
    assert from_file.load() is from_file
    assert not hasattr(from_file.source.load().as_waveform(), "num_channels")
    assert repr(from_file).startswith('Audio(id="file", file="')
    assert 'duration="1ms"' in repr(from_file)
    rendered_file = str(from_file)
    assert " Audio · file " in rendered_file
    assert "╭─ Audio " not in rendered_file
    assert "WAV  ·  8 kHz  ·  Mono  ·  0.001 s" in rendered_file
    assert str(wav_path)[:40] in rendered_file

def test_from_path_accepts_str_and_pathlib_path(tmp_path):
    wav_path = tmp_path / "audio.wav"
    with wave.open(str(wav_path), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(8000)
        writer.writeframes(struct.pack("<h", 0) * 80)

    from_path = Audio.from_path(wav_path)
    from_str = Audio.from_path(str(wav_path))
    assert from_path.as_waveform().frame_count == from_str.as_waveform().frame_count
    assert AudioSource.from_path(wav_path).path == str(wav_path)
    stream = AudioStream.from_path(wav_path, 100)
    assert list(stream)

def test_audiodb_restores_audio_info_without_reopening_source(tmp_path):
    wav_path = tmp_path / "ephemeral.wav"
    with wave.open(str(wav_path), "wb") as writer:
        writer.setnchannels(2)
        writer.setsampwidth(2)
        writer.setframerate(8000)
        writer.writeframes(b"\0\0" * 16)

    doc = Audio.from_source(AudioSource.from_path(str(wav_path)), id="ephemeral")
    db = AudioDB.create(str(tmp_path / "audio-info.db"))
    db.insert(doc)
    wav_path.unlink()

    loaded = db["ephemeral"]
    assert not hasattr(loaded, "is_loaded")
    assert loaded.info.sample_rate == 8000
    assert loaded.info.channels == 2
    assert loaded.info.frame_count == 8
    assert loaded.info.duration_ms == pytest.approx(1)
    assert list(loaded.timelines) == ["left", "right"]
