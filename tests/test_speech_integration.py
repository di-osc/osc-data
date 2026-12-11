import asyncio
import shutil
import wave
from pathlib import Path

import numpy as np
import pytest

from osc_data.annotation import AudioEvent, Speaker, Speech, Transcription
from osc_data.audio import AsrDataError, Audio, AudioSource, AudioStream
from osc_data.audio_db import AudioDB
from osc_data.speech_metrics import evaluate_dataset


def test_annotation_db_and_evaluation_share_the_public_audio(tmp_path):
    audio = Audio.from_pcm(b"\0\0" * 800, 8000, id="example")
    timeline = audio.timeline()
    reference = timeline.annotate(
        0, 60, Speech(speaker=Speaker("caller"), transcription=Transcription("hello"))
    )
    prediction = timeline.annotate(
        0, 60, Speech(speaker=Speaker("caller"), transcription=Transcription("hello")),
        is_reference=False, source="model",
    )
    timeline.annotate(60, 100, AudioEvent("noise"))
    assert isinstance(reference, Speech)
    assert prediction.source == "model"
    assert timeline.reference_transcript.text == "hello"
    assert timeline.prediction_transcript("model").text == "hello"
    audio.metadata["checked"] = True
    audio.validate()

    path = tmp_path / "speech.db"
    database = AudioDB.create(path)
    database.insert(audio)
    reopened = AudioDB.open(path, read_only=True)["example"]
    assert type(reopened) is Audio
    assert reopened.metadata == {"checked": True}
    assert [event.name for event in reopened.timeline().reference] == ["speech", "noise"]
    result = evaluate_dataset([reopened], transcription="model", normalize=False)
    assert result.transcription["model"].cer == 0


def test_persistence_reconstructs_in_place_stereo_edits_and_live_timeline(tmp_path):
    audio = Audio.from_pcm(b"\0\0" * 160, 8000, channels=2, id="edited")
    timeline = audio.timeline("left")
    timeline.annotate(0, 8, Speech())
    audio.data[0] = 0.123456
    audio.data[1] = -0.325678
    np.testing.assert_array_equal(timeline.as_waveform().samples, audio.data[0])

    path = tmp_path / "edited.db"
    AudioDB.create(path).insert(audio)
    reopened = AudioDB.open(path)["edited"]
    assert reopened.data is None
    assert reopened.info.channels == 2
    assert reopened.sample_rate == 8000
    np.testing.assert_array_equal(reopened.load().data, audio.data)
    assert len(reopened.timeline("left").reference) == 1

    audio.data = np.zeros(80, dtype=np.float32)
    with pytest.raises(AsrDataError, match="channel layout"):
        audio.validate()


def test_transformed_stream_and_array_only_audio_round_trip(tmp_path):
    source = AudioSource.from_pcm(b"\0\0" * 160, 8000, channels=2)
    stream = source.stream(sample_rate=16000, mono=True)
    list(stream)
    transformed = stream.to_audio()
    assert type(transformed) is Audio
    assert transformed.sample_rate == 16000
    assert transformed.data.ndim == 1

    array_only = Audio(data=np.linspace(-0.1, 0.1, 80, dtype=np.float32), sample_rate=8000)
    db_path = tmp_path / "array.db"
    database = AudioDB.create(db_path)
    for audio in (array_only, transformed):
        database.insert(audio)
        restored = AudioDB.open(db_path)[audio.id].load()
        assert restored.sample_rate == audio.sample_rate
        np.testing.assert_array_equal(restored.data, audio.data)


def test_source_and_pcm_stream_options_match_rust():
    # 225 ms of stereo PCM, matching the Rust streaming regression.
    pcm = b"\0" * 7200
    source = AudioSource.from_pcm(pcm, 8000, channels=2)
    defaults = source.stream()
    assert defaults.id
    assert (defaults.info.sample_rate, defaults.info.channels) == (8000, 2)
    assert next(iter(defaults)).info.frame_count == 800

    for stream in (
        source.stream(80, id="aligned", sample_rate=16000, mono=True),
        AudioStream.from_pcm(
            pcm, 8000, 2, 80, id="aligned", target_sample_rate=16000, mono=True
        ),
    ):
        assert (stream.info.sample_rate, stream.info.channels) == (16000, 1)
        assert [(chunk.offset_ms, chunk.info.frame_count) for chunk in stream] == [
            (0, 1280),
            (80, 1280),
            (160, 1040),
        ]
        audio = stream.to_audio()
        assert audio.id == "aligned"
        assert audio.as_waveform().frame_count == 3600


def test_audio_from_source_caches_waveform(tmp_path):
    path = tmp_path / "source.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\0\x20")
    source = AudioSource.from_path(path)
    eager = Audio.from_source(source, id="sync")
    async_eager = asyncio.run(Audio.afrom_source(source, id="async"))
    path.unlink()

    assert (eager.id, async_eager.id) == ("sync", "async")
    for audio in (eager, async_eager):
        np.testing.assert_array_equal(audio.as_waveform().samples, [0.25])


def test_resampling_an_edited_file_uses_current_samples_and_preserves_annotations(tmp_path):
    path = tmp_path / "original.wav"
    Audio.from_pcm(b"\0\0" * 800, 8000).save(path)
    audio = Audio(uri=path).load()
    audio.timeline().annotate(0, 80, Speech())
    audio.data[:] = 0.25
    expected = Audio(data=audio.data.copy(), sample_rate=8000).load(sample_rate=16000)

    audio.load(sample_rate=16000)
    assert audio.sample_rate == 16000
    assert len(audio.timeline().reference) == 1
    np.testing.assert_array_equal(audio.data, expected.data)
    database_path = tmp_path / "resampled.db"
    AudioDB.create(database_path).insert(audio)
    restored = AudioDB.open(database_path)[audio.id].load()
    assert restored.sample_rate == 16000
    np.testing.assert_array_equal(restored.data, expected.data)


def test_audio_model_fields_and_deep_copy_without_docarray():
    audio = Audio.from_pcm(b"\0\0" * 80, 8000, id="doc")
    audio.timeline().annotate(0, 5, Speech())
    copy = audio.model_copy(deep=True)
    copy.data[:] = 0.5
    assert copy.timeline().as_waveform().samples[0] == 0.5
    assert audio.as_waveform().samples[0] == 0
    assert len(copy.timeline().reference) == 1

    restored = Audio.model_validate(audio.model_dump())
    assert type(restored) is Audio
    assert restored.id == "doc"
    assert restored.sample_rate == 8000
    assert type(restored.data) is np.ndarray
    np.testing.assert_array_equal(restored.data, audio.data)


def test_unified_async_audio_factories_and_streams():
    async def run():
        source = AudioSource.from_pcm(b"\0\0" * 80, 8000)
        first = await Audio.afrom_source(source, id="factory")
        second = await source.aload(id="source")
        stream = source.stream()
        chunks = [chunk async for chunk in stream]
        assert chunks
        assert first.id == "factory"
        assert second.id == "source"
        assert type(first) is type(second) is type(stream.to_audio()) is Audio

    asyncio.run(run())


@pytest.mark.parametrize(
    "sample,count,encoding,reference_prefix",
    [(100, 99, "Wav", "喂，哎，你好"), (200, 202, "Mp3", "我要投诉。")],
)
def test_v12_database_from_before_integration_is_still_writable(
    tmp_path, sample, count, encoding, reference_prefix
):
    fixture = Path(__file__).parents[1] / "examples" / "asr_datasets" / f"call-{sample}.db"
    destination = tmp_path / "legacy.db"
    shutil.copyfile(fixture, destination)
    database = AudioDB.open(destination)
    assert len(database) == count
    audio = next(iter(database))
    assert type(audio) is Audio
    assert audio.info.sample_rate == 16000
    assert audio.metadata["legacy_format"]["encoding"] == encoding
    timeline = audio.timeline()
    text = timeline.reference_transcript.text
    assert text.startswith(reference_prefix)
    event = timeline.reference[0]
    timeline.annotate(
        event.start_ms, event.end_ms, Speech(transcription=Transcription(text)),
        is_reference=False, source="migration-check",
    )
    audio.metadata["migration_test"] = True
    assert database.update(audio)
    restored = AudioDB.open(destination, read_only=True)[audio.id]
    assert restored.metadata["migration_test"]
    assert restored.timeline().reference_transcript.text == text
    result = evaluate_dataset([restored], transcription="migration-check", normalize=False)
    assert result.transcription["migration-check"].cer == 0
