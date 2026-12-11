use std::path::Path;

use osc_data::annotation::{
    ActivityEvaluation, ActivityEventEvaluation, AudioEvent, EventConflictKind, EventId,
    EventOverlap, Gender, SPEECH_EVENT_NAME, Sentence, Speaker, Speech, TimeRange, Timeline,
    TimelineEvalConfig, TimelineEvalError, TimelineEvaluation, TimelineEventError, Token,
    Transcript, Transcription, TranscriptionEvaluation, TranscriptionNormalization,
};
use osc_data::audio::{self, decode};
use osc_data::audio::{
    Audio, AudioChannel, AudioChunk, AudioEncoding, AudioError, AudioFormat, AudioInfo,
    AudioSource, AudioStream, StreamOptions, StreamingResampler, Waveform,
};
use osc_data::audio_db::{
    AudioDataset, AudioDatasetError, AudioDb, AudioDbError, AudioDbInfo, AudioDbMode, AudioQuery,
    DEFAULT_QUERY_LIMIT, MAX_QUERY_LIMIT, read_audio_db_info,
};
use osc_data::speech_metrics::{
    CerStats, ChineseTextNormalizationOptions, DatasetActivityEvaluation,
    DatasetActivityEventEvaluation, DatasetEvalError, DatasetEvaluation, DatasetEvaluator,
    DatasetSpeakerEvaluation, DatasetTranscriptionEvaluation, TextNormalizationError, compute_cer,
    evaluate_dataset, normalize_for_cer, normalize_zh, normalize_zh_with_options,
};

#[test]
fn stable_public_paths_compile() {
    let _: Option<Waveform> = None;
    let _: Option<audio::Waveform> = None;
    let _: Option<AudioDb> = None;
    let _: Option<AudioDataset> = None;
    let _: Option<AudioDatasetError> = None;
    let _: Option<AudioChunk> = None;
    let _: Option<Audio> = None;
    let _: Option<AudioStream> = None;
    let _: Option<StreamingResampler> = None;
    let _: Option<AudioEvent> = None;
    let _: Option<EventId> = None;
    let _: Option<EventConflictKind> = None;
    let _: Option<EventOverlap> = None;
    let _: Option<TimelineEventError> = None;
    let _: Option<Gender> = None;
    let _: &'static str = SPEECH_EVENT_NAME;
    let _: Option<AudioChannel> = None;
    let _: Option<AudioDbError> = None;
    let _: Option<AudioDbInfo> = None;
    let _: Option<AudioDbMode> = None;
    let _: Option<AudioEncoding> = None;
    let _: Option<AudioError> = None;
    let _: Option<AudioFormat> = None;
    let _: Option<AudioInfo> = None;
    let _: Option<AudioQuery> = None;
    let _: Option<AudioSource> = None;
    let _ = AudioSource::from_modelscope("org/name", "wav/a.wav", None);
    let _: fn(&str, &str, Option<&str>, Option<&Path>) -> Result<AudioDb, AudioDbError> =
        AudioDb::from_modelscope;
    let _: Option<CerStats> = None;
    let _: Option<Speaker> = None;
    let _: Option<Sentence> = None;
    let _: Option<TimeRange> = None;
    let _: Option<Timeline> = None;
    let _: Option<Token> = None;
    let _: Option<Transcript> = None;
    let _: Option<Transcription> = None;
    let _: Option<TimelineEvalConfig> = None;
    let _: Option<TimelineEvalError> = None;
    let _: Option<TimelineEvaluation> = None;
    let _: Option<TranscriptionEvaluation> = None;
    let _: Option<Speech> = None;
    let _: Option<ActivityEvaluation> = None;
    let _: Option<ActivityEventEvaluation> = None;
    let _: Option<TranscriptionNormalization> = None;
    let _: Option<DatasetEvalError> = None;
    let _: Option<DatasetEvaluation> = None;
    let _: Option<DatasetEvaluator> = None;
    let _: Option<DatasetTranscriptionEvaluation> = None;
    let _: Option<DatasetSpeakerEvaluation> = None;
    let _: Option<DatasetActivityEvaluation> = None;
    let _: Option<DatasetActivityEventEvaluation> = None;
    let _: Option<TextNormalizationError> = None;
    let _: Option<ChineseTextNormalizationOptions> = None;
    let _: fn(&str, &str) -> CerStats = compute_cer;
    let _: fn(&str, bool) -> String = normalize_for_cer;
    let _ = normalize_zh("2026");
    let _ = normalize_zh_with_options("花儿", ChineseTextNormalizationOptions::default());
    let _ = evaluate_dataset([], &TimelineEvalConfig::new());
    let timeline = Timeline::new("mono", 1_000);
    let _ = timeline.eval(&TimelineEvalConfig::new().with_transcription("asr"));
    let _: fn(&Path) -> anyhow::Result<Waveform> = decode::decode_path_audio;
    let _: usize = DEFAULT_QUERY_LIMIT;
    let _: usize = MAX_QUERY_LIMIT;
    let _ = || {
        let path = Path::new("unused");
        let _ = read_audio_db_info(path);
    };
}

#[test]
fn audio_stream_grows_timelines_and_converts_without_redecoding() {
    let source = AudioSource::from_pcm_s16le(vec![0; 2_000], 1_000, 1);
    let mut stream = source
        .stream_with_id("stream-1", 250)
        .expect("create stream");

    assert_eq!(stream.position_ms(), 0);
    assert_eq!(
        stream
            .timeline(AudioChannel::Mono)
            .expect("valid channel")
            .expect("mono timeline")
            .duration,
        0,
    );

    let first = stream.next().expect("first chunk").expect("decode chunk");
    assert_eq!(first.offset_ms, 0);
    assert_eq!(stream.position_ms(), 250);
    assert_eq!(
        stream
            .timeline(AudioChannel::Mono)
            .expect("valid channel")
            .expect("mono timeline")
            .duration,
        250,
    );

    let remaining = stream
        .by_ref()
        .collect::<Result<Vec<_>, _>>()
        .expect("remaining chunks");
    assert!(!remaining.is_empty());
    assert!(stream.is_complete());
    assert_eq!(stream.as_waveform().frame_count(), 1_000);

    let mut audio = stream.into_audio().expect("complete stream converts");
    assert_eq!(audio.id, "stream-1");
    assert_eq!(
        audio.as_waveform().expect("cached waveform").frame_count(),
        1_000
    );
}

#[test]
fn audio_from_source_caches_waveform_but_probe_source_does_not() -> anyhow::Result<()> {
    let path = std::env::temp_dir().join(format!("osc-data-{}.wav", uuid::Uuid::new_v4()));
    let mut wav = hound::WavWriter::create(
        &path,
        hound::WavSpec {
            channels: 1,
            sample_rate: 8_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        },
    )?;
    wav.write_sample(8_192_i16)?;
    wav.finalize()?;

    let source = AudioSource::from_path(&path);
    let runtime = tokio::runtime::Runtime::new()?;
    let mut eager = Audio::from_source(source.clone())?;
    let mut async_eager = runtime.block_on(Audio::afrom_source(source.clone()))?;
    let mut probed = Audio::probe_source(source.clone())?;
    let mut async_probed = runtime.block_on(Audio::aprobe_source(source.clone()))?;
    let mut with_id = Audio::with_id("probe-only", source)?;
    std::fs::remove_file(path)?;

    for audio in [&mut eager, &mut async_eager] {
        assert_eq!(audio.as_waveform()?.samples, [0.25]);
    }
    assert_eq!(with_id.id, "probe-only");
    for audio in [&mut probed, &mut async_probed, &mut with_id] {
        assert_eq!(audio.info.sample_rate, 8_000);
        assert_eq!(audio.info.frame_count, 1);
        assert!(audio.as_waveform().is_err());
    }
    Ok(())
}

#[test]
fn audio_stream_options_apply_id_chunk_size_and_output_format() -> anyhow::Result<()> {
    // 225 ms of stereo PCM, matching the Python streaming regression.
    let source = AudioSource::from_pcm_s16le(vec![0; 7_200], 8_000, 2);
    let mut defaults = source.stream_with_options(StreamOptions::default())?;
    assert!(!defaults.id.is_empty());
    assert_eq!(
        (defaults.info.sample_rate, defaults.info.channels),
        (8_000, 2)
    );
    assert_eq!(defaults.next().expect("first chunk")?.frame_count(), 800);

    let mut stream = source.stream_with_options(StreamOptions {
        id: Some("aligned".into()),
        chunk_size_ms: 80,
        sample_rate: Some(16_000),
        mono: Some(true),
    })?;
    assert_eq!((stream.info.sample_rate, stream.info.channels), (16_000, 1));
    let mut boundaries = Vec::new();
    for chunk in stream.by_ref() {
        let chunk = chunk?;
        boundaries.push((chunk.offset_ms, chunk.frame_count()));
    }
    assert_eq!(boundaries, [(0, 1_280), (80, 1_280), (160, 1_040)]);
    let mut audio = stream.into_audio()?;
    assert_eq!(audio.id, "aligned");
    assert_eq!(audio.as_waveform()?.frame_count(), 3_600);
    Ok(())
}

#[test]
fn audio_and_stream_convenience_factories_are_public() {
    let pcm = vec![0; 2_000];
    let mut audio = Audio::from_pcm_s16le(pcm.clone(), 1_000, 1).expect("load audio");
    assert_eq!(audio.as_waveform().expect("waveform").frame_count(), 1_000);

    let mut stream = AudioStream::from_pcm_s16le(pcm, 1_000, 1, 250).expect("create audio stream");
    assert_eq!(stream.by_ref().count(), 4);
    assert!(stream.is_complete());
}

#[test]
fn timeline_uses_one_annotation_write_method() {
    let mut timeline = Timeline::new("audio", 1_000);
    timeline
        .annotate(0, 1_000, Speech::new())
        .expect("reference annotation");
    timeline
        .annotate_with(
            0,
            1_000,
            Speech::new().with_transcription(
                Transcription::new("hello").with_sentences(vec![Sentence::new("hello", 0, 1_000)]),
            ),
            false,
            Some("asr"),
        )
        .expect("prediction annotation");

    assert_eq!(timeline.reference.len(), 1);
    assert_eq!(timeline.prediction.len(), 1);
}
