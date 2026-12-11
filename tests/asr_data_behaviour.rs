use std::collections::BTreeMap;

use osc_data::annotation::{
    AudioEvent, Sentence, Speaker, Speech, TimeRange, Timeline, TimelineEventError, Token,
    Transcription,
};
use osc_data::audio::{
    Audio, AudioChannel, AudioChunk, AudioEncoding, AudioError, AudioFormat, AudioSource, Waveform,
};
use osc_data::audio_db::{AudioDb, AudioDbError, AudioDbMode, AudioQuery, MAX_QUERY_LIMIT};

trait PushEvent {
    fn push_event(
        &mut self,
        is_reference: bool,
        event: AudioEvent,
    ) -> Result<&AudioEvent, TimelineEventError>;
}

impl PushEvent for Timeline {
    fn push_event(
        &mut self,
        is_reference: bool,
        event: AudioEvent,
    ) -> Result<&AudioEvent, TimelineEventError> {
        let range = event.range();
        let source = event.source().map(str::to_owned);
        self.annotate_with(
            range.start_ms,
            range.end_ms,
            event,
            is_reference,
            source.as_deref(),
        )
    }
}

fn pcm_source(duration_ms: usize, channels: u16) -> AudioSource {
    AudioSource::from_pcm_s16le(
        vec![0; duration_ms * usize::from(channels) * 2],
        1_000,
        channels,
    )
}

#[test]
fn waveform_round_trips_pcm16_samples() {
    let waveform = Waveform::from_i16_pcm(&[0, 16_384, -16_384, 32_767], 16_000);

    assert_eq!(waveform.sample_rate, 16_000);
    assert_eq!(waveform.channels, 1);
    assert_eq!(waveform.duration_ms(), 0.25);
    assert_eq!(waveform.to_i16_pcm(), vec![0, 16_384, -16_384, 32_767]);
}

#[test]
fn stereo_waveform_uses_interleaved_frames_for_duration_and_slicing() {
    let waveform = Waveform::new_with_channels(
        vec![
            1.0, 10.0, // frame 0
            2.0, 20.0, // frame 1
            3.0, 30.0, // frame 2
            4.0, 40.0, // frame 3
        ],
        1_000,
        2,
    );

    assert_eq!(waveform.frame_count(), 4);
    assert_eq!(waveform.duration_ms(), 4.0);

    let slice = waveform.slice_ms(1, 3);
    assert_eq!(slice.channels, 2);
    assert_eq!(slice.sample_rate, 1_000);
    assert_eq!(slice.samples, vec![2.0, 20.0, 3.0, 30.0]);
}

#[test]
fn stereo_waveform_rejects_incomplete_interleaved_frames() {
    assert_eq!(
        Waveform::try_new_with_channels(vec![1.0, 2.0, 3.0], 16_000, 2),
        Err(AudioError::IncompleteFrame {
            samples: 3,
            channels: 2,
        })
    );
}

#[test]
fn stereo_pcm_bytes_reject_incomplete_interleaved_frames() {
    let mut bytes = Vec::new();
    for sample in [1_i16, 2_i16, 3_i16] {
        bytes.extend_from_slice(&sample.to_le_bytes());
    }

    assert_eq!(
        Waveform::from_i16_pcm_bytes_with_channels(&bytes, 16_000, 2),
        Err(AudioError::IncompleteFrame {
            samples: 3,
            channels: 2,
        })
    );
}

#[test]
fn stereo_waveform_can_extract_channels_and_downmix_to_mono() -> Result<(), AudioError> {
    let waveform = Waveform::new_with_channels(
        vec![
            1.0, 3.0, // frame 0
            2.0, 4.0, // frame 1
        ],
        16_000,
        2,
    );

    let left = waveform.channel(0)?;
    assert_eq!(left.channels, 1);
    assert_eq!(left.samples, vec![1.0, 2.0]);

    let right = waveform.channel(1)?;
    assert_eq!(right.channels, 1);
    assert_eq!(right.samples, vec![3.0, 4.0]);

    let mono = waveform.to_mono()?;
    assert_eq!(mono.channels, 1);
    assert_eq!(mono.samples, vec![2.0, 3.0]);
    Ok(())
}

#[test]
fn append_rejects_waveforms_with_different_channel_counts() {
    let mut mono = Waveform::new(vec![0.0, 1.0], 16_000);
    let stereo = Waveform::new_with_channels(vec![0.0, 0.0, 1.0, 1.0], 16_000, 2);

    assert_eq!(mono.append(&stereo), Err(AudioError::InvalidChannelCount));
}

#[test]
fn time_range_reports_duration_and_overlap() {
    let range = TimeRange::new(100, 240);

    assert_eq!(range.duration(), 140);
    assert!(range.overlaps(&TimeRange::new(120, 190)));
    assert!(!range.overlaps(&TimeRange::new(30, 90)));
    assert_eq!(TimeRange::new(0, 50).duration(), 50);
}

#[test]
fn annotation_model_is_status_free() {
    let mut timeline = Timeline::new("audio", 100);
    timeline
        .push_event(true, transcription_annotation(0, 100, "hello", None))
        .unwrap();

    assert_eq!(timeline.reference_transcript().text, "hello");
}

/// 把事件的时间和来源填上。`None` 事件名表示一个普通的非语音事件。
fn placed(start: usize, end: usize, source: Option<&str>, mut event: AudioEvent) -> AudioEvent {
    let source = source.map(str::to_owned);
    match &mut event {
        AudioEvent::Base {
            range,
            source: slot,
            ..
        } => {
            *range = TimeRange::new(start, end);
            *slot = source;
        }
        AudioEvent::Speech(speech) => {
            speech.range = TimeRange::new(start, end);
            speech.source = source;
        }
    }
    event
}

fn activity_annotation(
    start: usize,
    end: usize,
    event: Option<&str>,
    source: Option<&str>,
) -> AudioEvent {
    let event = match event {
        Some("speech") => Speech::new().into(),
        Some(name) => AudioEvent::new(name),
        None => AudioEvent::new("noise"),
    };
    placed(start, end, source, event)
}

fn speaker_annotation(
    start: usize,
    end: usize,
    name: &str,
    text: Option<&str>,
    source: Option<&str>,
) -> AudioEvent {
    let mut event = Speech::new().with_speaker(Speaker::new(name));
    if let Some(text) = text {
        event = event.with_transcription(
            Transcription::new(text).with_sentences(vec![Sentence::new(text, start, end)]),
        );
    }
    placed(start, end, source, event.into())
}

fn transcription_annotation(
    start: usize,
    end: usize,
    text: &str,
    source: Option<&str>,
) -> AudioEvent {
    placed(
        start,
        end,
        source,
        Speech::new()
            .with_transcription(
                Transcription::new(text).with_sentences(vec![Sentence::new(text, start, end)]),
            )
            .into(),
    )
}

#[test]
fn annotation_overlap_reference_activity_is_partitioned_by_event() {
    let mut timeline = Timeline::new("audio", 300);
    let first = timeline
        .push_event(true, activity_annotation(0, 100, None, None))
        .unwrap()
        .id()
        .to_owned();

    assert_eq!(
        timeline
            .push_event(true, activity_annotation(0, 100, None, None))
            .unwrap()
            .id(),
        first.as_str()
    );
    assert_eq!(timeline.reference.len(), 1);
    assert!(
        timeline
            .push_event(true, activity_annotation(100, 200, None, None))
            .is_ok()
    );
    assert!(
        timeline
            .push_event(true, activity_annotation(50, 150, None, None))
            .is_err()
    );
    assert!(
        timeline
            .push_event(true, activity_annotation(50, 150, Some("speech"), None))
            .is_ok()
    );
    assert!(
        timeline
            .push_event(true, activity_annotation(200, 250, Some("   "), None))
            .is_err()
    );
}

#[test]
fn annotation_overlap_reference_speakers_are_partitioned_by_name() {
    let mut timeline = Timeline::new("audio", 300);
    timeline
        .push_event(true, speaker_annotation(0, 100, "alice", None, None))
        .unwrap();

    assert!(
        timeline
            .push_event(true, speaker_annotation(50, 150, "alice", None, None))
            .is_err()
    );
    assert!(
        timeline
            .push_event(true, speaker_annotation(50, 150, "bob", None, None))
            .is_ok()
    );
}

#[test]
fn annotation_overlap_reference_text_uses_one_top_level_lane() {
    let mut timeline = Timeline::new("audio", 300);
    timeline
        .push_event(true, transcription_annotation(0, 100, "hello", None))
        .unwrap();

    assert!(
        timeline
            .push_event(true, transcription_annotation(50, 150, "world", None))
            .is_err()
    );
    assert!(
        timeline
            .push_event(
                true,
                speaker_annotation(50, 150, "alice", Some("world"), None)
            )
            .is_err()
    );

    let mut speakers = Timeline::new("audio", 300);
    speakers
        .push_event(
            true,
            speaker_annotation(0, 100, "alice", Some("hello"), None),
        )
        .unwrap();
    assert!(
        speakers
            .push_event(
                true,
                speaker_annotation(50, 150, "bob", Some("world"), None)
            )
            .is_ok()
    );
}

#[test]
fn annotation_overlap_prediction_is_partitioned_by_source() {
    let mut timeline = Timeline::new("audio", 300);
    timeline
        .push_event(false, activity_annotation(0, 100, None, Some("vad-a")))
        .unwrap();

    assert!(
        timeline
            .push_event(false, activity_annotation(50, 150, None, Some("vad-a")))
            .is_err()
    );
    assert!(
        timeline
            .push_event(false, activity_annotation(50, 150, None, Some("vad-b")))
            .is_ok()
    );
    assert!(
        timeline
            .push_event(false, activity_annotation(150, 200, None, None))
            .is_err()
    );
    assert!(
        timeline
            .push_event(false, activity_annotation(150, 200, None, Some("   ")))
            .is_err()
    );
}

#[test]
fn annotation_overlap_prediction_speaker_and_text_rules_are_per_source() {
    let mut speakers = Timeline::new("audio", 300);
    speakers
        .push_event(
            false,
            speaker_annotation(0, 100, "alice", None, Some("diarizer")),
        )
        .unwrap();
    assert!(
        speakers
            .push_event(
                false,
                speaker_annotation(50, 150, "alice", None, Some("diarizer"))
            )
            .is_err()
    );
    assert!(
        speakers
            .push_event(
                false,
                speaker_annotation(50, 150, "bob", None, Some("diarizer"))
            )
            .is_ok()
    );
    assert!(
        speakers
            .push_event(
                false,
                speaker_annotation(50, 150, "alice", None, Some("other"))
            )
            .is_ok()
    );

    let mut text = Timeline::new("audio", 300);
    text.push_event(
        false,
        transcription_annotation(0, 100, "hello", Some("asr")),
    )
    .unwrap();
    assert!(
        text.push_event(
            false,
            speaker_annotation(50, 150, "alice", Some("world"), Some("asr"))
        )
        .is_err()
    );
    assert!(
        text.push_event(
            false,
            transcription_annotation(50, 150, "world", Some("other"))
        )
        .is_ok()
    );
}

#[test]
fn annotation_overlap_prediction_relabel_is_atomic() {
    let mut timeline = Timeline::new("audio", 300);
    timeline
        .push_event(false, activity_annotation(0, 100, None, Some("a")))
        .unwrap();
    timeline
        .push_event(false, activity_annotation(50, 150, None, Some("b")))
        .unwrap();
    let before = timeline.prediction.clone();

    assert!(timeline.relabel_prediction_source("b", "a").is_err());
    assert_eq!(timeline.prediction, before);
}

#[test]
fn prediction_sources_are_grouped_by_annotation_kind() {
    let mut timeline = Timeline::new("audio", 300);
    timeline
        .push_event(
            false,
            activity_annotation(0, 100, Some("speech"), Some("silero-vad")),
        )
        .unwrap();
    timeline
        .push_event(
            false,
            transcription_annotation(0, 100, "hello", Some("qwen-asr")),
        )
        .unwrap();

    let sources = timeline.prediction_sources();
    assert_eq!(sources["speech"], vec!["qwen-asr", "silero-vad"]);
    assert!(sources["event"].is_empty());
    assert_eq!(sources.len(), 2);
}

#[test]
fn annotation_overlap_audio_validation_rejects_direct_vector_mutation() {
    let mut audio = Audio::with_id("audio", pcm_source(300, 1)).expect("audio document");
    let timeline = audio
        .ensure_timeline(AudioChannel::Mono, Some(300))
        .unwrap();
    timeline
        .reference
        .push(activity_annotation(0, 100, None, None));
    timeline
        .reference
        .push(activity_annotation(50, 150, None, None));

    assert!(audio.validate().is_err());
}

#[test]
fn timeline_derives_transcript_from_all_text_annotations() {
    let mut timeline = Timeline::new("audio_1", 100);
    timeline
        .push_event(true, transcription_annotation(0, 40, "partial", None))
        .unwrap();
    timeline
        .push_event(
            true,
            placed(
                40,
                100,
                None,
                Speech::new()
                    .with_language("English")
                    .with_transcription(Transcription::new("hello").with_sentences(vec![
                            Sentence::new("hello", 40, 100)
                                .with_tokens(vec![Token::new("hello").with_range(40, 100)]),
                        ]))
                    .into(),
            ),
        )
        .unwrap();
    timeline
        .push_event(true, transcription_annotation(100, 130, "world", None))
        .unwrap();

    let transcript = timeline.reference_transcript();

    assert_eq!(transcript.text, "partial hello world");
    assert_eq!(transcript.language.as_deref(), Some("English"));
    assert_eq!(transcript.segments.len(), 3);
}

#[test]
fn transcription_text_stands_alone_without_sentences_or_tokens() {
    let mut timeline = Timeline::new("audio", 200);
    // 后写入的更早区间仍应按语音起点排到前面。
    timeline
        .annotate(
            100,
            200,
            Speech::new().with_transcription(Transcription::new("后句")),
        )
        .unwrap();
    timeline
        .annotate(
            0,
            100,
            Speech::new().with_transcription(
                Transcription::new("前句全文").with_sentences(vec![Sentence::new("前句", 0, 100)]),
            ),
        )
        .unwrap();

    let transcript = timeline.reference_transcript();

    // 全文以 text 为准，不把句子文本再拼进去。
    assert_eq!(transcript.text, "前句全文 后句");
    assert_eq!(transcript.segments.len(), 1);
    assert!(transcript.segments[0].tokens.is_empty());
    let text_only = timeline
        .reference
        .iter()
        .find(|event| {
            event
                .transcription()
                .is_some_and(|item| item.text == "后句")
        })
        .expect("text-only speech");
    assert!(
        text_only
            .transcription()
            .expect("transcription")
            .sentences
            .is_empty()
    );
}

#[test]
fn audio_keeps_independent_channel_timelines() {
    let mut audio = Audio::with_id("call-1", pcm_source(100, 2)).expect("audio document");
    let transcription = |text: &str| transcription_annotation(0, 100, text, None);

    audio
        .ensure_timeline(AudioChannel::Left, Some(100))
        .expect("left timeline")
        .push_event(true, transcription("caller"))
        .unwrap();
    audio
        .ensure_timeline(AudioChannel::Right, None)
        .expect("right timeline")
        .push_event(true, transcription("agent"))
        .unwrap();

    assert_eq!(
        audio
            .timeline(AudioChannel::Left)
            .expect("valid channel")
            .expect("left timeline")
            .reference_transcript()
            .text,
        "caller"
    );
    assert_eq!(
        audio
            .timeline(AudioChannel::Right)
            .expect("valid channel")
            .expect("right timeline")
            .reference_transcript()
            .text,
        "agent"
    );
    assert!(audio.mono_timeline().is_none());
    assert!(audio.timeline(AudioChannel::Channel(0)).is_err());
    assert!(audio.timeline(AudioChannel::Channel(1)).is_err());
}

#[test]
fn audio_timelines_own_a_shared_duration_and_channel_normalization() {
    let mut audio = Audio::with_id("call-1", pcm_source(500, 2)).expect("audio document");
    audio
        .ensure_timeline(AudioChannel::from_index(1), Some(500))
        .expect("right timeline");

    assert_eq!(audio.id, "call-1");
    assert_eq!(audio.timeline_duration(), Some(500));
    assert_eq!(AudioChannel::from_index(0), AudioChannel::Left);
    assert_eq!(AudioChannel::from_index(1), AudioChannel::Right);
    assert_eq!(AudioChannel::Right.index(), Some(1));
    assert_eq!(AudioChannel::Mono.index(), None);
    assert_eq!(AudioChannel::Right.name(), "right");
    assert!(
        audio
            .timelines()
            .values()
            .all(|timeline| timeline.audio_id == "call-1" && timeline.duration == 500)
    );
    assert!(audio.validate().is_ok());
    assert!(
        audio
            .remove_timeline(AudioChannel::Right)
            .expect("canonical channel")
            .is_some()
    );
}

#[test]
fn waveform_splits_stereo_at_low_energy_without_changing_samples() -> Result<(), AudioError> {
    let mut samples = vec![1.0_f32; 62];
    for frame in 25..28 {
        samples[frame * 2] = 0.0;
        samples[frame * 2 + 1] = 0.0;
    }
    let waveform = Waveform::new_with_channels(samples.clone(), 10, 2);

    let chunks = waveform.split_at_low_energy(3_000)?;

    assert_eq!(chunks.len(), 2);
    assert!(chunks.iter().all(|chunk| chunk.frame_count() <= 30));
    assert!(chunks.iter().all(|chunk| chunk.channels == 2));
    assert_eq!(
        chunks
            .iter()
            .flat_map(|chunk| chunk.samples.iter().copied())
            .collect::<Vec<_>>(),
        samples
    );
    Ok(())
}

#[test]
fn audio_chunks_expose_local_audio_and_timeline_coordinates() -> Result<(), AudioError> {
    let chunks = Waveform::new(vec![0.0; 250], 1_000).chunk(100)?;

    assert_eq!(
        chunks.iter().map(|chunk| chunk.index).collect::<Vec<_>>(),
        vec![0, 1, 2]
    );
    assert_eq!(chunks[1].to_timeline_range(10, 50)?, (110, 150));
    assert_eq!(chunks[0].info().frame_count, 100);
    assert_eq!(chunks[0].as_waveform().frame_count(), 100);
    assert_eq!(chunks[2].end_ms(), 250);
    Ok(())
}

#[test]
fn waveform_low_energy_split_rejects_zero_duration() {
    let waveform = Waveform::new(vec![0.0], 16_000);
    assert_eq!(
        waveform.split_at_low_energy(0),
        Err(AudioError::InvalidChunkSize)
    );
}

fn annotated_audio() -> Audio {
    let mut timeline = Timeline::new("audio_1", 100);
    timeline
        .push_event(true, transcription_annotation(0, 100, "hello", None))
        .unwrap();
    let audio = Audio::with_id("audio_1", pcm_source(100, 2))
        .expect("audio document")
        .with_timeline(timeline)
        .with_metadata_value("sha256", serde_json::json!("sha"));
    audio.with_metadata_value("model", serde_json::json!("qwen3-asr"))
}

#[test]
fn waveform_from_pcm_matches_source_load() {
    let bytes = vec![0u8, 0, 0xe8, 0x03, 0x18, 0xfc, 0xd0, 0x07];
    let mut via_source = AudioSource::from_pcm_s16le(bytes.clone(), 8_000, 2)
        .load()
        .expect("source load");
    let via_source = via_source.as_waveform().expect("loaded waveform");
    let via_waveform = Waveform::from_pcm_s16le(bytes, 8_000, 2).expect("waveform from pcm");
    assert_eq!(via_source, via_waveform);
}

#[test]
fn waveform_applies_optional_sample_rate_and_mono_explicitly() {
    let bytes = [0_i16, 1000, -1000, 2000]
        .into_iter()
        .flat_map(i16::to_le_bytes)
        .collect::<Vec<_>>();
    let source = AudioSource::from_pcm_s16le(bytes, 8_000, 2);

    let mut audio = source.load().expect("load source");
    let transformed = audio
        .as_waveform()
        .expect("waveform")
        .to_mono()
        .expect("mono")
        .resample(16_000)
        .expect("resample");

    assert_eq!(transformed.sample_rate, 16_000);
    assert_eq!(transformed.channels, 1);
    assert!(transformed.samples.iter().all(|sample| sample.is_finite()));
    assert!(
        transformed
            .samples
            .iter()
            .all(|sample| (-1.0..=1.0).contains(sample))
    );

    let preserved = audio.as_waveform().expect("preserve source format");
    assert_eq!(preserved.sample_rate, 8_000);
    assert_eq!(preserved.channels, 2);
}

#[test]
fn audio_source_loads_pcm_and_waveform_ops_preserve_original_format() {
    let bytes = [0_i16, 1000, -1000, 2000]
        .into_iter()
        .flat_map(i16::to_le_bytes)
        .collect::<Vec<_>>();
    let mut audio = Audio::with_id("pcm", AudioSource::from_pcm_s16le(bytes, 8_000, 2))
        .expect("audio document");

    let waveform = audio.as_waveform().expect("load PCM source");
    assert_eq!(waveform.sample_rate, 8_000);
    assert_eq!(waveform.channels, 2);
    assert_eq!(
        waveform.source_format,
        Some(AudioFormat {
            encoding: AudioEncoding::PcmS16Le,
            sample_rate: 8_000,
            channels: 2,
        })
    );

    let mono = waveform.to_mono().expect("downmix");
    let resampled = mono.resample(16_000).expect("resample");
    assert_eq!(resampled.sample_rate, 16_000);
    assert_eq!(resampled.channels, 1);
    assert_eq!(resampled.source_format, waveform.source_format);
}

#[test]
fn audio_source_probe_and_audio_doc_initialize_timelines_without_decoding() {
    let source = AudioSource::from_pcm_s16le(vec![0; 24], 1_000, 2);
    let info = source.probe().expect("probe PCM source");
    let doc = Audio::from_source(source).expect("document from stereo source");

    assert_eq!(info.sample_rate, 1_000);
    assert_eq!(info.channels, 2);
    assert_eq!(info.frame_count, 6);
    assert_eq!(info.duration_ms(), 6.0);
    assert_eq!(doc.timelines().len(), 2);
    assert_eq!(
        doc.timeline(AudioChannel::Left)
            .expect("left channel")
            .expect("left timeline")
            .duration,
        6
    );
    assert!(
        doc.timeline(AudioChannel::Right)
            .expect("right channel")
            .is_some()
    );
    assert!(
        doc.timeline(AudioChannel::Mono)
            .expect("mono channel")
            .is_none()
    );
}

#[test]
fn audio_doc_uses_ceiling_duration_and_indexed_multichannel_timeline_names() {
    let mono_source = AudioSource::from_pcm_s16le(vec![0; 4], 3, 1);
    let mono_doc = Audio::from_source(mono_source).expect("mono document");
    assert_eq!(
        mono_doc.timelines().keys().copied().collect::<Vec<_>>(),
        vec![AudioChannel::Mono]
    );
    assert_eq!(mono_doc.timeline_duration(), Some(667));

    let source = AudioSource::from_pcm_s16le(vec![0; 16], 1_000, 4);
    let multi_doc = Audio::from_source(source).expect("multichannel document");
    assert_eq!(
        multi_doc.timelines().keys().copied().collect::<Vec<_>>(),
        vec![
            AudioChannel::Left,
            AudioChannel::Right,
            AudioChannel::Channel(2),
            AudioChannel::Channel(3),
        ]
    );
}

#[test]
fn audio_source_probe_rejects_incomplete_pcm_frames() {
    let source = AudioSource::from_pcm_s16le(vec![0; 6], 16_000, 2);
    assert!(source.probe().is_err());
}

#[test]
fn audio_db_crud_and_difference_update() {
    let path = std::env::temp_dir().join(format!("asr-db-{}.vasr", uuid::Uuid::new_v4().simple()));
    let mut db = AudioDb::create(&path).expect("open AudioDb");
    let mut first = annotated_audio();
    first
        .ensure_timeline(AudioChannel::Left, None)
        .expect("left timeline")
        .push_event(true, transcription_annotation(0, 100, "caller", None))
        .unwrap();
    first
        .ensure_timeline(AudioChannel::Right, None)
        .expect("right timeline")
        .push_event(true, transcription_annotation(0, 100, "agent", None))
        .unwrap();
    let mut second = Audio::with_id("second", pcm_source(250, 1)).expect("second audio document");
    second
        .ensure_timeline(AudioChannel::Mono, Some(250))
        .expect("mono timeline");
    db.insert(&first).expect("insert first");
    db.insert(&second).expect("insert second");
    db.set_metadata("dataset", &serde_json::json!("calls"))
        .expect("set database metadata");
    assert_eq!(
        db.metadata("dataset").expect("database metadata"),
        Some(serde_json::json!("calls"))
    );

    assert!(!db.update(&first).expect("unchanged update"));
    first = first.with_metadata_value("split", serde_json::json!("train"));
    assert!(db.update(&first).expect("changed update"));
    assert!(!db.update(&first).expect("second unchanged update"));
    let mut batch = vec![first.clone(), second.clone()];
    batch[0]
        .metadata
        .insert("batch".to_string(), serde_json::json!(1));
    batch[1]
        .metadata
        .insert("batch".to_string(), serde_json::json!(1));
    assert_eq!(db.update_many(&batch).expect("batch update"), 2);
    let first_page = db
        .query(&AudioQuery {
            limit: 1,
            ..AudioQuery::default()
        })
        .expect("first page");
    assert_eq!(first_page[0].audio_id(), "audio_1");
    let second_page = db
        .query(&AudioQuery {
            limit: 1,
            after: Some(first_page[0].audio_id()),
            ..AudioQuery::default()
        })
        .expect("second page");
    assert_eq!(second_page[0].audio_id(), "second");
    let filtered = db
        .query(&AudioQuery {
            min_duration: Some(50),
            max_duration: Some(150),
            metadata: BTreeMap::from([("split".to_string(), serde_json::json!("train"))]),
            ..AudioQuery::default()
        })
        .expect("filtered query");
    assert_eq!(filtered.len(), 1);
    assert_eq!(filtered[0].metadata["split"], serde_json::json!("train"));
    assert!(matches!(
        db.query(&AudioQuery {
            limit: MAX_QUERY_LIMIT + 1,
            ..AudioQuery::default()
        }),
        Err(AudioDbError::QueryLimitExceeded { .. })
    ));
    let missing = Audio::with_id("missing", pcm_source(1, 1)).expect("missing audio document");
    assert!(matches!(
        db.update(&missing),
        Err(AudioDbError::NotFound { audio_id }) if audio_id == "missing"
    ));
    assert!(db.delete("second").expect("delete"));
    assert!(!db.delete("second").expect("delete missing"));
    drop(db);
    let db = AudioDb::open(&path, AudioDbMode::ReadOnly).expect("reopen");
    let remaining = db.query(&AudioQuery::default()).expect("query remaining");
    assert_eq!(remaining.len(), 1);
    assert_eq!(remaining[0].audio_id(), "audio_1");
    assert_eq!(
        remaining[0]
            .timeline(AudioChannel::Left)
            .expect("valid channel")
            .expect("left timeline")
            .reference_transcript()
            .text,
        "caller"
    );
    assert_eq!(
        remaining[0]
            .timeline(AudioChannel::Right)
            .expect("valid channel")
            .expect("right timeline")
            .reference_transcript()
            .text,
        "agent"
    );
    std::fs::remove_file(path).ok();
}

#[test]
fn audio_db_rejects_every_schema_before_current() {
    let path = std::env::temp_dir().join(format!(
        "asr-db-old-schema-{}.vasr",
        uuid::Uuid::new_v4().simple()
    ));
    assert_eq!(AudioDb::SCHEMA_VERSION, 12);

    for version in 1..12 {
        let connection = rusqlite::Connection::open(&path).expect("open v1 fixture");
        connection
            .pragma_update(None, "application_id", 0x5641_5352_i64)
            .expect("set application id");
        connection
            .pragma_update(None, "user_version", version)
            .expect("set schema version");
        drop(connection);

        assert!(matches!(
            AudioDb::open(&path, AudioDbMode::ReadOnly),
            Err(AudioDbError::UnsupportedSchema { found, expected: 12 }) if found == version
        ));
        std::fs::remove_file(&path).ok();
    }
}

#[test]
fn audio_db_create_and_open_are_explicit() {
    let path = std::env::temp_dir().join(format!(
        "asr-db-explicit-{}.db",
        uuid::Uuid::new_v4().simple()
    ));

    assert!(matches!(
        AudioDb::open(&path, AudioDbMode::ReadWrite),
        Err(AudioDbError::DatabaseNotFound { .. })
    ));
    let db = AudioDb::create(&path).expect("create database");
    drop(db);
    assert!(matches!(
        AudioDb::create(&path),
        Err(AudioDbError::AlreadyExists { .. })
    ));
    AudioDb::open(&path, AudioDbMode::ReadWrite).expect("open existing database");
    std::fs::remove_file(path).ok();
}

#[test]
fn peak_normalize_scales_when_peak_exceeds_one() {
    let mut waveform = Waveform::new(vec![0.0, 2.0, -2.0], 16_000);
    waveform.peak_normalize();
    assert_eq!(waveform.samples, vec![0.0, 1.0, -1.0]);
}

#[test]
fn peak_normalize_leaves_in_range_samples_unchanged() {
    let original = vec![-1.0, -0.5, 0.0, 0.25, 1.0];
    let waveform = Waveform::new(original.clone(), 16_000).with_peak_normalize();
    assert_eq!(waveform.samples, original);
}

#[test]
fn peak_normalize_zeros_non_finite_values_before_scaling() {
    let mut waveform = Waveform::new(vec![f32::NAN, f32::INFINITY, 2.0, -2.0], 16_000);
    waveform.peak_normalize();
    assert_eq!(waveform.samples, vec![0.0, 0.0, 1.0, -1.0]);
}

#[test]
fn stereo_samples_are_downmixed_by_averaging_channels() {
    let stereo = Waveform::new_with_channels(
        vec![
            1.0, 3.0, // frame 0
            2.0, 4.0, // frame 1
        ],
        16_000,
        2,
    );
    let mono = stereo.to_mono().expect("downmix");
    assert_eq!(mono.samples, vec![2.0, 3.0]);
}

#[test]
fn audio_chunk_peak_normalize_matches_waveform() {
    let mut chunk = AudioChunk {
        samples: vec![0.5, 2.0],
        sample_rate: 16_000,
        channels: 1,
        source_format: None,
        index: 0,
        offset_ms: 0,
        is_final: true,
    };
    chunk.peak_normalize();
    assert_eq!(chunk.samples, vec![0.25, 1.0]);
}

#[test]
fn confidence_is_serialized_inside_the_annotation_payload() {
    let event = placed(
        0,
        1_000,
        Some("vad"),
        Speech::new().with_confidence(0.98).into(),
    );

    let value = serde_json::to_value(event).expect("serialize event");
    let confidence = value["Speech"]["confidence"]
        .as_f64()
        .expect("numeric confidence");
    assert!((confidence - 0.98).abs() < 1e-6);
}

#[test]
fn waveform_display_renders_summary_and_sparkline() {
    let waveform = Waveform::new(vec![0.0, 0.25, -0.5, 1.0, -0.5, 0.25, 0.0, 0.0], 8)
        .with_source_format(AudioFormat {
            encoding: AudioEncoding::Wav,
            sample_rate: 8,
            channels: 1,
        });

    let output = format!("{waveform}");
    assert!(output.contains(" Waveform "));
    assert!(output.contains("WAV  ·  8 Hz  ·  Mono  ·  1.000 s  ·  8 frames"));
    assert!(output.contains(" Mono "));
    assert!(output.contains('╭') && output.contains('╰'));
    assert!(!output.contains("samples"));
    assert!(!output.contains("0.25"));
}

#[test]
fn timeline_display_renders_summary_and_annotation_tracks() {
    let mut timeline = Timeline::new("audio_test", 1_000);
    timeline
        .push_event(
            true,
            placed(0, 350, None, Speech::new().with_confidence(0.9).into()),
        )
        .expect("activity");

    let output = format!("{timeline}");
    assert!(output.contains(" Timeline · "));
    assert!(output.contains("⏱  1.000 s  ·  ◆ 1 reference  ·  ◇ 0 prediction"));
    assert!(output.contains("🎵  audio · audio_test"));
    assert!(output.contains("🎙 Speech"));
    assert!(output.contains("1 annotations"));
}
