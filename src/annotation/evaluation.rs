use std::collections::{BTreeMap, BTreeSet, HashMap};

use thiserror::Error;

use super::{AudioEvent, Timeline};
use crate::annotation::range::TimeRange;
use crate::speech_metrics::{
    CerStats, ChineseTextNormalizationOptions, TextNormalizationError, compute_cer,
    normalize_for_cer, normalize_zh_with_options, normalize_zh_without_tn,
};

/// 转写评估前的文本归一化策略。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TranscriptionNormalization {
    /// 不做中文 TN，只按 CER 规则去标点和空白。
    None,
    /// 使用内嵌 WeText FST 做中文书面语到口语的转换。
    #[default]
    ChineseTn,
}

/// 单条时间轴上要评估哪些任务、哪些 source，以及中文 TN 开关。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TimelineEvalConfig {
    /// `None` disables this task when another task is explicitly selected.
    /// An empty vector selects every available source.
    pub transcription_sources: Option<Vec<String>>,
    /// `None` disables this task when another task is explicitly selected.
    /// An empty vector selects every available source.
    pub activity_sources: Option<Vec<String>>,
    pub transcription_normalization: TranscriptionNormalization,
    pub traditional_to_simple: bool,
    pub full_to_half: bool,
    pub remove_erhua: bool,
    pub remove_interjections: bool,
    pub remove_puncts: bool,
}

impl Default for TimelineEvalConfig {
    fn default() -> Self {
        Self {
            transcription_sources: None,
            activity_sources: None,
            transcription_normalization: TranscriptionNormalization::default(),
            traditional_to_simple: true,
            full_to_half: true,
            remove_erhua: true,
            remove_interjections: true,
            remove_puncts: true,
        }
    }
}

impl TimelineEvalConfig {
    /// 默认配置：未显式选择任务时，评估所有同时有参考和预测的 source。
    pub fn new() -> Self {
        Self::default()
    }

    /// 只评估这一个转写 source。
    pub fn with_transcription(mut self, source: impl Into<String>) -> Self {
        self.transcription_sources = Some(vec![source.into()]);
        self
    }

    /// 评估给出的多个转写 source。
    pub fn with_transcriptions<I, S>(mut self, sources: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.transcription_sources = Some(sources.into_iter().map(Into::into).collect());
        self
    }

    /// 评估所有转写 source（空列表表示全选）。
    pub fn with_all_transcriptions(mut self) -> Self {
        self.transcription_sources = Some(Vec::new());
        self
    }

    /// 只评估这一个活动检测 source。
    pub fn with_activity(mut self, source: impl Into<String>) -> Self {
        self.activity_sources = Some(vec![source.into()]);
        self
    }

    /// 评估给出的多个活动检测 source。
    pub fn with_activity_sources<I, S>(mut self, sources: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.activity_sources = Some(sources.into_iter().map(Into::into).collect());
        self
    }

    /// 评估所有活动检测 source。
    pub fn with_all_activity(mut self) -> Self {
        self.activity_sources = Some(Vec::new());
        self
    }

    /// 设置转写文本归一化策略。
    pub fn with_transcription_normalization(
        mut self,
        normalization: TranscriptionNormalization,
    ) -> Self {
        self.transcription_normalization = normalization;
        self
    }

    /// 是否去掉儿化。
    pub fn with_remove_erhua(mut self, remove: bool) -> Self {
        self.remove_erhua = remove;
        self
    }

    /// 是否繁体转简体。
    pub fn with_traditional_to_simple(mut self, convert: bool) -> Self {
        self.traditional_to_simple = convert;
        self
    }

    /// 是否全角转半角。
    pub fn with_full_to_half(mut self, convert: bool) -> Self {
        self.full_to_half = convert;
        self
    }

    /// 是否删除语气词。
    pub fn with_remove_interjections(mut self, remove: bool) -> Self {
        self.remove_interjections = remove;
        self
    }

    /// 是否删除标点。
    pub fn with_remove_puncts(mut self, remove: bool) -> Self {
        self.remove_puncts = remove;
        self
    }

    /// 把评估开关转换成 [`ChineseTextNormalizationOptions`]。
    pub(crate) fn chinese_tn_options(&self) -> ChineseTextNormalizationOptions {
        ChineseTextNormalizationOptions {
            traditional_to_simple: self.traditional_to_simple,
            full_to_half: self.full_to_half,
            remove_erhua: self.remove_erhua,
            remove_interjections: self.remove_interjections,
            remove_puncts: self.remove_puncts,
        }
    }
}

#[derive(Debug, Error)]
/// 单条时间轴评估失败。
pub enum TimelineEvalError {
    #[error("the timeline has no reference annotations with matching prediction sources")]
    NoEvaluableAnnotations,
    #[error("{kind} reference annotations are missing")]
    MissingReference { kind: &'static str },
    #[error("{kind} predictions from source {prediction_source:?} are missing")]
    MissingPrediction {
        kind: &'static str,
        prediction_source: String,
    },
    #[error(transparent)]
    TextNormalization(#[from] TextNormalizationError),
}

#[derive(Debug, Clone, PartialEq)]
/// 一条时间轴上各 source 的转写和活动评估。
pub struct TimelineEvaluation {
    pub transcription: BTreeMap<String, TranscriptionEvaluation>,
    pub activity: BTreeMap<String, ActivityEvaluation>,
}

#[derive(Debug, Clone, PartialEq)]
/// 一个转写 source 相对参考的 CER 结果。
pub struct TranscriptionEvaluation {
    pub source: String,
    pub reference: String,
    pub hypothesis: String,
    pub normalized_reference: String,
    pub normalized_hypothesis: String,
    pub normalization: TranscriptionNormalization,
    pub stats: CerStats,
    pub hypothesis_chars: usize,
}

impl TranscriptionEvaluation {
    pub fn matches(&self) -> usize {
        self.stats
            .reference_chars
            .saturating_sub(self.stats.substitutions + self.stats.deletions)
    }

    pub fn precision(&self) -> f64 {
        ratio(
            self.matches(),
            self.matches() + self.stats.substitutions + self.stats.insertions,
        )
    }

    pub fn recall(&self) -> f64 {
        ratio(self.matches(), self.stats.reference_chars)
    }

    pub fn f1(&self) -> f64 {
        harmonic_mean(self.precision(), self.recall())
    }

    /// 归一化后的参考和假设是否完全相同。
    pub fn exact_match(&self) -> bool {
        self.normalized_reference == self.normalized_hypothesis
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
/// 一个活动事件的区间检测指标。
pub struct ActivityEventEvaluation {
    pub event: String,
    pub reference_ms: u64,
    pub predicted_ms: u64,
    pub true_positive_ms: u64,
    pub true_negative_ms: u64,
    pub false_positive_ms: u64,
    pub false_negative_ms: u64,
}

impl ActivityEventEvaluation {
    pub fn precision(&self) -> f64 {
        interval_precision(self.true_positive_ms, self.false_positive_ms)
    }

    pub fn recall(&self) -> f64 {
        interval_recall(self.true_positive_ms, self.false_negative_ms)
    }

    pub fn f1(&self) -> f64 {
        harmonic_mean(self.precision(), self.recall())
    }

    pub fn iou(&self) -> f64 {
        interval_iou(
            self.true_positive_ms,
            self.false_positive_ms,
            self.false_negative_ms,
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
/// 一个活动 source 的合并区间指标。
pub struct ActivityEvaluation {
    pub source: String,
    pub reference_ms: u64,
    pub predicted_ms: u64,
    pub true_positive_ms: u64,
    pub true_negative_ms: u64,
    pub false_positive_ms: u64,
    pub false_negative_ms: u64,
    pub events: BTreeMap<String, ActivityEventEvaluation>,
}

impl ActivityEvaluation {
    pub fn precision(&self) -> f64 {
        interval_precision(self.true_positive_ms, self.false_positive_ms)
    }

    pub fn recall(&self) -> f64 {
        interval_recall(self.true_positive_ms, self.false_negative_ms)
    }

    pub fn f1(&self) -> f64 {
        harmonic_mean(self.precision(), self.recall())
    }

    pub fn iou(&self) -> f64 {
        interval_iou(
            self.true_positive_ms,
            self.false_positive_ms,
            self.false_negative_ms,
        )
    }
}

impl Timeline {
    /// 用默认配置评估时间轴。
    pub fn eval(
        &self,
        config: &TimelineEvalConfig,
    ) -> Result<TimelineEvaluation, TimelineEvalError> {
        self.evaluate(config)
    }

    /// 按配置评估时间轴上的转写和活动。
    pub fn evaluate(
        &self,
        config: &TimelineEvalConfig,
    ) -> Result<TimelineEvaluation, TimelineEvalError> {
        self.evaluate_with_normalization_cache(config, &mut HashMap::new())
    }

    /// 带共享归一化缓存的时间轴评估。
    pub(crate) fn evaluate_with_normalization_cache(
        &self,
        config: &TimelineEvalConfig,
        normalization_cache: &mut HashMap<String, String>,
    ) -> Result<TimelineEvaluation, TimelineEvalError> {
        let auto_all = config.transcription_sources.is_none() && config.activity_sources.is_none();
        let transcription_selection = if auto_all {
            Some(&[][..])
        } else {
            config.transcription_sources.as_deref()
        };
        let activity_selection = if auto_all {
            Some(&[][..])
        } else {
            config.activity_sources.as_deref()
        };

        let mut transcription = BTreeMap::new();
        if let Some(selection) = transcription_selection {
            let has_reference = self.reference.iter().any(is_final_text_annotation);
            if has_reference {
                for source in selected_sources(selection, self.transcription_sources()) {
                    let evaluation = self.evaluate_transcription(
                        &source,
                        config.transcription_normalization,
                        config.chinese_tn_options(),
                        normalization_cache,
                    )?;
                    transcription.insert(source, evaluation);
                }
            } else if !selection.is_empty() {
                return Err(TimelineEvalError::MissingReference {
                    kind: "transcription",
                });
            }
        }

        let mut activity = BTreeMap::new();
        if let Some(selection) = activity_selection {
            // 每个 span 都是一个音频事件，语音的事件名固定为 speech。
            let has_reference = !self.reference.is_empty();
            if has_reference {
                for source in selected_sources(selection, self.activity_sources()) {
                    let evaluation = self.evaluate_activity(&source)?;
                    activity.insert(source, evaluation);
                }
            } else if !selection.is_empty() {
                return Err(TimelineEvalError::MissingReference { kind: "activity" });
            }
        }

        if transcription.is_empty() && activity.is_empty() {
            return Err(TimelineEvalError::NoEvaluableAnnotations);
        }
        Ok(TimelineEvaluation {
            transcription,
            activity,
        })
    }

    /// 这条时间轴上出现过的转写预测 source。
    pub fn transcription_sources(&self) -> BTreeSet<String> {
        self.prediction
            .iter()
            .filter(|annotation| is_final_text_annotation(annotation))
            .filter_map(|event| event.source().map(str::to_owned))
            .collect()
    }

    /// 这条时间轴上出现过的活动预测 source。
    ///
    /// 语音和其他音频事件都算活动。
    pub fn activity_sources(&self) -> BTreeSet<String> {
        self.prediction
            .iter()
            .filter_map(|event| event.source().map(str::to_owned))
            .collect()
    }

    /// 计算一个转写 source 的 CER。
    fn evaluate_transcription(
        &self,
        source: &str,
        normalization: TranscriptionNormalization,
        options: ChineseTextNormalizationOptions,
        normalization_cache: &mut HashMap<String, String>,
    ) -> Result<TranscriptionEvaluation, TimelineEvalError> {
        if !self.reference.iter().any(is_final_text_annotation) {
            return Err(TimelineEvalError::MissingReference {
                kind: "transcription",
            });
        }
        if !self
            .predictions_by_source(source)
            .any(is_final_text_annotation)
        {
            return Err(TimelineEvalError::MissingPrediction {
                kind: "transcription",
                prediction_source: source.to_owned(),
            });
        }
        let reference = self.reference_transcript().text;
        let hypothesis = self.prediction_transcript(source).text;
        let normalized_reference =
            normalize_transcription(&reference, normalization, options, normalization_cache)?;
        let normalized_hypothesis =
            normalize_transcription(&hypothesis, normalization, options, normalization_cache)?;
        let stats = compute_cer(&normalized_reference, &normalized_hypothesis);
        let hypothesis_chars = normalized_hypothesis.chars().count();
        Ok(TranscriptionEvaluation {
            source: source.to_owned(),
            reference,
            hypothesis,
            normalized_reference,
            normalized_hypothesis,
            normalization,
            stats,
            hypothesis_chars,
        })
    }

    /// 计算一个活动 source 的区间指标。
    fn evaluate_activity(&self, source: &str) -> Result<ActivityEvaluation, TimelineEvalError> {
        let reference = merged_activity_ranges(self.reference.iter(), None);
        if reference.is_empty() {
            return Err(TimelineEvalError::MissingReference { kind: "activity" });
        }
        let prediction = merged_activity_ranges(self.predictions_by_source(source), None);
        if prediction.is_empty() {
            return Err(TimelineEvalError::MissingPrediction {
                kind: "activity",
                prediction_source: source.to_owned(),
            });
        }
        let overall = interval_counts(&reference, &prediction, self.duration as u64);
        let event_names = activity_events(self.reference.iter())
            .union(&activity_events(self.predictions_by_source(source)))
            .cloned()
            .collect::<BTreeSet<_>>();
        let events = event_names
            .into_iter()
            .map(|event| {
                let reference = merged_activity_ranges(self.reference.iter(), Some(&event));
                let prediction =
                    merged_activity_ranges(self.predictions_by_source(source), Some(&event));
                let counts = interval_counts(&reference, &prediction, self.duration as u64);
                (
                    event.clone(),
                    ActivityEventEvaluation {
                        event,
                        reference_ms: counts.reference_ms,
                        predicted_ms: counts.predicted_ms,
                        true_positive_ms: counts.true_positive_ms,
                        true_negative_ms: counts.true_negative_ms,
                        false_positive_ms: counts.false_positive_ms,
                        false_negative_ms: counts.false_negative_ms,
                    },
                )
            })
            .collect();
        Ok(ActivityEvaluation {
            source: source.to_owned(),
            reference_ms: overall.reference_ms,
            predicted_ms: overall.predicted_ms,
            true_positive_ms: overall.true_positive_ms,
            true_negative_ms: overall.true_negative_ms,
            false_positive_ms: overall.false_positive_ms,
            false_negative_ms: overall.false_negative_ms,
            events,
        })
    }
}

/// 按配置归一化转写文本。
fn normalize_transcription(
    text: &str,
    normalization: TranscriptionNormalization,
    options: ChineseTextNormalizationOptions,
    cache: &mut HashMap<String, String>,
) -> Result<String, TextNormalizationError> {
    normalize_transcription_with(text, normalization, cache, |text| {
        normalize_transcription_text(text, normalization, options)
    })
}

/// 公开的转写归一化入口，供数据集评估复用。
pub(crate) fn normalize_transcription_text(
    text: &str,
    normalization: TranscriptionNormalization,
    options: ChineseTextNormalizationOptions,
) -> Result<String, TextNormalizationError> {
    match normalization {
        TranscriptionNormalization::None => Ok(text.to_owned()),
        TranscriptionNormalization::ChineseTn
            if requires_chinese_tn(text)
                || (options.remove_erhua && (text.contains('儿') || text.contains('兒'))) =>
        {
            normalize_zh_with_options(text, options).map(|text| normalize_for_cer(&text, true))
        }
        TranscriptionNormalization::ChineseTn
            if options.traditional_to_simple
                || options.full_to_half
                || options.remove_interjections
                || options.remove_puncts =>
        {
            normalize_zh_without_tn(text, options).map(|text| normalize_for_cer(&text, true))
        }
        TranscriptionNormalization::ChineseTn => Ok(normalize_for_cer(text, true)),
    }
}

/// 文本是否含数字或符号，从而需要跑 FST。
fn requires_chinese_tn(text: &str) -> bool {
    use unicode_general_category::{GeneralCategory, get_general_category};

    text.chars().any(|character| {
        matches!(
            get_general_category(character),
            GeneralCategory::DecimalNumber
                | GeneralCategory::LetterNumber
                | GeneralCategory::OtherNumber
                | GeneralCategory::MathSymbol
                | GeneralCategory::CurrencySymbol
                | GeneralCategory::ModifierSymbol
                | GeneralCategory::OtherSymbol
        )
    })
}

/// 在给定缓存里归一化文本。
fn normalize_transcription_with(
    text: &str,
    normalization: TranscriptionNormalization,
    cache: &mut HashMap<String, String>,
    normalize: impl FnOnce(&str) -> Result<String, TextNormalizationError>,
) -> Result<String, TextNormalizationError> {
    if normalization == TranscriptionNormalization::None {
        return Ok(text.to_owned());
    }
    if let Some(normalized) = cache.get(text) {
        return Ok(normalized.clone());
    }
    let normalized = normalize(text)?;
    cache.insert(text.to_owned(), normalized.clone());
    Ok(normalized)
}

/// 空选择表示使用全部 available source。
fn selected_sources(selection: &[String], available: BTreeSet<String>) -> BTreeSet<String> {
    if selection.is_empty() {
        available
    } else {
        selection.iter().cloned().collect()
    }
}

/// 带转写的语音才参与整段 CER。
fn is_final_text_annotation(event: &AudioEvent) -> bool {
    // 只要挂了转写就算文本事件。空全文表示假设文本被整段删掉。
    event.transcription().is_some()
}

/// 合并活动区间。`event` 为空时合并全部 span，否则只合并同名事件。
fn merged_activity_ranges<'a>(
    annotations: impl Iterator<Item = &'a AudioEvent>,
    event_name: Option<&str>,
) -> Vec<TimeRange> {
    let mut ranges = annotations
        .filter(|event| event_name.is_none_or(|name| event.name() == name))
        .map(|event| event.range())
        .filter(|range| range.end_ms > range.start_ms)
        .collect::<Vec<_>>();
    ranges.sort_by_key(|range| (range.start_ms, range.end_ms));
    let mut merged: Vec<TimeRange> = Vec::new();
    for range in ranges {
        if let Some(previous) = merged.last_mut()
            && range.start_ms <= previous.end_ms
        {
            previous.end_ms = previous.end_ms.max(range.end_ms);
        } else {
            merged.push(range);
        }
    }
    merged
}

/// 收集活动事件名。语音固定记为 `speech`。
fn activity_events<'a>(annotations: impl Iterator<Item = &'a AudioEvent>) -> BTreeSet<String> {
    annotations.map(|event| event.name().to_owned()).collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// 区间检测的 TP/TN/FP/FN 毫秒计数。
struct IntervalCounts {
    reference_ms: u64,
    predicted_ms: u64,
    true_positive_ms: u64,
    true_negative_ms: u64,
    false_positive_ms: u64,
    false_negative_ms: u64,
}

/// 比较参考和预测区间，统计毫秒计数。
fn interval_counts(
    reference: &[TimeRange],
    prediction: &[TimeRange],
    duration_ms: u64,
) -> IntervalCounts {
    let reference_ms = ranges_duration(reference);
    let predicted_ms = ranges_duration(prediction);
    let true_positive_ms = intersection_duration(reference, prediction);
    let false_positive_ms = predicted_ms.saturating_sub(true_positive_ms);
    let false_negative_ms = reference_ms.saturating_sub(true_positive_ms);
    let covered_ms = true_positive_ms + false_positive_ms + false_negative_ms;
    let true_negative_ms = duration_ms.saturating_sub(covered_ms);
    IntervalCounts {
        reference_ms,
        predicted_ms,
        true_positive_ms,
        true_negative_ms,
        false_positive_ms,
        false_negative_ms,
    }
}

/// 区间总时长（毫秒）。
fn ranges_duration(ranges: &[TimeRange]) -> u64 {
    ranges
        .iter()
        .map(|range| range.end_ms.saturating_sub(range.start_ms) as u64)
        .sum()
}

/// 两组区间交集的总时长。
fn intersection_duration(left: &[TimeRange], right: &[TimeRange]) -> u64 {
    let mut left_index = 0;
    let mut right_index = 0;
    let mut duration = 0u64;
    while left_index < left.len() && right_index < right.len() {
        let start = left[left_index].start_ms.max(right[right_index].start_ms);
        let end = left[left_index].end_ms.min(right[right_index].end_ms);
        duration += end.saturating_sub(start) as u64;
        if left[left_index].end_ms <= right[right_index].end_ms {
            left_index += 1;
        } else {
            right_index += 1;
        }
    }
    duration
}

/// numerator/denominator；分母为 0 时返回 0。
fn ratio(numerator: usize, denominator: usize) -> f64 {
    if denominator == 0 {
        if numerator == 0 { 1.0 } else { 0.0 }
    } else {
        numerator as f64 / denominator as f64
    }
}

/// 两个比率的调和平均；任一为 0 则返回 0。
fn harmonic_mean(left: f64, right: f64) -> f64 {
    if left + right == 0.0 {
        0.0
    } else {
        2.0 * left * right / (left + right)
    }
}

/// TP / (TP + FP)。
fn interval_precision(true_positive_ms: u64, false_positive_ms: u64) -> f64 {
    ratio(
        true_positive_ms as usize,
        (true_positive_ms + false_positive_ms) as usize,
    )
}

/// TP / (TP + FN)。
fn interval_recall(true_positive_ms: u64, false_negative_ms: u64) -> f64 {
    ratio(
        true_positive_ms as usize,
        (true_positive_ms + false_negative_ms) as usize,
    )
}

/// TP / (TP + FP + FN)。
fn interval_iou(true_positive_ms: u64, false_positive_ms: u64, false_negative_ms: u64) -> f64 {
    ratio(
        true_positive_ms as usize,
        (true_positive_ms + false_positive_ms + false_negative_ms) as usize,
    )
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;
    use crate::speech_metrics::normalize_zh;

    #[test]
    fn caches_identical_transcription_normalization_inputs() {
        let calls = Cell::new(0);
        let mut cache = HashMap::new();
        let mut normalize = |text: &str| {
            calls.set(calls.get() + 1);
            Ok(format!("normalized:{text}"))
        };

        let first = normalize_transcription_with(
            "2024年",
            TranscriptionNormalization::ChineseTn,
            &mut cache,
            &mut normalize,
        )
        .unwrap();
        let second = normalize_transcription_with(
            "2024年",
            TranscriptionNormalization::ChineseTn,
            &mut cache,
            &mut normalize,
        )
        .unwrap();

        assert_eq!(first, "normalized:2024年");
        assert_eq!(second, first);
        assert_eq!(calls.get(), 1);
    }

    #[test]
    fn skips_fst_without_numbers_or_symbols_without_changing_cer_text() {
        for text in [
            "普通中文文本。",
            "ASR text without numbers!",
            "首尾有空白\n",
            "三十二号楼四单元",
        ] {
            assert!(!requires_chinese_tn(text));
            let expected = normalize_for_cer(&normalize_zh(text).unwrap(), true);
            assert_eq!(
                normalize_transcription_text(
                    text,
                    TranscriptionNormalization::ChineseTn,
                    ChineseTextNormalizationOptions::default(),
                ),
                Ok(expected),
            );
        }
    }

    #[test]
    fn keeps_fst_for_all_unicode_number_and_symbol_categories() {
        for text in ["2024年", "Ⅳ号", "房间①", "价格¥100", "增长50%"] {
            assert!(requires_chinese_tn(text), "{text:?} must use Chinese TN");
        }
        assert_eq!(
            normalize_transcription_text(
                "2024年",
                TranscriptionNormalization::ChineseTn,
                ChineseTextNormalizationOptions::default(),
            ),
            Ok("二零二四年".to_owned()),
        );
    }

    #[test]
    fn optional_speech_cleanups_bypass_the_plain_text_fast_path() {
        assert_eq!(
            normalize_transcription_text(
                "花儿",
                TranscriptionNormalization::ChineseTn,
                ChineseTextNormalizationOptions {
                    remove_erhua: true,
                    ..ChineseTextNormalizationOptions::default()
                },
            ),
            Ok("花".to_owned()),
        );
        assert_eq!(
            normalize_transcription_text(
                "嗯啊呃你好",
                TranscriptionNormalization::ChineseTn,
                ChineseTextNormalizationOptions {
                    remove_interjections: true,
                    ..ChineseTextNormalizationOptions::default()
                },
            ),
            Ok("你好".to_owned()),
        );
    }
}
