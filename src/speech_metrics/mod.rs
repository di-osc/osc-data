//! 文本归一化和 CER 计算。

mod cer;
#[cfg(feature = "db")]
pub(crate) mod dataset;
mod normalization;
pub use cer::{CerStats, compute_cer, normalize_for_cer};
#[cfg(feature = "db")]
pub use dataset::{
    DatasetActivityEvaluation, DatasetActivityEventEvaluation, DatasetEvalError, DatasetEvaluation,
    DatasetEvaluator, DatasetSpeakerEvaluation, DatasetTranscriptionEvaluation, evaluate_dataset,
};
pub(crate) use normalization::normalize_zh_without_tn;
pub use normalization::{
    ChineseTextNormalizationOptions, TextNormalizationError, normalize_zh,
    normalize_zh_with_options,
};
