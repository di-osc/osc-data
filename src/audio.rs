//! Waveform input decoding, loading, normalization, and resampling.

#[cfg(feature = "python-bindings")]
use anyhow::{Result, bail};
use std::path::{Path, PathBuf};

pub(crate) mod chunk;
pub mod decode;
pub(crate) mod document;
#[cfg(feature = "python-bindings")]
pub(crate) mod media_bindings;
mod source;
pub(crate) mod stream;
pub use stream::StreamingResampler;
pub(crate) use stream::stream_output_info;
pub(crate) mod waveform;
pub use chunk::AudioChunk;
pub use document::{
    Audio, AudioChannelError, AudioStream, AudioTimelineError, AudioValidationError,
};
pub use source::{AudioChannel, AudioEncoding, AudioFormat, AudioInfo, AudioSource, StreamOptions};
pub use waveform::{AudioError, Waveform};

/// Python 加载路径上的可选重采样与转单声道。
///
/// # Errors
///
/// 声道数为 0、目标采样率为 0 或变换失败时返回错误。
#[cfg(feature = "python-bindings")]
pub(crate) fn transform_loaded_audio(
    mut waveform: Waveform,
    sample_rate: Option<u32>,
    mono: Option<bool>,
) -> Result<Waveform> {
    if waveform.channels == 0 {
        bail!("invalid channel count: 0");
    }
    if mono == Some(true) && waveform.channels != 1 {
        waveform = waveform.to_mono()?;
    }
    if let Some(sample_rate) = sample_rate {
        if sample_rate == 0 {
            bail!("sample rate must be greater than zero");
        }
        if waveform.sample_rate != sample_rate {
            waveform = waveform.resample(sample_rate)?;
        }
    }
    waveform::sanitize_samples(&mut waveform.samples);
    Ok(waveform)
}

/// 把 `file://` URL 或普通本地路径转成 [`PathBuf`]；HTTP(S) 返回 `None`。
fn local_path_from_urlish(value: &str) -> Option<PathBuf> {
    if value.starts_with("file://") {
        return reqwest::Url::parse(value).ok()?.to_file_path().ok();
    }
    if value.starts_with("http://") || value.starts_with("https://") {
        return None;
    }
    Some(Path::new(value).to_path_buf())
}

#[cfg(test)]
mod tests {
    use super::local_path_from_urlish;
    use std::path::Path;

    #[test]
    fn urlish_local_path_detection_supports_file_urls_and_plain_paths() {
        #[cfg(windows)]
        let (uri, path) = ("file:///C:/tmp/audio%20(1).wav", r"C:\tmp\audio (1).wav");
        #[cfg(not(windows))]
        let (uri, path) = ("file:///tmp/audio%20(1).wav", "/tmp/audio (1).wav");
        assert_eq!(
            local_path_from_urlish(uri).as_deref(),
            Some(Path::new(path))
        );
        assert_eq!(
            local_path_from_urlish(path).as_deref(),
            Some(Path::new(path))
        );
        assert!(local_path_from_urlish("https://example.com/audio.wav").is_none());
    }
}
