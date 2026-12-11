//! Rust audio, annotation, storage and speech evaluation for osc-data.

pub mod annotation;
pub mod audio;
#[cfg(feature = "db")]
pub mod audio_db;
#[cfg(feature = "metrics")]
pub mod speech_metrics;

#[cfg(feature = "python-bindings")]
mod bindings;
#[cfg(feature = "python-bindings")]
mod image;
#[cfg(feature = "python-bindings")]
mod reorder;
#[cfg(feature = "python-bindings")]
mod text;
#[cfg(feature = "python-bindings")]
mod text_stream;
