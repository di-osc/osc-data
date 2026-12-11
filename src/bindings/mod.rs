//! Python 绑定：通过 `osc_data._core` 提供 ASR 原生模块。

mod annotation;
mod audio;
mod common;
mod db;
mod doc;
mod evaluation;
mod metrics;
mod timeline;

use pyo3::create_exception;
use pyo3::exceptions::PyException;
use pyo3::prelude::*;

create_exception!(_core, AsrDataError, PyException);

/// 用当前 Python 解释器注册 ASR 类型、函数和错误；初始化失败时返回 Python 异常。
///
/// ```python
/// from osc_data.audio import AudioSource
/// assert AudioSource.from_path("example.wav").kind == "path"
/// ```
#[pymodule(name = "_core")]
fn rust_ext(py: Python<'_>, module: &Bound<'_, PyModule>) -> PyResult<()> {
    crate::audio::media_bindings::register_module(module)?;
    crate::image::register_module(module)?;
    crate::reorder::register_module(module)?;
    crate::text::register_module(module)?;
    crate::text_stream::register_module(module)?;

    let error = py.get_type::<AsrDataError>();
    error.setattr("__module__", "osc_data.audio")?;
    module.add("AsrDataError", error)?;
    annotation::register(module)?;
    audio::register(module)?;
    metrics::register(module)?;
    timeline::register(module)?;
    doc::register(module)?;
    evaluation::register(module)?;
    db::register(module)
}
