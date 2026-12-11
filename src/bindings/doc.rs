use std::sync::{Arc, RwLock};

use crate::audio::document::Audio as RustAudio;
use crate::audio::media_bindings::waveform_to_numpy;
use crate::audio::{
    AudioChannel as RustAudioChannel, AudioSource as RustAudioSource, Waveform,
    transform_loaded_audio,
};
use numpy::PyReadonlyArray2;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict};

use super::audio::{
    PyAudioInfo, PyWaveform, display_rust_waveform, py_audio_info_from_rust, py_source_from_rust,
    rust_source_from_py,
};
use super::common::{
    SharedAudio, audio_channel, audio_channel_name, format_duration_ms, format_source_field,
    poisoned, py_error, truncate,
};
use super::timeline::PyTimeline;

/// 音频来源、元信息、时间轴、标注和业务 metadata 的集合。
///
/// 构造时会完整解码音频并根据声道自动创建最终时长的 timeline。
///
/// Args:
///     source: AudioSource、路径或 URL。
///     id: 可选的文档 ID；省略时自动生成。
///
/// Raises:
///     AsrDataError: 来源无法探测。
///
/// Examples:
///     >>> from osc_data.audio import Audio, AudioSource
///     >>> source = AudioSource.from_pcm(b"\0\0" * 16000, 16000)
///     >>> audio = Audio(source, id="sample-1")
///     >>> audio.timeline("mono").duration_ms
///     1000
#[pyclass(name = "_AudioDocument", module = "osc_data._core")]
pub(super) struct PyAudio {
    inner: SharedAudio,
    metadata: Py<PyDict>,
}

impl PyAudio {
    pub(super) fn from_rust(py: Python<'_>, audio: RustAudio) -> PyResult<Self> {
        let metadata = PyDict::new(py);
        for (key, value) in &audio.metadata {
            metadata.set_item(key, pythonize::pythonize(py, value).map_err(py_error)?)?;
        }
        Ok(Self {
            inner: Arc::new(RwLock::new(audio)),
            metadata: metadata.unbind(),
        })
    }

    fn build(py: Python<'_>, source: RustAudioSource, id: Option<String>) -> PyResult<Self> {
        let audio = py
            .detach(move || match id {
                Some(id) => source.load_with_id(id),
                None => source.load(),
            })
            .map_err(py_error)?;
        Self::from_rust(py, audio)
    }

    pub(super) fn cloned_inner(&self, py: Python<'_>) -> PyResult<RustAudio> {
        let mut audio = self.inner.read().map_err(|_| poisoned("audio"))?.clone();
        audio.metadata =
            pythonize::depythonize(self.metadata.bind(py).as_any()).map_err(py_error)?;
        Ok(audio)
    }
}

/// Wrap a Rust audio document in the public Python Audio; propagate Python construction errors.
/// `audio` may contain a decoded waveform or a lazy database source.
///
/// ```python
/// from osc_data.audio import Audio, AudioSource
/// assert isinstance(AudioSource.from_pcm(b"\0\0", 8000).load(), Audio)
/// ```
pub(super) fn wrap_audio(py: Python<'_>, audio: RustAudio) -> PyResult<Py<PyAny>> {
    let document = Py::new(py, PyAudio::from_rust(py, audio)?)?;
    py.import("osc_data.audio")?
        .getattr("Audio")?
        .call_method1("_from_document", (document,))
        .map(Bound::unbind)
}

/// Snapshot a public Python Audio for storage or evaluation, including current NumPy samples.
///
/// ```python
/// from osc_data.audio import Audio
/// from osc_data.audio_db import AudioDB
/// with AudioDB.create("speech.db") as db:
///     db.insert(Audio.from_pcm(b"\0\0", 8000))
/// ```
pub(super) fn snapshot_audio(audio: &Bound<'_, PyAny>) -> PyResult<RustAudio> {
    let class = audio.py().import("osc_data.audio")?.getattr("Audio")?;
    if !audio.is_instance(&class)? {
        return Err(PyTypeError::new_err("expected an osc_data.audio.Audio"));
    }
    let document = audio.call_method0("_document_for_native")?;
    document
        .extract::<PyRef<'_, PyAudio>>()?
        .cloned_inner(audio.py())
}

/// Copy channel-first NumPy samples into the interleaved audio core, validating rate and shape.
///
/// ```python
/// import numpy as np
/// from osc_data.audio import Audio
/// assert Audio(data=np.zeros((2, 80), np.float32), sample_rate=8000).as_waveform().channels == 2
/// ```
fn interleave(data: PyReadonlyArray2<'_, f32>, sample_rate: u32) -> PyResult<Waveform> {
    let data = data.as_array();
    let channels = u16::try_from(data.nrows())
        .map_err(|_| PyValueError::new_err("too many audio channels"))?;
    let samples = data.reversed_axes().iter().copied().collect();
    Waveform::try_new_with_channels(samples, sample_rate, channels).map_err(py_error)
}

#[pymethods]
impl PyAudio {
    #[staticmethod]
    fn _from_array(
        py: Python<'_>,
        id: String,
        data: PyReadonlyArray2<'_, f32>,
        sample_rate: u32,
    ) -> PyResult<Self> {
        let waveform = interleave(data, sample_rate)?;
        let document = py
            .detach(move || RustAudio::with_embedded_waveform(id, waveform))
            .map_err(py_error)?;
        Self::from_rust(py, document)
    }

    #[staticmethod]
    fn _load_uri(
        py: Python<'_>,
        id: String,
        uri: String,
        sample_rate: Option<u32>,
        mono: Option<bool>,
    ) -> PyResult<Self> {
        let document = py
            .detach(move || {
                if sample_rate == Some(0) {
                    anyhow::bail!("sample_rate must be greater than zero");
                }
                let source = RustAudioSource::new(uri);
                let waveform = Waveform::from_source(&source)?;
                let transformed = sample_rate.is_some_and(|rate| rate != waveform.sample_rate)
                    || (mono == Some(true) && waveform.channels != 1);
                let waveform = transform_loaded_audio(waveform, sample_rate, mono)?;
                if transformed {
                    RustAudio::with_embedded_waveform(id, waveform)
                } else {
                    Ok(RustAudio::with_loaded_waveform(id, source, waveform))
                }
            })
            .map_err(py_error)?;
        Self::from_rust(py, document)
    }

    fn _loaded_array<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        let waveform = self
            .inner
            .read()
            .map_err(|_| poisoned("audio"))?
            .waveform
            .clone();
        waveform
            .map(|waveform| waveform_to_numpy(py, waveform))
            .transpose()
    }

    fn _load_array<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let waveform = py.detach(|| {
            self.inner
                .write()
                .map_err(|_| poisoned("audio"))?
                .as_waveform()
                .map_err(py_error)
        })?;
        waveform_to_numpy(py, waveform)
    }

    fn _load_transformed(
        &self,
        py: Python<'_>,
        sample_rate: Option<u32>,
        mono: Option<bool>,
    ) -> PyResult<Self> {
        let replacement = py.detach(|| {
            if sample_rate == Some(0) {
                return Err(PyValueError::new_err(
                    "sample_rate must be greater than zero",
                ));
            }
            let mut current = self.inner.write().map_err(|_| poisoned("audio"))?;
            let waveform = current.as_waveform().map_err(py_error)?;
            let waveform = transform_loaded_audio(waveform, sample_rate, mono).map_err(py_error)?;
            RustAudio::with_embedded_waveform(current.id.clone(), waveform).map_err(py_error)
        })?;
        Self::from_rust(py, replacement)
    }

    fn _set_array(
        &self,
        py: Python<'_>,
        data: PyReadonlyArray2<'_, f32>,
        sample_rate: u32,
    ) -> PyResult<()> {
        let waveform = interleave(data, sample_rate)?;
        py.detach(|| {
            let mut current = self.inner.write().map_err(|_| poisoned("audio"))?;
            if current.waveform.as_ref().is_some_and(|cached| {
                cached.sample_rate == waveform.sample_rate
                    && cached.channels == waveform.channels
                    && cached.samples == waveform.samples
            }) {
                return Ok(());
            }
            let replacement = RustAudio::with_embedded_waveform(current.id.clone(), waveform)
                .map_err(py_error)?;
            current.replace_loaded_audio(replacement).map_err(py_error)
        })
    }

    fn _replace(&self, other: &Self, same_source: bool) -> PyResult<()> {
        let replacement = other.inner.read().map_err(|_| poisoned("audio"))?.clone();
        let mut current = self.inner.write().map_err(|_| poisoned("audio"))?;
        if !same_source
            && current
                .timelines()
                .values()
                .any(|timeline| timeline.span_count() > 0)
        {
            return Err(PyValueError::new_err(
                "cannot replace the source of annotated audio",
            ));
        }
        current.replace_loaded_audio(replacement).map_err(py_error)
    }

    fn _set_id(&self, id: String) -> PyResult<()> {
        self.inner
            .write()
            .map_err(|_| poisoned("audio"))?
            .set_audio_id(id);
        Ok(())
    }

    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::from_rust(py, self.cloned_inner(py)?)
    }

    #[new]
    #[pyo3(signature = (source, id=None))]
    fn new(py: Python<'_>, source: &Bound<'_, PyAny>, id: Option<String>) -> PyResult<Self> {
        let source = rust_source_from_py(source)?;
        Self::build(py, source, id)
    }

    /// 创建文档时保存的 AudioSource。
    #[getter]
    fn source(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let audio = self.inner.read().map_err(|_| poisoned("audio"))?;
        py_source_from_rust(py, &audio.source)
    }

    /// 不含解码样本的 AudioInfo。
    #[getter]
    fn info(&self) -> PyResult<PyAudioInfo> {
        let audio = self.inner.read().map_err(|_| poisoned("audio"))?;
        Ok(py_audio_info_from_rust(&audio.info))
    }

    /// 文档唯一 ID。
    #[getter]
    fn id(&self) -> PyResult<String> {
        Ok(self.inner.read().map_err(|_| poisoned("audio"))?.id.clone())
    }

    /// 返回完整波形。
    ///
    /// Returns:
    ///     当前 Audio 的完整 Waveform。
    ///
    /// Examples:
    ///     >>> from osc_data.audio import AudioSource
    ///     >>> audio = AudioSource.from_pcm(b"\0\0" * 10, 16000).load()
    ///     >>> audio.as_waveform().frame_count
    ///     10
    fn as_waveform(&self) -> PyResult<PyWaveform> {
        let waveform = self
            .inner
            .write()
            .map_err(|_| poisoned("audio"))?
            .as_waveform()
            .map_err(py_error)?;
        Ok(PyWaveform::from_rust(waveform))
    }

    /// 在 Jupyter 中显示完整音频播放器。
    ///
    /// Args:
    ///     start_ms: 可选播放起始时间。
    ///     end_ms: 可选播放结束时间。
    ///     autoplay: 是否自动播放。
    ///
    /// Returns:
    ///     None；播放器直接发送到当前 Jupyter 输出。
    ///
    /// Raises:
    ///     ValueError: 结束时间早于起始时间。
    ///     AsrDataError: IPython 不可用。
    ///
    /// Examples:
    ///     >>> from osc_data.audio import AudioSource
    ///     >>> audio = AudioSource.from_pcm(b"\0\0" * 100, 1000).load()
    ///     >>> audio.display(end_ms=50)
    #[pyo3(signature = (start_ms=None, end_ms=None, autoplay=false))]
    fn display(
        &self,
        py: Python<'_>,
        start_ms: Option<u64>,
        end_ms: Option<u64>,
        autoplay: bool,
    ) -> PyResult<()> {
        let waveform = self
            .inner
            .write()
            .map_err(|_| poisoned("audio"))?
            .as_waveform()
            .map_err(py_error)?;
        display_rust_waveform(py, waveform, start_ms, end_ms, autoplay)
    }

    /// 查询指定声道的 timeline，不存在时返回 None。
    ///
    /// Args:
    ///     channel: ``"mono"``、``"left"``、``"right"`` 或声道索引，默认为 ``"mono"``。
    ///
    /// Returns:
    ///     对应 Timeline；不存在时为 None。
    ///
    /// Raises:
    ///     ValueError: 声道名称或索引无效。
    ///
    /// Examples:
    ///     >>> from osc_data.audio import Audio, AudioSource
    ///     >>> audio = Audio.from_source(AudioSource.from_pcm(b"\0\0" * 10, 16000))
    ///     >>> audio.timeline().duration_ms
    ///     1
    #[pyo3(signature = (channel=None))]
    fn timeline(&self, channel: Option<&Bound<'_, PyAny>>) -> PyResult<Option<PyTimeline>> {
        let channel = channel
            .map(audio_channel)
            .transpose()?
            .unwrap_or(RustAudioChannel::Mono);
        let exists = self
            .inner
            .read()
            .map_err(|_| poisoned("audio"))?
            .timeline(channel)
            .map_err(py_error)?
            .is_some();
        Ok(exists.then(|| PyTimeline {
            audio: Arc::clone(&self.inner),
            owner: None,
            channel,
        }))
    }

    #[pyo3(signature = (channel, duration_ms=None))]
    /// 取得或创建指定声道的 timeline。
    ///
    /// Args:
    ///     channel: 声道名称或索引。
    ///     duration_ms: 可选时长；必须与文档音频时长一致。
    ///
    /// Returns:
    ///     已有或新建的 Timeline。
    ///
    /// Raises:
    ///     ValueError: 时长无效或与文档不一致。
    ///
    /// Examples:
    ///     >>> from osc_data.audio import Audio, AudioSource
    ///     >>> audio = Audio.from_source(AudioSource.from_pcm(b"\0\0" * 10, 16000))
    ///     >>> audio.ensure_timeline("mono") is not None
    ///     True
    fn ensure_timeline(
        &self,
        channel: &Bound<'_, PyAny>,
        duration_ms: Option<f64>,
    ) -> PyResult<PyTimeline> {
        let channel = audio_channel(channel)?;
        let duration_ms = duration_ms
            .map(|value| {
                if !value.is_finite() || value < 0.0 || value.ceil() > usize::MAX as f64 {
                    return Err(PyValueError::new_err(
                        "duration_ms must be a finite non-negative number",
                    ));
                }
                Ok(value.ceil() as usize)
            })
            .transpose()?;
        self.inner
            .write()
            .map_err(|_| poisoned("audio"))?
            .ensure_timeline(channel, duration_ms)
            .map_err(py_error)?;
        Ok(PyTimeline {
            audio: Arc::clone(&self.inner),
            owner: None,
            channel,
        })
    }

    /// 删除指定声道的 timeline 并返回是否存在。
    ///
    /// Args:
    ///     channel: 声道名称或索引。
    ///
    /// Returns:
    ///     确实删除时为 True。
    ///
    /// Raises:
    ///     ValueError: 声道无效。
    ///
    /// Examples:
    ///     >>> from osc_data.audio import Audio, AudioSource
    ///     >>> audio = Audio.from_source(AudioSource.from_pcm(b"\0\0" * 10, 16000))
    ///     >>> audio.remove_timeline("mono")
    ///     True
    fn remove_timeline(&self, channel: &Bound<'_, PyAny>) -> PyResult<bool> {
        let channel = audio_channel(channel)?;
        Ok(self
            .inner
            .write()
            .map_err(|_| poisoned("audio"))?
            .remove_timeline(channel)
            .map_err(py_error)?
            .is_some())
    }

    /// 校验声道、时长、annotation 范围、source 和重叠约束。
    ///
    /// Raises:
    ///     AsrDataError: 文档包含无效数据。
    ///
    /// Returns:
    ///     None。
    ///
    /// Examples:
    ///     >>> from osc_data.audio import Audio, AudioSource
    ///     >>> audio = Audio.from_source(AudioSource.from_pcm(b"\0\0" * 10, 16000))
    ///     >>> audio.validate() is None
    ///     True
    fn validate(&self) -> PyResult<()> {
        self.inner
            .read()
            .map_err(|_| poisoned("audio"))?
            .validate()
            .map_err(py_error)
    }

    /// 以声道名称为键的全部 timeline。
    #[getter]
    fn timelines<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let channels = self
            .inner
            .read()
            .map_err(|_| poisoned("audio"))?
            .timelines()
            .keys()
            .copied()
            .collect::<Vec<_>>();
        let timelines = PyDict::new(py);
        for channel in channels {
            timelines.set_item(
                audio_channel_name(channel),
                Py::new(
                    py,
                    PyTimeline {
                        audio: Arc::clone(&self.inner),
                        owner: None,
                        channel,
                    },
                )?,
            )?;
        }
        Ok(timelines)
    }

    /// 可原地修改的文档级 JSON metadata。
    #[getter]
    fn metadata<'py>(&self, py: Python<'py>) -> Bound<'py, PyDict> {
        self.metadata.bind(py).clone()
    }

    fn __repr__(&self) -> PyResult<String> {
        let audio = self.inner.read().map_err(|_| poisoned("audio"))?;
        let mut fields = vec![
            format!("id={:?}", truncate(&audio.id, 40)),
            format_source_field(&audio.source),
        ];
        if let Some(duration) = audio.timeline_duration() {
            fields.push(format!(
                "duration={:?}",
                format_duration_ms(duration as f64)
            ));
        }
        let span_count = audio
            .timelines()
            .values()
            .map(|timeline| timeline.span_count())
            .sum::<usize>();
        if span_count != 0 {
            fields.push(format!("annotations={span_count}"));
        }
        Ok(format!("Audio({})", fields.join(", ")))
    }

    fn __str__(&self) -> PyResult<String> {
        let audio = self.inner.read().map_err(|_| poisoned("audio"))?;
        Ok(audio.terminal_view().to_string())
    }

    /// Jupyter 卡片。样本不在库里时先解码再画波形，失败时仍返回其余内容。
    fn _repr_html_(&self, py: Python<'_>) -> PyResult<String> {
        let inner = Arc::clone(&self.inner);
        // 库里的文档不存样本。展示前解码一次并留在文档上，波形才能画出来。
        py.detach(move || {
            let mut audio = inner.write().map_err(|_| poisoned("audio"))?;
            let _ = audio.as_waveform();
            Ok(audio.notebook_html())
        })
    }
}

/// 把本模块的 Python 类型和函数注册进 `_native`。
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyAudio>()?;
    Ok(())
}
