# osc-data

多模态数据表示与处理库，提供 Python 友好的 API 和 Rust 实现的高性能核心。

[![Python Version](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![Rust](https://img.shields.io/badge/rust-2024-orange?logo=rust)](https://www.rust-lang.org/)

[完整文档](https://di-osc.github.io/osc-data/)

## 简介

`osc-data` 是一个用于多模态数据处理（文本、图像、音频、视频）的 Python 库，核心计算模块使用 Rust 实现以提供高性能。

## 特性

- **文本处理**：文本正则化（TN）、去 emoji、全角转半角、流式句子分割，支持中英文混合文本
- **图像处理**：加载、保存、格式转换、缩放、裁剪，支持 PNG/JPEG/WebP/BMP/GIF/TIFF
- **音频处理**：音频加载、特征提取（分贝计算等）
- **语音数据与评测**：流式读取和重采样、分声道时间轴、标注、SQLite、ModelScope 数据集，以及转写、活动和说话人评测
- **视频处理**：视频加载、帧提取、关键帧分割、音频提取与合并、保存；支持 MP4/MOV 等 FFmpeg 可解封装格式
- **音视频同步**：音频时长自动调整（循环/静音填充）、音频截断警告
- **高性能**：核心算法使用 Rust + PyO3 实现，Python 媒体对象使用 Pydantic 和 NumPy

## 安装

### 环境要求

- Python >= 3.10
- 从源码安装需要当前稳定版 Rust；安装预构建 wheel 不需要 Rust。

### 使用 pip 安装

```bash
# 从 PyPI 安装 
pip install osc-data --upgrade

# 从 Git 仓库直接安装
pip install git+https://github.com/di-osc/osc-data.git

# 安装指定版本（示例）
pip install "osc-data>=0.4.0"
```

### 从源码安装

```bash
# 克隆仓库
git clone https://github.com/di-osc/osc-data.git
cd osc-data

# 使用 uv 安装 (推荐)
uv sync

# 或使用 pip + maturin 构建
pip install maturin
maturin develop --release

# 或以可编辑模式安装
pip install -e .
```

## 快速开始

### 图像处理

```python
from osc_data.image import Image

# 从本地或 URL 加载图片
img = Image(uri="./photo.jpg").load()
# img = Image(uri="https://example.com/image.png").load()

# 查看图片信息
print(f"尺寸: {img.width}x{img.height}, 色彩模式: {img.color_mode}")
print(f"源格式: {img.source_format}")  # png, jpeg 等

# 格式转换
rgb_img = img.to_rgb()

# 缩放 (使用 Lanczos3 高质量算法)
small_img = img.resize(256, 256)

# 裁剪
cropped = img.crop(100, 100, 200, 200)

# 保存 (使用 file_format 指定输出格式)
img.save("output.png")
img.save("output.jpg", file_format="jpeg", quality=95)

# 批量处理（传入已加载的 Image 实例列表）
# images = [img_a, img_b, img_c]
# resized_batch = Image.batch_resize_images(images, 256, 256)
```

### 文本处理

```python
from osc_data.text import TextNormalizer, TextCleaner

# 文本正则化（TN）：数字、日期、货币等转为口语化表达
normalizer = TextNormalizer()
result = normalizer.normalize("我有100元")
print(result)  # "我有一百元"

# 可选参数
normalizer = TextNormalizer(
    remove_erhua=True,   # 去除儿化音
    remove_emoji=True,   # 去除 emoji
    to_half_width=True,  # 全角转半角
)

# 轻量文本清洗（不做 TN）
cleaner = TextCleaner(remove_emoji=True, to_half_width=True)
result = cleaner.clean("Ｈｅｌｌｏ！😀你好")
print(result)  # "Hello!你好"
```

### 文本流处理

```python
from osc_data.text_stream import TextStreamSentencizer

sentencizer = TextStreamSentencizer()

# 流式处理文本
streaming_text = "你好！这是第一句话。这是第二句话。"

sentences = []
for char in streaming_text:
    sentences.extend(sentencizer.push(char))

# 输出剩余内容
sentences.extend(sentencizer.flush())

print(sentences)
# ['你好！', '这是第一句话。', '这是第二句话。']
```

### 视频处理

```python
from osc_data.video import Video
from osc_data.audio import Audio

# 加载视频（或使用示例视频）
video = Video(uri="./video.mp4").load()
# video = Video().load_example()  # 加载内置示例视频

print(f"分辨率: {video.width}x{video.height}, FPS: {video.fps}, 时长: {video.duration}s")

# 按关键帧分割
segments = video.split_by_key_frames(min_split_duration_s=5)

# 提取音频
audio = video.extract_audio()

# 合并音频（自动调整音频时长匹配视频）
# 指定 output_path 时会把已含音视频的完整文件复制到目标路径（保留音轨）；
# 勿用仅含帧数据的 merged.save() 代替导出，否则输出的文件没有音轨。
new_audio = Audio(uri="./music.mp3").load()
merged = video.merge_audio(new_audio, "output.mp4", audio_mode="loop")
# audio_mode: "loop" 循环填充, "silence" 静音填充

# 移除音频
no_audio = video.remove_audio("silent.mp4")

# 静态方法合并视频和音频
combined = Video.combine_video_audio(video, new_audio, "final.mp4")

# 在 Jupyter 中显示视频
video.display()

# 根据宽高比计算最佳尺寸
best_w, best_h = video.get_best_size((9, 16))
print(f"9:16 最佳尺寸: {best_w}x{best_h}")

# 保存视频（仅编码内存中的视频帧，不含音轨；目标路径已存在时会覆盖）
video.save("output.mp4", format="mp4", codec="h264")
```

### 音频处理

```python
import numpy as np

from osc_data._core import audio as core_audio
from osc_data.audio import Audio

# 使用随包提供的音频；自己的文件可用 Audio(uri="./audio.wav").load()
audio = Audio().load_example()

print(f"采样率: {audio.sample_rate} Hz, 时长: {audio.duration_s:.2f} s")

# 按声道计算整段音频的能量分贝，每声道一行
frames = np.atleast_2d(np.asarray(audio.data, dtype=np.float64))
print(core_audio.compute_decibel(frames))
```

### 语音标注、存储与评测

```python
from tempfile import TemporaryDirectory
from pathlib import Path

from osc_data.annotation import Speech, Transcription
from osc_data.audio import Audio, AudioSource
from osc_data.audio_db import AudioDB
from osc_data.speech_metrics import evaluate_dataset

source = AudioSource.from_pcm(b"\0\0" * 800, sample_rate=8000)
audio = Audio.from_source(source, id="demo")
timeline = audio.timeline("mono")
timeline.annotate(0, 100, Speech(transcription=Transcription("你好")))
timeline.annotate(
    0, 100, Speech(transcription=Transcription("你好")),
    is_reference=False, source="model",
)

with TemporaryDirectory() as directory:
    path = Path(directory) / "speech.db"
    db = AudioDB.create(path)
    db.insert(audio)
    restored = AudioDB.open(path, read_only=True)["demo"]
    print(evaluate_dataset([restored], transcription="model", normalize=False))

stream = source.stream(chunk_size_ms=20, sample_rate=16000)
for chunk in stream:
    print(chunk.as_waveform().frame_count)
assert stream.to_audio().sample_rate == 16000
```

从 `asr-data` 迁移时，将原来的 `Audio(source, id=...)` 改为
`Audio.from_source(source, id=...)`，媒体场景继续使用 `Audio(uri=...).load()`。
`Audio`、音源、波形和流从 `osc_data.audio` 导入，标注和时间轴从
`osc_data.annotation` 导入，SQLite 与数据集从 `osc_data.audio_db` 导入，评测与
中文归一化从 `osc_data.speech_metrics` 导入。旧版 v12 SQLite 库可直接打开，不需要转换。
`Audio.data` 保留 NumPy 的单声道 `(samples,)` 和多声道 `(channels, samples)` 布局。
需要在 Notebook 播放音频时可安装 `osc-data[notebook]`。

### Rust

```bash
cargo add osc-data
```

```rust
use osc_data::annotation::Speech;
use osc_data::audio::{AudioChannel, AudioSource};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let source = AudioSource::from_pcm_s16le(vec![0; 1600], 8_000, 1);
    let mut audio = source.load()?;
    let timeline = audio.timeline_mut(AudioChannel::Mono)?.unwrap();
    timeline.annotate(0, 100, Speech::new())?;
    Ok(())
}
```

默认启用 SQLite、评测和 ModelScope 数据集；只需要音频和时间轴时可关闭默认 features。

## API 文档

`Audio`、`Image` 和 `Video` 接受字符串或 `pathlib.Path` 作为 `uri`，
加载后的 `data` 是标准 `numpy.ndarray`。这些类不再支持 DocArray 的
`DocList` 和 Protobuf 接口；批量处理可使用 Python 列表，复制媒体对象可用
`model_copy(deep=True)`。语音波形、标注和元数据需要一起持久化时，使用 `AudioDB`。

### Image 类

| 属性/方法 | 说明 |
|-----------|------|
| `uri` | 图片路径或 URL |
| `color_mode` | 色彩模式 (RGB/RGBA/L) |
| `source_format` | 源文件格式 (png/jpeg/webp) |
| `width`, `height` | 图片尺寸 |
| `load()` | 从本地路径或 URL 加载图片 |
| `save(path, file_format, quality)` | 保存图片到本地 |
| `to_rgb()` | 转换为 RGB 格式 |
| `resize(width, height)` | 缩放图片 (Lanczos3) |
| `crop(x, y, width, height)` | 裁剪图片 |
| `to_bytes(file_format, quality)` | 转换为字节 |
| `from_bytes(data)` | 从字节创建图片 |
| `batch_resize_images(images, width, height)` | 批量缩放 |
| `display()` | 显示图片 (Jupyter) |

### TextNormalizer 类

| 属性/方法 | 说明 |
|-----------|------|
| `remove_erhua` | 是否去除儿化音，默认 False |
| `remove_emoji` | 是否去除 emoji，默认 False |
| `to_half_width` | 是否全角转半角，默认 False |
| `normalize(text)` | 执行文本正则化（TN），返回口语化文本 |

### TextCleaner 类

| 属性/方法 | 说明 |
|-----------|------|
| `remove_emoji` | 是否去除 emoji，默认 False |
| `to_half_width` | 是否全角转半角，默认 False |
| `clean(text)` | 执行文本清洗，返回清洗后文本 |

### TextStreamSentencizer 类

| 方法 | 说明 |
|------|------|
| `push(char)` | 推入单个字符，返回已完成的句子列表 |
| `flush()` | 清空缓冲区，返回剩余内容 |
| `reset()` | 重置状态 |

### Audio 类

| 属性/方法 | 说明 |
|-----------|------|
| `uri` | 音频路径或 URL |
| `sample_rate` | 采样率（Hz） |
| `data` | `float32` 波形数组；单声道为 `(samples,)`，多声道为 `(channels, samples)` |
| `load(sample_rate, mono)` | 加载；可指定目标采样率与是否单声道 |
| `duration_s` / `duration_ms` | 时长（秒 / 毫秒） |
| `save(path, format)` | 经 PyAV 编码保存；支持 MP3、WAV、FLAC、OGG 等 |

### Video 类

| 属性/方法 | 说明 |
|-----------|------|
| `uri` | 视频路径或 URL |
| `width`, `height` | 视频分辨率 |
| `fps` | 帧率 |
| `duration` | 时长（秒） |
| `has_audio` | 是否有音轨 |
| `load()` | 从本地路径或 URL 加载视频（仅解码视频帧至内存） |
| `load_example()` | 加载内置示例视频 |
| `save(path, format, codec)` | 保存视频（仅视频帧；路径存在则覆盖） |
| `display()` | 显示视频 (Jupyter) |
| `split_by_key_frames(min_split_duration_s)` | 按关键帧分割 |
| `extract_audio()` | 提取音频 |
| `merge_audio(audio, output_path, audio_mode)` | 合并音频；写盘时复制完整封装以保留音轨 |
| `get_best_size(ratio)` | 根据宽高比计算最佳尺寸 |
| `remove_audio(output_path)` | 移除音频 |
| `combine_video_audio(video, audio, output_path)` | 静态方法：合并视频和音频 |

**音频时长处理**：
- `audio_mode="loop"`：循环播放音频填充（默认）
- `audio_mode="silence"`：静音填充
- 音频长于视频时自动截断并发出警告

## 项目结构

```
osc-data/
├── osc_data/           # Python 模块
│   ├── __init__.py
│   ├── image.py        # 图像处理
│   ├── video.py        # 视频处理
│   ├── audio.py        # 音频处理
│   ├── annotation.py   # 标注与时间轴
│   ├── audio_db.py     # SQLite 与数据集
│   ├── speech_metrics.py # 语音评测
│   ├── text.py         # 文本处理
│   ├── text_stream.py  # 流式文本分割
│   └── assets/         # 示例资源
│       ├── image/      # 示例图片
│       ├── audio/      # 示例音频
│       ├── video/      # 示例视频
│       └── text/       # 示例文本
├── src/                # Rust 核心模块
│   ├── lib.rs          # 模块入口
│   ├── image.rs        # 图像处理核心
│   ├── audio.rs        # 音频处理核心
│   ├── audio/          # 解码、波形、流和文档模型
│   ├── annotation/     # 标注与时间轴
│   ├── audio_db/       # SQLite 与数据集
│   ├── speech_metrics/ # 归一化与语音评测
│   ├── text.rs         # 文本处理核心
│   ├── text_stream.rs  # 流式文本分割核心
│   └── reorder.rs      # 重排序等辅助逻辑
├── tests/              # 测试文件
│   ├── test_image.py
│   ├── test_sentencizer.py
│   └── ...
├── Cargo.toml          # Rust 配置
├── pyproject.toml      # Python 配置
├── website/            # Next.js 文档与 Pagefind 搜索
└── README.md           # 本文件
```

## 开发

### 构建 Rust 扩展

```bash
maturin develop        # 开发模式 (快速编译)
maturin develop --release  # 发布模式 (优化)
```

### 运行测试

```bash
# 运行所有测试
pytest

# 运行特定模块测试
pytest tests/test_image.py -v
pytest tests/test_video.py -v
pytest tests/test_sentencizer.py -v
```

### 代码风格

```bash
# Python 代码格式化
ruff format osc_data/ tests/

# Rust 代码格式化
cargo fmt
```

### 发布

PR 会验证 Rust、Python 和文档站。发布前先把 `Cargo.toml`、`Cargo.lock`
和 `pyproject.toml` 的版本对齐；推送 `vX.Y.Z` 后，同一份源码会生成并验证
跨平台 wheels、sdist、Rust crate 和静态文档，再发布到 PyPI、crates.io 和
[GitHub Pages](https://di-osc.github.io/osc-data/)。

首发前，仓库需配置 `PYPI_API_TOKEN` 和具有 `osc-data` 发布权限的
`CARGO_REGISTRY_TOKEN`，并将 Settings → Pages 的 Source 设为 GitHub Actions，
在 `github-pages` 环境允许 `v*.*.*` tag 部署。
可以先在本地运行 `cargo package --locked` 检查 Rust 发布包。若单个平台发布失败，
可以在 Actions 重跑失败任务；PyPI 和 crates.io 会跳过已上传的同版本产物。

## 依赖

### Python 依赖
- `kaldifst` >= 1.7.14: FST / 文本相关依赖
- `pydantic` >= 2.11.7: 数据验证
- `numpy`: 数组操作
- `requests`: HTTP 请求
- `av` >= 10.0.0: 视频编解码、音视频封装及部分音频输出格式；视频帧缩放由 Rust 实现
- `wasabi` >= 1.1.0: 格式化日志输出

### Rust 依赖
- `pyo3` 0.27: Python 绑定
- `numpy`: NumPy 数组操作
- `ndarray`: Rust 多维数组
- `symphonia` / `rubato`: 音频解码和重采样
- `rusqlite` / `rustfst` / `modelhub`: SQLite、中文归一化和 ModelScope
- `image` >= 0.25.0: 图像处理
- `regex`: 正则表达式

## 作者

- **wangmengdi** - 790990241@qq.com

## License

本项目采用 [MIT License](LICENSE)。语音数据功能和文档站移植自
[`di-osc/asr-data` v0.2.0](https://github.com/di-osc/asr-data/releases/tag/v0.2.0)；
保留其 [MIT 版权声明](LICENSE-ASR)。中文归一化资源来源见
[资源说明](osc_data/assets/text/speech/README.md)。
