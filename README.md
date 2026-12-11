# osc-data

## 简介

`osc-data` 是一个处理文本、图像、音频和视频的 Python 库，核心处理由 Rust 实现，并提供原生 Rust 音频相关 API。使用指南、示例和 API 参考见[网页文档](https://di-osc.github.io/osc-data/)。

## 安装

Python 3.10 或更新版本：

```bash
pip install osc-data
```

Rust 项目：

```bash
cargo add osc-data
```

安装预构建的 Python wheel 不需要 Rust；从源码构建需要稳定版 Rust 工具链。

## 特点

- Python 媒体对象使用标准 NumPy 数组，无需 DocArray 或 Pillow。
- 一个 `Audio` 接口覆盖音频读写、波形、时间轴和标注；已有 SQLite v12 数据库可继续读写。

## 支持的功能

- **文本**：中文文本归一化、中英文混合文本清洗、流式分句。
- **图像**：加载与保存、格式转换、缩放、裁剪和批量处理。
- **音频**：加载与保存、流式读取、重采样和声道转换；支持时间轴标注、SQLite 存储、ModelScope 数据集，以及转写、语音活动和说话人评测。
- **视频**：解码帧、缩放与裁剪、按关键帧分段、提取或替换音轨。

采用 [MIT 许可证](LICENSE)。语音数据能力和文档站源自 [`di-osc/asr-data`](https://github.com/di-osc/asr-data)，保留其[版权声明](LICENSE-ASR)。
