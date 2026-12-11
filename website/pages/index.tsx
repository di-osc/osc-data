import React from 'react'

import Layout from '../src/templates'
import {
    LandingHeader,
    LandingTitle,
    LandingSubtitle,
    LandingGrid,
    LandingCard,
} from '../src/components/landing'

export default function Home() {
    return (
        <Layout>
            <LandingHeader>
                <LandingTitle>osc-data</LandingTitle>
                <LandingSubtitle>用 Python 和 Rust 处理文本、图像、音频、视频与 ASR 数据</LandingSubtitle>
            </LandingHeader>
            <LandingGrid blocks>
                <LandingCard title="文本" url="/docs/text" button="查看文档">
                    中文文本正则化、轻量清洗与流式分句。
                </LandingCard>
                <LandingCard title="图像" url="/docs/image" button="查看文档">
                    从文件或 URL 加载图片，调整颜色、尺寸与格式。
                </LandingCard>
                <LandingCard title="音频" url="/docs/audio" button="查看文档">
                    加载和保存音频，读取波形或按块处理。
                </LandingCard>
                <LandingCard title="视频" url="/docs/video" button="查看文档">
                    加载视频帧、按关键帧切分、提取并替换音轨。
                </LandingCard>
                <LandingCard title="ASR" url="/asr" button="查看文档">
                    在同一个 Audio 上管理时间轴标注、SQLite 数据集与模型评测。
                </LandingCard>
            </LandingGrid>
        </Layout>
    )
}
