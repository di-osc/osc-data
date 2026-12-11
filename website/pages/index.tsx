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
                <LandingSubtitle>用 Python 和 Rust 处理文本、图像、音频和视频</LandingSubtitle>
                <p><code>pip install osc-data</code> <code>cargo add osc-data</code></p>
            </LandingHeader>
            <LandingGrid cols={2} blocks>
                <LandingCard title="文本" url="/docs/text" button="查看文本指南">
                    中文文本正则化、轻量清洗与流式分句。
                </LandingCard>
                <LandingCard title="图像" url="/docs/image" button="查看图像指南">
                    从文件或 URL 加载图片，调整颜色、尺寸与格式。
                </LandingCard>
                <LandingCard title="音频" url="/docs/audio" button="查看音频指南">
                    加载、转换和流式处理音频；管理时间轴标注、SQLite 数据集和转写评测。
                </LandingCard>
                <LandingCard title="视频" url="/docs/video" button="查看视频指南">
                    加载视频帧、按关键帧切分、提取并替换音轨。
                </LandingCard>
            </LandingGrid>
        </Layout>
    )
}
