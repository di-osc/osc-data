# osc-data 文档站

Next.js 将 `docs/` 中的 MDX 生成静态页面；Pagefind 从导出的页面构建搜索索引，
不需要服务端。首页链接到文本、图像、音频和视频。音频指南同时涵盖流式读取、
时间轴标注、SQLite 数据集和评测，并提供 Python 和 Rust API 参考。

## 本地开发

使用 Node.js 24：

```sh
cd website
npm ci
npm run dev
npm test -- --runInBand
```

开发服务器默认位于 `http://localhost:3000/`。Pagefind 索引只在静态构建后生成；
使用 `npm run preview:search` 构建并预览带搜索索引的站点。

## GitHub Pages

```sh
cd website
npm ci
export NEXT_PUBLIC_BASE_PATH=/osc-data
export SITE_URL=https://di-osc.github.io
npm run build
npm run test:export
```

将 **`website/out/`** 作为 Pages artifact 上传，部署到
<https://di-osc.github.io/osc-data/>。不要再嵌套一个 `osc-data` 目录；Pages 已提供
该挂载路径。`SITE_URL` 只填站点 origin，项目路径由 `NEXT_PUBLIC_BASE_PATH` 提供。
构建包含 `_next/`、Pagefind 索引、sitemap、manifest 和 `.nojekyll`。
`test:export` 使用相同环境变量检查所有导出页面、内部链接、静态资源和真实搜索结果。

发布流程只允许版本号最高的 `vX.Y.Z` 标签部署到这个地址。手动重试历史标签时，
仍可补发 PyPI 和 crates.io 产物，但不会回退线上文档。
