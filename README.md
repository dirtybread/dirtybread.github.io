# Haidass Lab Notes

个人大模型训练与数据工程技术博客，在线地址：**https://dirtybread.github.io/**

基于 Astro 构建，支持 Markdown 写作、KaTeX 数学公式、双主题代码高亮、亮/暗主题切换、站内关键词与标签检索、RSS 订阅，以及 GitHub Pages 自动化构建与 PR 质检。

## 目录结构

```text
src/
├── content/writing/   # 博客文章（纯 Markdown，新增文章只需放一个 .md 文件）
├── layouts/           # 全站布局、导航与主题切换
├── pages/             # 首页、文章归档与搜索、文章详情、模型与数据、关于、RSS
└── styles/global.css  # 纸质浅色与实验暗色双主题样式
```

## 云端 / 手机 PR 发布流（推荐）

1. 在新分支（如 `draft/02-new-post`）下往 `src/content/writing/` 写入 `.md` 文章并提交 **Pull Request** 到 `main`。
2. `.github/workflows/pr-check.yml` 会自动运行：
   - `npm ci && npm run build` 校验构建与排版；
   - 自动扫描隐私红线（拦截内网 IP、`/mnt/` 私有路径、本地盘符路径与未渲染的字面 `**`）。
3. 审阅通过后点击 **Merge**，`.github/workflows/deploy.yml` 约 30 秒自动构建并发布到 https://dirtybread.github.io/。

## 本地预览

```bash
npm ci
npm run dev       # 本地开发预览（默认 http://localhost:4321）
npm run build     # 构建静态站点到 dist/
npm run preview   # 预览构建产物
```
