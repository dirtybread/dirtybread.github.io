# Haidass Lab Notes

基于 Astro 构建的静态个人技术博客，支持 Markdown 写作、KaTeX 数学公式、代码高亮、交互式数据组件、亮/暗主题切换、站内关键词与标签检索，以及 GitHub Pages 一键自动部署。

## 目录结构

```text
src/
├── content/writing/   # 所有博客文章（纯 Markdown，新增文章只需放一个 .md 文件）
├── layouts/           # 全站布局、导航与主题切换
├── pages/             # 首页、文章归档与搜索、文章详情、模型与数据、关于、RSS
└── styles/global.css  # 纸质浅色（研究随笔）与深色实验档案双主题样式
```

## 本地预览

```bash
npm run dev       # 启动本地开发预览（默认 http://localhost:4321）
npm run build     # 构建静态站点到 dist/
npm run preview   # 预览构建产物
```

## 新增一篇文章

在 `src/content/writing/` 下新建一个 `.md` 文件，加上顶部元信息即可：

```yaml
---
title: "文章标题"
date: 2026-12-30
series: "训练手记"
seriesNo: "02"
tags: ["标签1", "标签2"]
summary: "两句话摘要。"
---
```

## 部署到 GitHub Pages（仅在作者明确批准后执行）

仓库已内置 `.github/workflows/deploy.yml`：
1. 在 GitHub 新建仓库（如 `dirtybread.github.io` 或 `dirtybread/haidass-lab-notes`）。
2. 如为子路径仓库，在 `astro.config.mjs` 中设置 `base: '/haidass-lab-notes'`。
3. 在仓库 Settings → Pages 中将 Source 设为 **GitHub Actions**，推送 `main` 分支即自动构建上线。
