import { defineConfig } from 'astro/config';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';

// 部署到 GitHub Pages 时：
// 1. 如果是用户主页仓库 dirtybread.github.io，保持 base: '/'
// 2. 如果是项目子路径仓库 dirtybread/haidass-lab-notes，设置 base: '/haidass-lab-notes'
export default defineConfig({
  site: process.env.SITE_URL || 'https://dirtybread.github.io',
  base: process.env.BASE_PATH || '/',
  markdown: {
    remarkPlugins: [remarkMath],
    rehypePlugins: [rehypeKatex],
    shikiConfig: {
      themes: {
        light: 'github-light',
        dark: 'github-dark-dimmed',
      },
      wrap: true,
    },
  },
});
