import { defineCollection, z } from 'astro:content';
import { glob } from 'astro/loaders';

const writing = defineCollection({
  loader: glob({ pattern: '**/*.md', base: './src/content/writing' }),
  schema: z.object({
    title: z.string(),
    date: z.coerce.date(),
    series: z.string().default('训练手记'),
    seriesNo: z.string().optional(),
    tags: z.array(z.string()).default([]),
    summary: z.string(),
    status: z.string().optional(),
    draft: z.boolean().default(false),
  }),
});

export const collections = { writing };
