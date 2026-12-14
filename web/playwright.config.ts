import { defineConfig } from '@playwright/test'
export default defineConfig({
  testDir: 'tests',
  timeout: 90000,
  expect: { timeout: 12000 },
  workers: 1,
  use: {
    channel: process.env.STORYRAG_BROWSER || 'msedge',
    headless: true,
    viewport: { width: 1440, height: 950 },
    locale: 'zh-CN',
    screenshot: 'only-on-failure',
  },
  reporter: 'line',
})
