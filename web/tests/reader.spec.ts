import { spawn } from 'node:child_process'
import { existsSync } from 'node:fs'
import { once } from 'node:events'
import { resolve } from 'node:path'
import { createServer } from 'node:net'
import { test, expect } from '@playwright/test'
import type { Session } from '../src/api'

const text = [
  '第一章 海雾',
  '傍晚六点，雾从岬角慢慢漫进了港湾。岸边最后一家修船铺收起了遮雨的帆布，远处的浮标在水面上若隐若现。',
  '林岚沿着长堤走向灯塔。她从口袋里取出一枚发暗的铜钥匙，打开玻璃罩，划亮了火柴。',
  '林岚点亮了渡口的灯，是为了让夜航的渔船看清回港的路。',
  '一阵风吹过，她拢起衣领，靠在栏杆边听潮声。等到第一声汽笛穿过海雾，她才合上了那本旧航海日志。',
  '第二章 来信',
  '第二天，林岚在港口找到一只藏着银怀表的信封。',
  '<img src=x onerror=alert(1)>',
].join('\n\n')

test('local reader from empty library through verified answers, cancellation, export and shutdown', async ({
  page,
}, testInfo) => {
  const local = resolve('../.venv/Scripts/python.exe')
  const python = process.env.STORYRAG_TEST_PYTHON || (existsSync(local) ? local : 'python')
  const server = spawn(python, ['-B', '-X', 'utf8', 'tests/offline_reader.py'], { windowsHide: true })
  let logs = ''
  server.stderr.on('data', (chunk) => {
    logs = (logs + chunk.toString()).slice(-2000)
  })
  const pageErrors: string[] = []
  page.on('pageerror', (error) => pageErrors.push(error.message))
  const btn = (name: string) => page.getByRole('button', { name, exact: true })
  try {
    const address = await new Promise<string>((ok, fail) => {
      let data = ''
      const timer = setTimeout(() => fail(new Error('No listening server: ' + logs)), 25000)
      server.on('error', fail)
      server.once('exit', () => {
        clearTimeout(timer)
        fail(new Error(logs))
      })
      server.stdout.on('data', (chunk) => {
        data += chunk.toString()
        const url = data.match(/http:\/\/127\.0\.0\.1:\d+\/#code=[\w-]+(?=\r?\n)/)
        if (url) {
          clearTimeout(timer)
          ok(url[0])
        }
      })
    })
    const port = Number(new URL(address).port)
    await page.goto(address)
    await expect(page.getByRole('heading', { name: '从一本书开始' })).toBeVisible()
    expect(page.url()).not.toContain('code=')
    await page.locator('.welcome').getByRole('button', { name: '导入书籍' }).click()
    await page
      .locator('input[type=file]')
      .setInputFiles({ name: '第一卷 海雾.txt', mimeType: 'text/plain', buffer: Buffer.from(text) })
    await page.getByLabel('目标书名').fill('雾港来信')
    await btn('预览变化').click()
    await expect(page.locator('.preview')).toContainText('新增 1')
    await btn('确认导入').click()
    await expect(page.locator('.book-name')).toHaveText('雾港来信')
    const draft = page.getByRole('textbox', { name: '输入问题' })
    const ask = async (question: string) => {
      await draft.fill(question)
      await btn('发送问题').click()
    }
    await expect(btn('发送问题')).toBeDisabled()
    await draft.fill('只属于第一个标签页的草稿')
    const independent = page.waitForEvent('popup')
    await btn('新建独立会话').click()
    const other = await independent
    await expect(other.getByRole('textbox', { name: '输入问题' })).toHaveValue('')
    await expect(other.locator('.history button')).toHaveCount(0)
    await expect(draft).toHaveValue('只属于第一个标签页的草稿')
    await other.close()
    await ask('林岚为什么在渡口点亮那盏灯？')
    await expect(page.locator('.answer-text')).toContainText('为夜航的渔船指路')
    await expect(page.locator('mark')).toContainText('点亮了渡口的灯')
    await expect(page.locator('.passage')).not.toContainText('第一章 海雾')
    await expect(page.locator('.passage img')).toHaveCount(0)
    await page.reload()
    await expect(page.locator('mark')).toBeVisible()
    await btn('固定到下一问').click()
    await expect(page.locator('.pins button')).toHaveCount(1)
    await ask('她想帮谁看清回港的路？')
    await expect(page.locator('.history button')).toHaveCount(2)
    await expect(page.locator('.passage mark')).toBeVisible()
    await expect(page.locator('.pins')).toHaveCount(0)
    await expect(page.locator('.toast')).toHaveCount(0)
    await page.screenshot({ path: testInfo.outputPath('reader-desktop.png') })
    await ask('等待取消')
    await btn('停止').click()
    await expect(draft).toHaveValue('等待取消')
    await expect(btn('发送问题')).toBeEnabled()
    for (const input of ['模拟超时', '模拟坏格式']) {
      await ask(input)
      await expect(page.getByRole('alert')).toContainText('模型')
      await expect(draft).toHaveValue(input)
      await expect(page.locator('.history button')).toHaveCount(2)
    }
    await ask('林岚为什么在渡口点灯？等待取消，这次刷新继续等待')
    await expect(btn('停止')).toBeVisible()
    await page.reload()
    await expect(page.locator('.history button')).toHaveCount(3)
    await expect(draft).toHaveValue('')
    await expect(page.locator('mark')).toBeVisible()
    await page.locator('.range').click()
    await btn('读到某章').click()
    await btn('使用此范围').click()
    await expect(page.locator('.history button')).toHaveCount(0)
    await ask('渡口的灯为什么亮着？')
    await expect(page.locator('.passage mark')).toBeVisible()
    await expect(page.locator('.passage')).not.toContainText('银怀表')
    await expect(page.locator('.pager .page')).toHaveText(['1'])
    await expect(btn('上一片段')).toBeDisabled()
    await expect(btn('下一片段')).toBeDisabled()
    await page.setViewportSize({ width: 390, height: 844 })
    await page.screenshot({ path: testInfo.outputPath('reader-mobile.png') })
    expect(await page.evaluate(() => document.body.scrollWidth)).toBe(390)
    await btn('查看引文 1').click()
    await expect(page.locator('.source mark')).toBeVisible()
    await page.screenshot({ path: testInfo.outputPath('reader-passage.png') })
    await btn('返回问答').click()
    await page.setViewportSize({ width: 1260, height: 820 })
    await btn('我的书架').click()
    await btn('导出本书').click()
    await btn('生成 ZIP').click()
    const downloaded = page.waitForEvent('download')
    await btn('下载 ZIP').click()
    const archive = await downloaded
    expect(archive.suggestedFilename()).toBe('雾港来信.zip')
    const file = testInfo.outputPath('round-trip.zip')
    await archive.saveAs(file)
    await btn('我的书架').click()
    await expect(btn('管理人物别名')).toBeDisabled()
    await page.getByRole('dialog').getByRole('button', { name: '导入书籍' }).click()
    await page.locator('input[type=file]').setInputFiles(file)
    await btn('预览变化').click()
    await expect(page.locator('.preview')).toContainText('整书替换 雾港来信')
    await expect(btn('确认导入')).toBeDisabled()
    await page.getByLabel('确认替换上述整本书及索引').check()
    await btn('确认导入').click()
    await expect(page.locator('.toast')).toContainText('导入完成')
    await expect(page.locator('.history button')).toHaveCount(0)
    await expect(page.locator('.range')).toContainText('全书')
    await btn('我的书架').click()
    await btn('管理人物别名').click()
    await btn('新增别名').click()
    await page.getByPlaceholder('别名').fill('小岚')
    await page.getByPlaceholder('原名').fill('林岚')
    await btn('保存别名').click()
    await expect(page.getByRole('dialog')).toHaveCount(0)
    await btn('我的书架').click()
    await btn('管理人物别名').click()
    await expect(page.getByPlaceholder('原名')).toHaveValue('林岚')
    await btn('关闭').click()
    await ask('小岚为什么点灯？')
    await expect(page.locator('.passage mark')).toContainText('渡口的灯')
    await btn('问答设置').click()
    await page.getByLabel('保留片段数').selectOption('5')
    await btn('保存设置').click()
    await expect(page.getByRole('dialog')).toHaveCount(0)
    await btn('问答设置').click()
    await expect(page.getByLabel('保留片段数')).toHaveValue('5')
    await btn('关闭').click()
    await test.step('Page through ten sources while keeping the quoted passage selected on resize', async () => {
      // Keep the real citation at position six and supply nine extra passages for layout testing.
      await page.route(
        '**/api/session',
        async (route) => {
          const response = await route.fetch()
          const session: Session = await response.json()
          const turn = session.turns.at(-1)!
          const cited = turn.evidence.find((ref) => ref.id === turn.citations[0].evidence_id)!
          turn.evidence = Array.from({ length: 10 }, (_, i) =>
            i === 5 ? cited : { ...cited, id: 'sample-' + (i + 1) },
          )
          await route.fulfill({ response, json: session })
        },
        { times: 1 },
      )
      await page.route('**/api/answers/*/evidence/sample-*', (route) => {
        const id = route.request().url().split('/').at(-1)!
        return route.fulfill({ json: { id, text: '片段正文 ' + id.slice(7), quotes: [] } })
      })
      const pages = page.locator('.pager .page:visible')
      const active = page.locator('.pager [aria-current="page"]:visible')
      const header = page.locator('.source-header')
      const fit = async () => {
        expect(await header.evaluate((el) => el.scrollWidth <= el.clientWidth)).toBeTruthy()
      }
      await page.setViewportSize({ width: 1440, height: 900 })
      await page.reload()
      await expect(pages).toHaveText(['4', '5', '6', '7', '8'])
      await expect(active).toHaveText('6')
      await expect(page.locator('.passage mark')).toBeVisible()
      await fit()
      await page.screenshot({ path: testInfo.outputPath('pager-wide.png') })
      await btn('第 8 个片段').click()
      await expect(page.locator('.passage')).toHaveText('片段正文 8')
      await btn('第 10 个片段').click()
      await expect(pages).toHaveText(['6', '7', '8', '9', '10'])
      await expect(btn('下一片段')).toBeDisabled()
      await btn('上一片段').click()
      await expect(active).toHaveText('9')
      await btn('查看引文 6').click()
      await expect(page.locator('.passage mark')).toBeVisible()
      await page.setViewportSize({ width: 1080, height: 800 })
      await expect(pages).toHaveText(['5', '6', '7'])
      await fit()
      await page.setViewportSize({ width: 320, height: 720 })
      await expect(active).toHaveText('6')
      await fit()
      await header.screenshot({ path: testInfo.outputPath('pager-small.png') })
      await page.setViewportSize({ width: 390, height: 844 })
      await expect(pages).toHaveText(['5', '6', '7'])
      await page.screenshot({ path: testInfo.outputPath('pager-mobile.png') })
      await btn('第 5 个片段').click()
      await expect(page.locator('.passage')).toHaveText('片段正文 5')
      await btn('下一片段').click()
      await expect(page.locator('.passage mark')).toBeVisible()
      await btn('返回问答').click()
      await page.setViewportSize({ width: 1920, height: 950 })
      for (const n of [4, 2, 1]) await btn(`第 ${n} 个片段`).click()
      await expect(pages).toHaveText(['1', '2', '3', '4', '5'])
      await expect(btn('上一片段')).toBeDisabled()
      await expect(page.locator('.passage')).toHaveText('片段正文 1')
    })
    await btn('退出本机服务').click()
    const done = once(server, 'exit')
    await btn('退出服务').click()
    await expect(page.getByText('服务已退出，可以关闭本页。')).toBeVisible()
    expect((await done)[0], logs).toBe(0)
    const check = createServer()
    check.listen(port, '127.0.0.1')
    await once(check, 'listening')
    check.close()
    expect(pageErrors).toEqual([])
  } catch (error) {
    console.error(logs)
    throw error
  } finally {
    if (server.exitCode === null) server.kill()
  }
})
