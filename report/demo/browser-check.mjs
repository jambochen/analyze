import { chromium } from '@playwright/test'
import assert from 'node:assert/strict'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { createHash } from 'node:crypto'
const root = fileURLToPath(new URL('.', import.meta.url))
const out = resolve(root, '.impeccable/review')
await mkdir(out, { recursive: true })
const browser = await chromium.launch({ channel: 'chrome', headless: true })
const context = await browser.newContext({ viewport: { width: 1440, height: 900 }, offline: true, reducedMotion: 'reduce' })
const page = await context.newPage()
const errors = [], requests = []
page.on('pageerror', e => errors.push(e.message))
page.on('request', r => { if (/^https?:/.test(r.url())) requests.push(r.url()) })
await page.addInitScript(() => { Math.random = () => 0.123456 })
await page.goto(new URL('./dist/index.html', import.meta.url).href)
await page.evaluate(() => document.fonts.ready)
const step = () => page.locator('main').getAttribute('data-step')
const cell = label => page.locator('.summary table').first().locator('tr', { hasText: label }).locator('td').nth(1)
const fits = async () => assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth))
await fits()
assert.equal(await step(), '0')
assert.equal(await cell('平均').innerText(), '—')
await page.screenshot({ path: resolve(out, 'desktop-observed.png') })
// 焦點停在主按鈕上按空白鍵，只能前進一步。
await page.getByRole('button', { name: /重配/ }).focus()
await page.keyboard.press('Space')
assert.equal(await step(), '1')
assert.notEqual(await cell('平均').innerText(), '—')
assert.equal(await page.locator('.summary h3').first().innerText().then(t => t.startsWith('已看 1 批')), true)
assert.equal(await page.locator('.hist').count(), 0)
await page.screenshot({ path: resolve(out, 'desktop-rematched.png') })
// 第三步才查歷史相近對局的實際勝率。
await page.keyboard.press('Space')
assert.equal(await step(), '2')
assert(await page.locator('.hist').count() > 0)
assert(await page.locator('.outcome b').first().innerText().then(t => /^勝 \d+%$/.test(t)))
await page.screenshot({ path: resolve(out, 'desktop-history.png') })
await page.keyboard.press('Backspace')
assert.equal(await step(), '1')
// 退回再前進不重複計入。
await page.keyboard.press('Backspace')
assert.equal(await step(), '0')
await page.keyboard.press('Space')
assert(await page.locator('.summary h3').first().innerText().then(t => t.startsWith('已看 1 批')))
// 換目標不重置，分差不惡化的目標沒有玩家分差變大。
await page.keyboard.press('r')
assert.equal(await page.getByRole('radio', { name: /沒有人分差變大/ }).getAttribute('aria-checked'), 'true')
assert.equal(await cell('分差變大').innerText(), '0')
await page.keyboard.press('q')
// 焦點在切換鈕上按空白鍵，不能同時切換又前進。
await page.getByRole('radio', { name: /Classical/ }).focus()
await page.keyboard.press('Space')
assert.equal(await step(), '2')
assert.equal(await page.getByRole('radio', { name: /Blitz/ }).getAttribute('aria-checked'), 'true')
// 已有合計時，第一次按 3 只提示；修飾鍵不取消；其他鍵取消；連按兩次才切換。
await page.keyboard.press('3')
assert(await page.locator('.confirm').isVisible())
await page.keyboard.press('Shift')
assert(await page.locator('.confirm').isVisible())
await page.keyboard.press('x')
assert.equal(await page.locator('.confirm').count(), 0)
await page.keyboard.press('3'); await page.keyboard.press('3')
assert.equal(await page.getByRole('radio', { name: /Classical/ }).getAttribute('aria-checked'), 'true')
assert(await page.locator('.summary h3').first().innerText().then(t => t.startsWith('已看 0 批')))
await page.keyboard.press('Space')
// 主按鈕在常見視窗的第一屏，且不水平溢出。
const folds = {}
for (const [width, height] of [[1440, 900], [1366, 768], [1280, 800], [768, 1024], [390, 844]]) {
  await page.setViewportSize({ width, height })
  await page.evaluate(() => scrollTo(0, 0))
  await fits()
  folds[`${width}x${height}`] = await page.locator('.advance [data-slot="button"]').first().evaluate(e => Math.round(e.getBoundingClientRect().bottom))
  assert(folds[`${width}x${height}`] <= height)
  await page.screenshot({ path: resolve(out, `width-${width}.png`) })
}
assert.deepEqual(errors, [])
assert.deepEqual(requests, [])
const result = { html_sha256: createHash('sha256').update(await readFile(resolve(root, 'dist/index.html'))).digest('hex'), offline: true, protocol: 'file:', pageErrors: errors, networkRequests: requests, folds, checks: ['space on focused control', 'history only at step 3', 'reveal counts once', 'back keeps total', 'policy keeps total', 'cap0 no worse', 'speed confirm', 'modifier keeps confirm', 'responsive overflow', 'primary action above fold'] }
await writeFile(resolve(out, 'browser-check.json'), JSON.stringify(result, null, 2))
console.log(result)
await browser.close()
