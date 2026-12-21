/**
 * Render the real Vue component with a four-person roster. No backend or logged-in
 * browser profile is needed. Run from the repository root, see blender/office.md.
 */
const { chromium } = require('playwright')
const { mkdirSync, writeFileSync } = require('node:fs')
const { join } = require('node:path')
const assert = require('node:assert/strict')

const out = 'artifacts/office-browser'
const movie = process.argv.includes('--frames')
const channel = process.env.OFFICE_BROWSER || 'msedge'

function waitFrames(page, count) {
  return page.evaluate(n => new Promise(resolve => {
    const tick = () => --n ? requestAnimationFrame(tick) : resolve()
    requestAnimationFrame(tick)
  }), count)
}

async function orbit(page, width, height, side) {
  await page.mouse.move(width / 2, height / 2)
  await page.mouse.down()
  // Sample actual WebGL frames at known input positions, independent of GPU speed.
  for (let i = 0; i < 96; i++) {
    const amount = Math.sin(Math.PI * i / 95) ** 2
    await page.mouse.move(width / 2 + (side ? -109 : 109) * amount, height / 2 + 13 * amount)
    const jpeg = await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => {
      resolve(document.querySelector('.roundtable-scene canvas').toDataURL('image/jpeg', .95))
    })))
    const id = String(i + 96 * side).padStart(3, '0')
    writeFileSync(join(out, 'frame' + id + '.jpg'), Buffer.from(jpeg.split(',')[1], 'base64'))
  }
  await page.mouse.up()
}

async function capture(browser, url, mode) {
  const mobile = mode === 'mobile'
  const width = mobile ? 390 : mode === 'movie' ? 960 : 1440
  const height = mobile ? 844 : mode === 'movie' ? 720 : 1080
  const page = await browser.newPage({
    viewport: {width, height}, deviceScaleFactor: mobile ? 2 : 1,
    isMobile: mobile, hasTouch: mobile, reducedMotion: 'reduce',
  })
  const errors = []
  const files = []
  page.on('console', message => {
    if (message.type() === 'error' || /GL_INVALID|GL_OUT_OF_MEMORY|Shader Error|WebGL: INVALID|使用备用/.test(message.text())) {
      errors.push(message.text())
    }
  })
  page.on('pageerror', error => errors.push(error.message))
  page.on('requestfailed', request => errors.push(request.url()))
  page.on('response', response => {
    if (!response.ok() && response.status() !== 304) errors.push(response.url())
    if (/\/(office|surfaces)\//.test(response.url())) files.push(response.url().split('/').pop())
  })
  async function photo(name) {
    await waitFrames(page, 2)
    await page.screenshot({path: join(out, name + '.jpg'), quality:94})
  }
  async function drag(dx) {
    await page.mouse.move(width / 2, height / 2)
    await page.mouse.down()
    await page.mouse.move(width / 2 + dx, height / 2)
    await page.mouse.up()
    await waitFrames(page, 36)
  }
  await page.goto(url + 'scripts/office-preview.html?clean')
  await page.waitForSelector('body[data-ready=true]', {state:'attached', timeout:90000})
  assert.equal(await page.locator('.is-2d-fallback').count(), 0)
  assert.equal(await page.locator('.roundtable-connectors').isVisible(), false)
  const size = mobile ? 512 : 1024
  const suffix = mobile ? '-small.webp' : '.webp'
  const dayFiles = ['cloth.webp','rug.webp','campus.webp','chair.glb','shell.glb',
    'oak-' + size + '.webp','oak-detail-' + size + '.webp',
    'day' + suffix, 'day-views.webp','day-probe.webp']
  assert.deepEqual([...files].sort(), dayFiles.sort())
  if (mode === 'movie') {
    await waitFrames(page, 4)
    await orbit(page, width, height, 0)
  } else if (mobile) {
    await photo('mobile')
  } else {
    await photo('day')
    await drag(135)
    await photo('left')
    await drag(-270)
    await photo('right')
    await drag(135)
  }
  assert.equal(files.length, 10, 'Orbit requested additional assets')
  await page.evaluate(() => document.getElementById('theme').click())
  await page.waitForFunction(() => performance.getEntriesByType('resource')
    .filter(entry => entry.name.includes('/office/night')).length >= 3)
  await waitFrames(page, 5)
  if (mode === 'movie') await orbit(page, width, height, 1)
  else await photo(mobile ? 'mobile-night' : 'night')
  assert.deepEqual(files.slice(10).sort(), ['night' + suffix,'night-views.webp','night-probe.webp'].sort())
  assert.deepEqual(errors, [])
  if (mode === 'mobile') {
    // Exercise the same event as an OS reclaiming the GPU context. The
    // fallback must leave no stale WebGL canvas or second loading screen.
    const lost = await page.locator('canvas.roundtable-canvas').evaluate(canvas => {
      const extension = canvas.getContext('webgl2').getExtension('WEBGL_lose_context')
      if (!extension) return false
      extension.loseContext()
      return true
    })
    assert.ok(lost, 'Browser lacks WEBGL_lose_context')
    await page.locator('.roundtable-scene.is-2d-fallback').waitFor({state:'attached'})
    assert.equal(await page.locator('canvas.roundtable-canvas').count(), 0)
    assert.equal(await page.locator('body').getAttribute('data-ready'), 'true')
    assert.deepEqual(errors, [])
  }
  await page.close()
  console.log(mode, 'passed')
}

async function main() {
  const { createServer } = await import('vite')
  mkdirSync(out, {recursive:true})
  const server = await createServer({server:{host:'127.0.0.1',port:5197,hmr:false}})
  let browser
  try {
    await server.listen()
    browser = await chromium.launch({channel, headless:true})
    for (const mode of movie ? ['desktop','mobile','movie'] : ['desktop','mobile']) {
      await capture(browser, server.resolvedUrls.local[0], mode)
    }
  } finally {
    await browser?.close()
    await server.close()
  }
}

main().catch(error => {
  console.error(error)
  process.exitCode = 1
})
