// Opens every page at phone and desktop width. Fails on errors, empty pages, sideways scrolling and
// anything loaded from another site than ours and the one with the fonts.
//   node automation/open_pages.cjs https://deadlocksolved.pages.dev/     (or a file:// address)
const { chromium } = require('playwright')
;(async () => {
  const FONTS = ['fonts.googleapis.com', 'fonts.gstatic.com']
  const home = new URL(process.argv[2])
  const browser = await chromium.launch()
  const errors = [], elsewhere = new Set()
  let opened = 0
  for (const width of [390, 1280]) {
    const tab = await browser.newPage({ viewport: { width, height: 844 } })
    tab.on('pageerror', e => errors.push(`${width}: ${e.message}`))
    tab.on('request', r => {
      const u = new URL(r.url())
      if (!['data:', 'blob:'].includes(u.protocol) && u.host !== home.host && !FONTS.includes(u.host)) elsewhere.add(u.host)
    })
    const answer = await tab.goto(home.href, { waitUntil: 'domcontentloaded' })
    if (answer && home.protocol !== 'file:' && !answer.ok()) errors.push(`HTTP ${answer.status()}`)
    await tab.waitForTimeout(500)
    const heroes = await tab.evaluate(() =>
      [...document.querySelectorAll('a.hero')].map(a => a.getAttribute('href').slice(1)))
    if (heroes.length < 30) errors.push(`${width}: only ${heroes.length} heroes on the front page`)
    const pages = ['', ...heroes, 'brawl', ...heroes.map(h => h + '-brawl'), 'method']
    if (await tab.$('a[href="#worth-trying"]')) pages.push('worth-trying')
    for (const name of pages) {
      await tab.evaluate(h => { location.hash = h }, name)
      await tab.waitForTimeout(20)
      opened++
      const [wide, text] = await tab.evaluate(() => [
        document.documentElement.scrollWidth - innerWidth,
        document.querySelector('#view').innerText.length])
      if (wide > 0) errors.push(`${width} #${name}: ${wide} pixels too wide`)
      if (text < 200) errors.push(`${width} #${name}: nearly empty`)
    }
  }
  await browser.close()
  if (elsewhere.size) errors.push(`loads from ${[...elsewhere]}`)
  console.log(`${opened} pages opened, ${errors.length} problems`)
  errors.slice(0, 30).forEach(e => console.log(' ', e))
  process.exit(errors.length ? 1 : 0)
})().catch(e => { console.error(e); process.exit(1) })
