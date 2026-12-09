// Renders diagrams/*.mmd (mermaid) and cards/*.html to PNG with Playwright.
//   npm install mermaid@11 @fontsource/noto-sans-kr @fontsource/jetbrains-mono
//   node render.js <out dir> [name ...]        (no names = everything)
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');
(async () => {
  const out = path.resolve(process.argv[2]);
  const only = process.argv.slice(3);
  const want = (n) => !only.length || only.includes(n);
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 2400, height: 1600 }, deviceScaleFactor: 2 });
  await page.goto('file://' + path.resolve(__dirname, 'render.html'));
  await page.evaluate(async () => {
    await Promise.all([400, 500, 700].map(w => document.fonts.load(w + ' 16px "Noto Sans KR"', '가나다 abc')));
    await document.fonts.ready;
    mermaid.initialize({
      startOnLoad: false, theme: 'base', securityLevel: 'loose',
      fontFamily: '"Noto Sans KR", sans-serif',
      themeVariables: {
        fontSize: '15px', primaryColor: '#eef5fe', primaryBorderColor: '#84b9f3', primaryTextColor: '#191919',
        lineColor: '#7a828c', secondaryColor: '#f6f7f8', tertiaryColor: '#fbfbfc', clusterBkg: '#fbfbfc',
        clusterBorder: '#d5d9de', edgeLabelBackground: '#ffffff',
      },
      flowchart: { useMaxWidth: false, htmlLabels: true, nodeSpacing: 34, rankSpacing: 46, padding: 12 },
    });
  });
  const dir = path.resolve(__dirname, 'diagrams');
  for (const f of fs.readdirSync(dir).filter(f => f.endsWith('.mmd')).sort()) {
    const name = f.replace(/\.mmd$/, '');
    if (!want(name)) continue;
    const code = fs.readFileSync(path.join(dir, f), 'utf8');
    await page.evaluate(async ({ code, name }) => {
      const { svg } = await mermaid.render('g_' + name.replace(/[^a-z]/g, ''), code);
      document.getElementById('out').innerHTML = svg;
      await document.fonts.ready;
    }, { code, name });
    await page.waitForTimeout(300);
    await (await page.$('#out')).screenshot({ path: path.join(out, name + '.png') });
    console.log('diagram', name);
  }
  const cards = path.resolve(__dirname, 'cards');
  const cpage = await browser.newPage({ viewport: { width: 1400, height: 1000 }, deviceScaleFactor: 2 });
  for (const f of fs.readdirSync(cards).filter(f => f.endsWith('.html')).sort()) {
    const name = f.replace(/\.html$/, '');
    if (!want(name)) continue;
    await cpage.goto('file://' + path.join(cards, f));
    await cpage.evaluate(async () => { await document.fonts.ready; });
    await cpage.waitForTimeout(250);
    await (await cpage.$('#card')).screenshot({ path: path.join(out, name + '.png') });
    console.log('card', name);
  }
  await browser.close();
})();
