// 화면을 만든다: node build.mjs [--watch]
// 1) entries, 시계, styles를 묶어 해시 이름으로 app/static/assets에 둔다. 2) pages를 HTML로 미리 그려 app/static에 둔다. 3) 소스와 결과의 해시를 stamp.json에 적는다.
// 결과는 저장소에 넣는다. 그래서 Python만 있으면 서비스가 켜지고, 소스만 고치고 빌드를 잊으면 tests/app/test_built.py가 잡는다.
import { createHash } from 'node:crypto';
import { readdirSync, readFileSync, rmSync, statSync, watch, writeFileSync } from 'node:fs';
import { dirname, join, relative, sep } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

process.env.NODE_ENV = 'production';
const { build } = await import('vite'), { default: react } = await import('@vitejs/plugin-react'), { createElement } = await import('react'), { renderToStaticMarkup, renderToString } = await import('react-dom/server');

const WEB = dirname(fileURLToPath(import.meta.url)), OUT = join(WEB, '../app/static'), DRAFT = join(WEB, '.build'), MOVE = 'src/entries/move.js', CLOCK = 'src/clock/stage.js';
const TARGET = ['chrome100', 'safari15.4'];   // 이보다 새 문법은 쓰지 않는다. 휴대폰을 바꾸지 않은 사람도 본다
const GROUPS = [{ name: 'react', test: /node_modules|rolldown.runtime/ }, { name: 'go', test: /parts[\\/]go\.js|preload-helper/ }, { name: 'parts', test: /src[\\/]parts/ }];   // 여러 화면이 함께 쓰는 것을 나눈다. go는 React 없이 나가는 화면도 받으므로 따로 둔다
const shared = { configFile: false, root: WEB, base: '/static/', plugins: [react()], logLevel: 'warn', mode: 'production' };
const files = dir => readdirSync(dir).sort().flatMap(name => { const path = join(dir, name); return statSync(path).isDirectory() ? files(path) : [path]; });
const text = path => readFileSync(path, 'utf8').replaceAll('\r', '');

const late = href => `<link rel="stylesheet" href="${href}" media="print" onload="this.media='all'">`;   // 글꼴은 나중에 읽는다. 먼저 읽으면 느린 회선에서 글꼴이 스크립트보다 앞서 길을 막는다

function html({ title, about, secret, room, clock, first }, { body, start, styles, fonts, preload, scripts }) {
  return `<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="theme-color" content="#000000">${secret ? '<meta name="referrer" content="no-referrer">' : ''}<title>${title} | 핀세이프</title>${about ? `<meta name="description" content="${about}">` : ''}
${styles.map(href => `<link rel="stylesheet" href="${href}">`).join('')}${late(fonts)}${room ? late('https://fonts.googleapis.com/css2?family=Noto+Serif+KR:wght@300;400&display=swap') : ''}<link rel="icon" href="/static/icon.svg">${first ? `<link rel="preload" href="${first}" as="fetch" crossorigin>` : ''}${preload.map(href => `<link rel="modulepreload" href="${href}">`).join('')}
</head>
<body${room ? ' class="room"' : ''}>
${clock ? `<div class="stage${clock === 'gate' ? ' dim' : ''}" id="stage"></div>\n` : ''}<div id="root"${start ? ` data-start="${start}"` : ''}>${body}</div>
${scripts.join('\n')}
</body>
</html>
`;
}

async function make() {
  const entries = readdirSync(join(WEB, 'src/entries')).map(name => `src/entries/${name}`), styles = readdirSync(join(WEB, 'src/styles')).map(name => `src/styles/${name}`);
  const { pages } = await draft(), received = new Set(Object.values(pages).map(page => `src/entries/${page.script}`));
  await build({ ...shared, build: { outDir: OUT, emptyOutDir: true, assetsInlineLimit: 0, target: TARGET, cssMinify: false, manifest: 'manifest.json', modulePreload: false, reportCompressedSize: false, rolldownOptions: { input: [...entries.filter(path => received.has(path)), MOVE, ...styles], preserveEntrySignatures: 'allow-extension', output: { codeSplitting: { groups: GROUPS } } } } });
  const list = join(OUT, 'manifest.json'), manifest = JSON.parse(readFileSync(list, 'utf8')), url = key => '/static/' + manifest[key].file;
  rmSync(list);
  // 스크립트가 부르는 조각을 HTML에 적어 두면, 하나를 받아 읽고서야 다음을 아는 일이 없다
  const needs = key => (manifest[key].imports ?? []).flatMap(next => [next, ...needs(next)]);

  for (const [name, { Page, live, script, inline, styles, ...about }] of Object.entries(pages)) {
    const key = script && `src/entries/${script}`, scripts = [], load = [...(key ? needs(key) : []), ...(about.clock ? [...(key ? [key] : []), ...needs(MOVE), CLOCK, ...needs(CLOCK)] : [])];
    if (inline) scripts.push(`<script type="module">\n${text(join(WEB, 'src/entries', inline))}</script>`);
    if (about.clock ?? key) scripts.push(`<script type="module" src="${url(about.clock ? MOVE : key)}"></script>`);   // 시계가 있는 화면은 move.js가 열고, 화면의 스크립트를 부른다
    writeFileSync(join(OUT, `${name}.html`), html(about, {
      body: (live ? renderToString : renderToStaticMarkup)(createElement(Page)), scripts,
      styles: styles.map(css => url(`src/styles/${css}.css`)), fonts: url('src/styles/fonts.css'), preload: [...new Set(load.map(url))], start: about.clock && key && url(key),
    }));
  }
  stamp();
}

/** 화면을 Node에서 그릴 수 있게 잠깐 묶어 불러온다. */
async function draft() {
  await build({ ...shared, publicDir: false, build: { ssr: 'src/pages/index.js', outDir: DRAFT, emptyOutDir: true } });
  try { return await import(pathToFileURL(join(DRAFT, 'index.js')) + '?' + Date.now()); } finally { rmSync(DRAFT, { recursive: true }); }
}

/** 소스와 결과가 짝인지 알아볼 표. 줄바꿈은 컴퓨터마다 달라서 빼고 센다. */
function stamp() {
  const hash = path => createHash('sha256').update(path.endsWith('.woff2') ? readFileSync(path) : text(path)).digest('hex').slice(0, 16);
  const listed = paths => Object.fromEntries(paths.map(path => [relative(join(WEB, '..'), path).split(sep).join('/'), hash(path)]));
  writeFileSync(join(WEB, 'stamp.json'), JSON.stringify({ sources: listed([...files(join(WEB, 'src')), ...files(join(WEB, 'public')), join(WEB, 'build.mjs'), join(WEB, 'package-lock.json')]), built: listed(files(OUT)) }, null, 1) + '\n');
}

const again = async () => { const from = Date.now(); try { await make(); console.log(`만듦 ${Date.now() - from}ms`); } catch (error) { console.error(error); process.exitCode = 1; } };
await again();
if (process.argv.includes('--watch')) {
  let timer;
  for (const dir of ['src', 'public']) watch(join(WEB, dir), { recursive: true }, () => { clearTimeout(timer); timer = setTimeout(again, 100); });
}
