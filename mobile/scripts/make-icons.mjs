// Draws the app icons and launch pictures from the Propagon mark (run once; the PNGs are committed).
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
const { chromium } = createRequire(import.meta.url)('playwright');
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..'), res = path.join(root, 'android/app/src/main/res'), ios = path.join(root, 'ios/App/App/Assets.xcassets');
const MARK = '<path d="M6 25.5L16 7l10 18.5" stroke-width="2.6"/><path d="M11 25.5a5 5 0 0 1 10 0" stroke-width="2.2"/>';
/** scale: height of the mark's box as a share of the picture */
const svg = (size, scale, bg, r = 0) => `<svg xmlns="http://www.w3.org/2000/svg" width="${size}" height="${size}" viewBox="0 0 100 100">${bg ? `<rect width="100" height="100" rx="${r}" fill="${bg}"/>` : ''}<g transform="translate(50 50) scale(${scale * 100 / 32}) translate(-16 -16.3)" fill="none" stroke="#fff" stroke-linejoin="round" stroke-linecap="round">${MARK}</g></svg>`;
const b = await chromium.launch(), p = await b.newPage();
async function png(file, size, scale, bg, r) {
  await p.setViewportSize({ width: size, height: size }); await p.setContent(`<style>*{margin:0}svg{display:block}</style>${svg(size, scale, bg, r)}`);
  await p.screenshot({ path: file, omitBackground: true });
}
for (const [d, k] of [['mdpi', 1], ['hdpi', 1.5], ['xhdpi', 2], ['xxhdpi', 3], ['xxxhdpi', 4]]) {
  await png(`${res}/mipmap-${d}/ic_launcher_foreground.png`, 108 * k, 0.56);
  await png(`${res}/mipmap-${d}/ic_launcher.png`, 48 * k, 0.86, '#05070a', 22);
  await png(`${res}/mipmap-${d}/ic_launcher_round.png`, 48 * k, 0.78, '#05070a', 50);
}
await png(`${ios}/AppIcon.appiconset/AppIcon-512@2x.png`, 1024, 0.86, '#05070a');
await png(`${ios}/Splash.imageset/splash.png`, 2732, 0.12, '#05070a');
await b.close();
