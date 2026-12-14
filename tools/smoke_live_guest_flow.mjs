import { createRequire } from 'node:module';
import fs from 'node:fs';
import path from 'node:path';

process.env.PW_TEST_SCREENSHOT_NO_FONTS_READY = process.env.PW_TEST_SCREENSHOT_NO_FONTS_READY || '1';

const tempPlaywrightRoot = process.env.PLAYWRIGHT_CORE_ROOT
  || path.join(process.env.TEMP || process.env.TMP || '.', 'codex-pw-core');
const require = createRequire(path.join(tempPlaywrightRoot, 'package.json'));
const { chromium } = require('playwright-core');

const url = process.argv[2] || 'https://geas.live/final-twin';
const outDir = process.argv[3] || path.join(process.cwd(), 'dashboard_visual_evidence');
const chromePath = process.env.CHROME_PATH || 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const stamp = new Date().toISOString().replace(/[:.]/g, '').replace('T', '_').slice(0, 17);

fs.mkdirSync(outDir, { recursive: true });

const events = [];
const record = (kind, payload) => {
  events.push({
    t: new Date().toISOString(),
    kind,
    ...payload,
  });
};

const browser = await chromium.launch({
  executablePath: chromePath,
  headless: true,
  args: ['--disable-gpu', '--no-sandbox'],
});

const context = await browser.newContext({
  viewport: { width: 1440, height: 1000 },
  ignoreHTTPSErrors: true,
});
const page = await context.newPage();

page.on('console', (msg) => {
  if (['error', 'warning'].includes(msg.type())) {
    record('console', { type: msg.type(), text: msg.text() });
  }
});
page.on('pageerror', (error) => record('pageerror', { message: error.message, stack: error.stack }));
page.on('requestfailed', (request) => {
  record('requestfailed', {
    url: request.url(),
    method: request.method(),
    failure: request.failure()?.errorText,
  });
});
page.on('response', (response) => {
  if (response.status() >= 400) {
    record('bad_response', {
      url: response.url(),
      status: response.status(),
      statusText: response.statusText(),
    });
  }
});

const result = {
  url,
  started_at: new Date().toISOString(),
  login_screenshot: path.join(outDir, `live_guest_login_${stamp}.png`),
  after_guest_screenshot: path.join(outDir, `live_guest_after_click_${stamp}.png`),
  json_report: path.join(outDir, `live_guest_smoke_${stamp}.json`),
  clicked: false,
  success: false,
};

try {
  await page.goto(url, { waitUntil: 'domcontentloaded', timeout: 45000 });
  await page.screenshot({ path: result.login_screenshot, fullPage: true, timeout: 15000 });

  const joinButton = page.getByRole('button', { name: /join as guest/i });
  await joinButton.waitFor({ state: 'visible', timeout: 20000 });
  await joinButton.click();
  result.clicked = true;

  await page.waitForLoadState('domcontentloaded', { timeout: 10000 }).catch(() => {});
  await page.getByRole('button', { name: /overview/i }).waitFor({ state: 'visible', timeout: 60000 }).catch(() => {});

  result.final_url = page.url();
  result.title = await page.title();
  result.body_text = (await page.locator('body').innerText({ timeout: 5000 }).catch(() => '')).slice(0, 4000);
  result.body_text_length = result.body_text.length;
  result.body_html_length = await page.locator('body').evaluate((node) => node.innerHTML.length).catch(() => null);
  result.local_storage_session = await page.evaluate(() => localStorage.getItem('geas_auth_session')).catch(() => null);
  result.visible_markers = {
    join_as_guest: await page.getByRole('button', { name: /join as guest/i }).count().catch(() => -1),
    final_twin: await page.getByText(/Final Twin/i).count().catch(() => -1),
    grid_control: await page.getByText(/Grid Control/i).count().catch(() => -1),
    overview: await page.getByRole('button', { name: /overview/i }).count().catch(() => -1),
    guest_viewer: await page.getByText(/Guest Viewer/i).count().catch(() => -1),
  };
  result.success = result.body_text_length > 100 && result.visible_markers.overview > 0;
} catch (error) {
  result.error = { message: error.message, stack: error.stack };
} finally {
  await page.screenshot({ path: result.after_guest_screenshot, fullPage: true, timeout: 15000 }).catch(() => {});
  result.events = events;
  result.finished_at = new Date().toISOString();
  fs.writeFileSync(result.json_report, JSON.stringify(result, null, 2));
  await browser.close();
}

console.log(JSON.stringify(result, null, 2));
process.exit(result.success ? 0 : 2);
