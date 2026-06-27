import { chromium } from 'playwright-core';
import { mkdir } from 'node:fs/promises';
import { dirname } from 'node:path';

const origin = process.env.GEAS_ORIGIN || 'https://geas.live';
const operatorId = process.env.GEAS_OPERATOR_ID;
const operatorKey = process.env.GEAS_OPERATOR_KEY;
const region = process.env.GEAS_REGION
  || 'phase3_9_secondary_area_LPN-S000000006019';
const scenario = process.env.GEAS_SCENARIO
  || 'pf_surrogate_v3_physical_remaining3446_v3b_all48_b50_pdf_status_3446areas_v3_online_011_batch_2_phase3_9_secondary_area_LPN_S000000006019_boundary_safe_2';
const chromePath = process.env.CHROME_PATH
  || 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const screenshotPath = process.env.GEAS_SCREENSHOT
  || 'outputs/manual_smoke/geas_final_twin_pf.png';
const selectScenarioAfterLoad = process.env.GEAS_SELECT_SCENARIO_AFTER_LOAD || '';

if (!operatorId || !operatorKey) {
  throw new Error('Set GEAS_OPERATOR_ID and GEAS_OPERATOR_KEY before running this smoke test.');
}

const browser = await chromium.launch({
  executablePath: chromePath,
  headless: true,
  args: ['--disable-gpu', '--disable-dev-shm-usage'],
});
const context = await browser.newContext({ viewport: { width: 1440, height: 1000 } });
const page = await context.newPage();
const requests = [];
const responseFailures = [];
const consoleErrors = [];

page.on('request', (request) => requests.push(request.url()));
page.on('response', (response) => {
  if (response.status() >= 400) {
    responseFailures.push({ status: response.status(), url: response.url() });
  }
});
page.on('console', (message) => {
  if (message.type() === 'error') consoleErrors.push(message.text());
});

try {
  await mkdir(dirname(screenshotPath), { recursive: true });
  const url = new URL('/final-twin', origin);
  url.searchParams.set('region', region);
  url.searchParams.set('scenario', scenario);
  await page.goto(url.toString(), { waitUntil: 'domcontentloaded', timeout: 60_000 });

  const passwordInput = page.locator('input[type="password"]').first();
  if (await passwordInput.isVisible({ timeout: 10_000 }).catch(() => false)) {
    const textInputs = page.locator('input:not([type="password"])');
    if (await textInputs.count()) await textInputs.first().fill(operatorId);
    await passwordInput.fill(operatorKey);
    await page.locator('button[type="submit"]').first().click();
  }

  await page.waitForURL(/final-twin/, { timeout: 30_000 });
  await page.getByText('Distribution Topology', { exact: true }).waitFor({ timeout: 60_000 });

  if (selectScenarioAfterLoad) {
    await page.waitForFunction(
      (target) => Array.from(document.querySelectorAll('select option'))
        .some((option) => option.value === target),
      selectScenarioAfterLoad,
      { timeout: 45_000 },
    );
    const selects = page.locator('select');
    let scenarioSelect = null;
    for (let index = 0; index < await selects.count(); index += 1) {
      const candidate = selects.nth(index);
      const values = await candidate.locator('option').evaluateAll((options) =>
        options.map((option) => option.value));
      if (values.includes(selectScenarioAfterLoad)) {
        scenarioSelect = candidate;
        break;
      }
    }
    if (!scenarioSelect) {
      throw new Error(`Scenario select does not contain ${selectScenarioAfterLoad}`);
    }
    await scenarioSelect.selectOption(selectScenarioAfterLoad);
    await page.waitForTimeout(1_000);
  }

  let values = null;
  let scenarioOptions = null;
  const deadline = Date.now() + 90_000;
  while (Date.now() < deadline) {
    const bodyText = await page.locator('body').innerText();
    const active = bodyText.match(/Injected P\s+([0-9.]+)\s+MW/i);
    const reactive = bodyText.match(/Injected Q\s+([0-9.]+)\s+Mvar/i);
    const scenarioCount = bodyText.match(/(\d+)\s+shown\s*\/\s*(\d+)\s+local/i);
    if (scenarioCount) {
      scenarioOptions = {
        shown: Number(scenarioCount[1]),
        local: Number(scenarioCount[2]),
      };
    }
    if (active && reactive && Number(active[1]) > 0 && Number(reactive[1]) > 0) {
      values = { activeMw: Number(active[1]), reactiveMvar: Number(reactive[1]) };
      break;
    }
    await page.waitForTimeout(1_000);
  }

  await page.screenshot({ path: screenshotPath, fullPage: true });

  const localhostRequests = requests.filter((requestUrl) =>
    /https?:\/\/(?:localhost|127\.0\.0\.1|\[::1\])(?::|\/)/i.test(requestUrl));
  const result = {
    url: page.url(),
    selectedScenarioAfterLoad: selectScenarioAfterLoad || null,
    values,
    scenarioOptions,
    localhostRequests,
    responseFailures: responseFailures.slice(-20),
    consoleErrors: consoleErrors.slice(-20),
    screenshotPath,
  };
  console.log(JSON.stringify(result, null, 2));

  if (!values) process.exitCode = 2;
  if (localhostRequests.length) process.exitCode = 3;
} finally {
  await browser.close();
}
