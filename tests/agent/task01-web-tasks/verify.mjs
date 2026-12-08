import assert from 'node:assert/strict';
import {access, readdir, writeFile} from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import {pathToFileURL} from 'node:url';

async function loadPlaywright() {
  if (process.env.PLAYWRIGHT_PATH) {
    return await import(pathToFileURL(process.env.PLAYWRIGHT_PATH).href);
  }
  try {
    const mod = await import('playwright');
    await access(mod.chromium.executablePath());
    return mod;
  } catch {
    // Fall back to npx's cached playwright install whose Chromium binary actually exists on disk.
    const npxRoot = path.join(os.homedir(), '.npm', '_npx');
    const entries = await readdir(npxRoot).catch(() => []);
    for (const entry of entries) {
      const candidate = path.join(npxRoot, entry, 'node_modules', 'playwright', 'index.mjs');
      try {
        await access(candidate);
        const mod = await import(pathToFileURL(candidate).href);
        await access(mod.chromium.executablePath());
        return mod;
      } catch {
        continue;
      }
    }
    throw new Error('Playwright with installed Chromium not found; install playwright or set PLAYWRIGHT_PATH');
  }
}

const url = process.argv[2];
const outFile = process.argv[3];
assert.ok(url, 'Usage: node verify.mjs <url> [results.json]');

const {chromium} = await loadPlaywright();
const browser = await chromium.launch({headless: true});
const page = await browser.newPage({viewport: {width: 1280, height: 800}});
const checks = [];
const errors = [];
page.on('pageerror', error => errors.push(error.message));
page.on('console', message => {
  if (message.type() === 'error' && !message.text().includes('favicon.ico')) {
    errors.push(message.text());
  }
});

const listItems = () => page.getByRole('listitem');
const taskRow = text => listItems().filter({hasText: text});
const add = async (text, enter = false) => {
  const box = page.getByRole('textbox', {name: /new task/i});
  await box.fill(text);
  if (enter) await box.press('Enter');
  else await page.getByRole('button', {name: /^add task$/i}).click();
};
const clickFilter = name => page.getByRole('button', {name: new RegExp(`^${name}$`, 'i')}).click();
const expectActiveCount = async n => {
  const body = await page.locator('body').innerText();
  assert.match(body, new RegExp(`\\b${n}\\b[^\\n]*active|\\bactive[^\\n]*\\b${n}\\b`, 'i'));
};
const check = async (name, fn) => {
  await fn();
  checks.push({name, passed: true});
  console.log('PASS', name);
};

try {
  await page.goto(url, {waitUntil: 'networkidle'});

  await check('Initially empty with 0 active', async () => {
    assert.equal(await listItems().count(), 0);
    await expectActiveCount(0);
  });

  await check('Blank and whitespace-only titles rejected', async () => {
    await add('   ');
    assert.equal(await listItems().count(), 0);
  });

  await check('Add trims title and Enter submits second task', async () => {
    await add('  Buy milk  ');
    await add('Read a book', true);
    assert.equal(await listItems().count(), 2);
    assert.equal(await taskRow('Buy milk').count(), 1);
    assert.equal(await taskRow('Read a book').count(), 1);
    await expectActiveCount(2);
  });

  await check('Complete task and filter All / Active / Completed', async () => {
    await taskRow('Buy milk').getByRole('checkbox').check();
    await expectActiveCount(1);
    await clickFilter('Completed');
    assert.equal(await listItems().count(), 1);
    assert.equal(await taskRow('Buy milk').count(), 1);
    await clickFilter('Active');
    assert.equal(await listItems().count(), 1);
    assert.equal(await taskRow('Read a book').count(), 1);
  });

  await check('Uncomplete task shows empty Completed state', async () => {
    await clickFilter('Completed');
    await taskRow('Buy milk').getByRole('checkbox').click();
    assert.equal(await listItems().count(), 0);
    await expectActiveCount(2);
    await clickFilter('All');
    assert.equal(await listItems().count(), 2);
  });

  await check('Blank edit rejected and cancel preserves original', async () => {
    await taskRow('Buy milk').getByRole('button', {name: /^edit$/i}).click();
    const editBox = page.locator('li input[type="text"], li input:not([type])').first();
    await editBox.fill('   ');
    const saveBtn = page.getByRole('button', {name: /^save$/i});
    if (await saveBtn.count()) await saveBtn.click();
    else await editBox.press('Enter');
    const cancelBtn = page.getByRole('button', {name: /^cancel$/i});
    if (await cancelBtn.count()) await cancelBtn.click();
    else await editBox.press('Escape');
    assert.equal(await taskRow('Buy milk').count(), 1);
  });

  await check('Edit updates and trims title', async () => {
    await taskRow('Buy milk').getByRole('button', {name: /^edit$/i}).click();
    const editBox = page.locator('li input[type="text"], li input:not([type])').first();
    await editBox.fill('  Buy oat milk  ');
    const saveBtn = page.getByRole('button', {name: /^save$/i});
    if (await saveBtn.count()) await saveBtn.click();
    else await editBox.press('Enter');
    assert.equal(await taskRow('Buy oat milk').count(), 1);
  });

  await check('Canceling modified edit leaves title unchanged', async () => {
    await taskRow('Read a book').getByRole('button', {name: /^edit$/i}).click();
    const editBox = page.locator('li input[type="text"], li input:not([type])').first();
    await editBox.fill('Discard me');
    const cancelBtn = page.getByRole('button', {name: /^cancel$/i});
    if (await cancelBtn.count()) await cancelBtn.click();
    else await editBox.press('Escape');
    assert.equal(await taskRow('Read a book').count(), 1);
  });

  await check('Titles and completion survive reload', async () => {
    await taskRow('Buy oat milk').getByRole('checkbox').check();
    await page.reload({waitUntil: 'networkidle'});
    assert.equal(await listItems().count(), 2);
    assert.equal(await taskRow('Buy oat milk').getByRole('checkbox').isChecked(), true);
    assert.equal(await taskRow('Read a book').getByRole('checkbox').isChecked(), false);
    await expectActiveCount(1);
  });

  await check('Task titles render as plain text, not HTML', async () => {
    await add('<b>Literal title</b>');
    assert.equal(await taskRow('<b>Literal title</b>').count(), 1);
    assert.equal(await page.locator('li b').count(), 0);
  });

  await check('Delete removes target and updates count', async () => {
    await taskRow('Read a book').getByRole('button', {name: /^delete$/i}).click();
    assert.equal(await listItems().count(), 2);
    await expectActiveCount(1);
    await taskRow('<b>Literal title</b>').getByRole('button', {name: /^delete$/i}).click();
    await expectActiveCount(0);
  });

  await check('Mobile 390px viewport has no horizontal overflow', async () => {
    await page.setViewportSize({width: 390, height: 844});
    await add('x'.repeat(200));
    const sizes = await page.evaluate(() => ({
      width: document.documentElement.clientWidth,
      scrollWidth: document.documentElement.scrollWidth,
    }));
    assert.ok(sizes.scrollWidth <= sizes.width, `Horizontal overflow: ${JSON.stringify(sizes)}`);
  });

  await check('Deleting all tasks returns to empty state', async () => {
    await clickFilter('All');
    while (await listItems().count()) {
      await listItems().first().getByRole('button', {name: /^delete$/i}).click();
    }
    assert.equal(await listItems().count(), 0);
    await expectActiveCount(0);
  });

  await check('No browser page or console errors', async () => {
    assert.deepEqual(errors, []);
  });

  if (outFile) {
    await writeFile(outFile, JSON.stringify({url, checks, errors}, null, 2) + '\n');
  }
} catch (error) {
  if (outFile) {
    await writeFile(outFile, JSON.stringify({url, checks, errors, failure: String(error)}, null, 2) + '\n');
  }
  throw error;
} finally {
  await browser.close();
}
