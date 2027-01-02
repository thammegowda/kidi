import test from 'node:test';
import assert from 'node:assert/strict';
import {access, readdir, readFile} from 'node:fs/promises';
import path from 'node:path';
import {execFileSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {runInNewContext} from 'node:vm';
import {load} from '../../kidi-ui/libs/js-yaml/js-yaml.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const WEB_DIR = path.join(ROOT, 'kidi-agent/web');

test('generation progress updates preserve elapsed time and tool execution starts a new timer', async () => {
  const source = await readFile(path.join(WEB_DIR, 'app.js'), 'utf8');
  const phase = {textContent: '', classList: {add() {}, remove() {}}};
  let now = 0;
  const context = {
    document: {getElementById: () => phase},
    performance: {now: () => now},
    setInterval: () => 1,
    clearInterval() {},
  };
  runInNewContext(source.slice(source.indexOf('const phase ='), source.indexOf('function banner(')), context);
  context.showPhase('Thinking', true);
  now = 300000;
  context.showPhase('Generating tool call (1024 bytes generated)', true);
  assert.equal(phase.textContent, 'Generating tool call (1024 bytes generated) 300.0s');
  now += 1000;
  context.showPhase('Generating tool call (2048 bytes generated)', true);
  assert.equal(phase.textContent, 'Generating tool call (2048 bytes generated) 301.0s');
  context.showPhase('write_file', true, true);
  assert.equal(phase.textContent, 'write_file 0.0s');
  context.showPhase('', false);
  now += 1000;
  context.showPhase('Thinking', true);
  assert.equal(phase.textContent, 'Thinking 0.0s');
});

test('parsePartialTool extracts path, append flag, and unescaped streaming content', async () => {
  const source = await readFile(path.join(WEB_DIR, 'chat.js'), 'utf8');
  const start = source.indexOf('function decodePartialJsonString(');
  const end = source.indexOf('function formatBytes(');
  const context = {};
  runInNewContext(source.slice(start, end), context);

  const partial = context.parsePartialTool(
    '{"args":{"path":"flight.html","append":true,"content":"<h1>Hi</h1>\\n<p>\\"ok\\"');
  assert.equal(partial.path, 'flight.html');
  assert.equal(partial.append, true);
  assert.equal(partial.previewField, 'content');
  assert.equal(partial.preview, '<h1>Hi</h1>\n<p>"ok"');

  const xml = context.parsePartialTool('<parameter=path>sim.js</parameter><parameter=content>\nconst a = 1;');
  assert.equal(xml.path, 'sim.js');
  assert.equal(xml.append, false);
  assert.equal(xml.preview, 'const a = 1;');
});

test('agent settings keep model reasoning defaults implicit unless changed', async () => {
  const source = await readFile(path.join(WEB_DIR, 'settings.js'), 'utf8');
  const html = await readFile(path.join(WEB_DIR, 'index.html'), 'utf8');
  assert.match(html, /<select id="quick-effort">/);
  const setEffort = {value: 'low'};
  const context = {
    currentState: {managed: false, active: {reasoning_effort: 'medium'}, effective_reasoning_effort: 'low'},
    form: {querySelector: () => ({value: 'off'})},
    mcpList: {querySelectorAll: () => []},
    setPermissions: {value: 'ask'}, setEffort, setTemp: {value: '0.6'}, setMaxTokens: {value: '16384'},
    promptArea: {value: ''},
  };
  runInNewContext(source.slice(source.indexOf('function collectPatch()'), source.indexOf('function runtimeDirty()')),
    context);
  assert.equal(context.collectPatch().reasoning_effort, 'medium');
  setEffort.value = 'high';
  assert.equal(context.collectPatch().reasoning_effort, 'high');
  setEffort.value = 'off';
  assert.equal(context.collectPatch().reasoning_effort, 'off');

  const options = {
    currentState: {managed: true, models: [
      {id: 'qwen4', reasoning_efforts: ['low', 'high', 'xhigh', 'off']},
      {id: 'gemma4', reasoning_efforts: ['off', 'on']},
    ]},
    fillSelect: (select, values, label) => { select.options = values.map(v => [v, label(v)]); },
  };
  runInNewContext(source.slice(source.indexOf('function findModelProfile('), source.indexOf('function syncDialogPrecisionOptions(')),
    options);
  assert.deepEqual(Array.from(options.effortOptionsFor('qwen4')), ['', 'low', 'high', 'xhigh', 'off']);
  const select = {};
  options.fillEffort(select, 'qwen4', 'low');
  assert.equal(select.value, 'low');
  assert.deepEqual(Array.from(select.options[0]), ['', 'default (low)']);
  assert.deepEqual(Array.from(options.effortOptionsFor('gemma4')), ['', 'off', 'on']);
});

async function readManifest() {
  const raw = await readFile(path.join(WEB_DIR, 'assets.txt'), 'utf8');
  const entries = new Map();
  for (const line of raw.split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith('#')) continue;
    const parts = trimmed.split('\t');
    assert.equal(parts.length, 2, `assets.txt line must have route<TAB>path: ${line}`);
    const [route, relPath] = parts;
    assert.ok(!entries.has(route), `duplicate route in assets.txt: ${route}`);
    entries.set(route, relPath);
  }
  return entries;
}

test('kidi-agent/web JS modules pass ES module syntax check', async () => {
  const files = (await readdir(WEB_DIR)).filter(f => f.endsWith('.js') || f.endsWith('.mjs')).sort();
  assert.ok(files.length >= 10, 'expected kidi-agent/web JS modules');
  for (const file of files) {
    const src = await readFile(path.join(WEB_DIR, file), 'utf8');
    execFileSync(process.execPath, ['--input-type=module', '--check'], {input: src, stdio: ['pipe', 'pipe', 'pipe']});
  }
});

test('kidi-agent/web assets.txt resolves all files, HTML refs, and JS imports', async () => {
  const manifest = await readManifest();
  for (const [route, relPath] of manifest) {
    await access(path.join(ROOT, relPath));
    assert.ok(!route.startsWith('/'), `route should be relative: ${route}`);
  }

  // Every local JS/CSS/HTML file in kidi-agent/web must be listed in assets.txt.
  for (const file of await readdir(WEB_DIR)) {
    if (file === 'assets.txt') continue;
    assert.ok(manifest.has(file), `kidi-agent/web/${file} is missing from assets.txt`);
  }

  // Verify index.html <link href> and <script src> point to manifest routes.
  const html = await readFile(path.join(WEB_DIR, 'index.html'), 'utf8');
  for (const match of html.matchAll(/(?:href|src)="([^"]+)"/g)) {
    const ref = match[1];
    if (/^(?:https?:|data:|#)/.test(ref)) continue;
    assert.ok(manifest.has(ref), `index.html references '${ref}' missing from assets.txt`);
  }

  // Verify every relative ES import in kidi-agent/web/*.js resolves to a manifest route.
  for (const file of (await readdir(WEB_DIR)).filter(f => f.endsWith('.js'))) {
    const src = await readFile(path.join(WEB_DIR, file), 'utf8');
    for (const match of src.matchAll(/\bimport\s+(?:[^'"]*?\s+from\s+)?['"](\.[^'"]+)['"]/g)) {
      const target = path.posix.normalize(match[1]);
      assert.ok(manifest.has(target), `${file} imports '${match[1]}' (${target}) missing from assets.txt`);
    }
  }
});

test('kidi-agent/web JS getElementById calls match index.html DOM IDs', async () => {
  const html = await readFile(path.join(WEB_DIR, 'index.html'), 'utf8');
  const htmlIds = new Set([...html.matchAll(/\bid="([^"]+)"/g)].map(m => m[1]));
  assert.ok(htmlIds.size > 30, 'expected rich DOM in kidi-agent/web/index.html');

  const files = (await readdir(WEB_DIR)).filter(f => f.endsWith('.js')).sort();
  for (const file of files) {
    const src = await readFile(path.join(WEB_DIR, file), 'utf8');
    for (const match of src.matchAll(/getElementById\(\s*['"]([^'"]+)['"]\s*\)/g)) {
      const id = match[1];
      assert.ok(htmlIds.has(id), `${file} references missing DOM id #${id} in index.html`);
    }
  }
});

test('kidi-agent/agent.yaml models catalog matches web UI defaults and constraints', async () => {
  const yaml = await readFile(path.join(ROOT, 'kidi-agent/agent.yaml'), 'utf8');
  const config = load(yaml);
  assert.ok(Array.isArray(config.models) && config.models.length >= 4, 'expected curated models catalog in agent.yaml');

  const ids = new Set();
  for (const model of config.models) {
    assert.ok(typeof model.id === 'string' && model.id.length > 0);
    assert.ok(!ids.has(model.id), `duplicate model id: ${model.id}`);
    ids.add(model.id);
    assert.ok(Array.isArray(model.precisions) && model.precisions.length > 0, `${model.id} needs precisions`);
    assert.ok(Array.isArray(model.kv_cache_precisions) && model.kv_cache_precisions.length > 0,
      `${model.id} needs kv_cache_precisions`);
    if (model.default_precision) {
      assert.ok(model.precisions.includes(model.default_precision),
        `${model.id} default_precision '${model.default_precision}' not in precisions`);
    }
    if (model.default_kv_cache_precision) {
      assert.ok(model.kv_cache_precisions.includes(model.default_kv_cache_precision),
        `${model.id} default_kv_cache_precision '${model.default_kv_cache_precision}' not in kv_cache_precisions`);
    }
  }

  // Ensure settings.js DEFAULT_MODEL_ID exists in agent.yaml models catalog.
  const settingsJs = await readFile(path.join(WEB_DIR, 'settings.js'), 'utf8');
  const defaultMatch = /DEFAULT_MODEL_ID\s*=\s*['"]([^'"]+)['"]/.exec(settingsJs);
  assert.ok(defaultMatch, 'expected DEFAULT_MODEL_ID in settings.js');
  assert.ok(ids.has(defaultMatch[1]), `settings.js DEFAULT_MODEL_ID '${defaultMatch[1]}' not in agent.yaml models`);
});
