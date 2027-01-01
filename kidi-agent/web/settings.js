// Settings modal, topbar Model & Permission popovers, and inline composer controls.
import {call, on} from './rpc.js';
import {notice} from './chat.js';

const PERMISSION_INFO = [
  ['none', 'Plain chat only; all tools disabled'],
  ['read-only', 'Read files only; no edits, shell, or network'],
  ['ask', 'Read freely; ask before edits, shell, and network (default)'],
  ['workspace-write', 'Edit workspace files freely; ask before shell and network'],
  ['full-access', 'Allow all workspace edits, shell commands, and network'],
];
const DEFAULT_MODEL_ID = '@google/gemma-4-E2B-it-qat-mobile-transformers';

const dialog = document.getElementById('settings');
const form = document.getElementById('settings-form');
const pathHint = document.getElementById('settings-path-hint');
const runtimeNote = document.getElementById('runtime-mode-note');
const runtimePendingHint = document.getElementById('runtime-pending-hint');
const saveBtn = document.getElementById('settings-save');
const saveReloadBtn = document.getElementById('settings-save-reload');
const reloadBtn = document.getElementById('settings-reload-server');

const modelBtn = document.getElementById('model-btn');
const modelBtnName = document.getElementById('model-btn-name');
const modelBtnMeta = document.getElementById('model-btn-meta');
const modelPendingDot = document.getElementById('model-pending-dot');
const modelPopover = document.getElementById('model-popover');
const modelSearch = document.getElementById('model-search');
const modelList = document.getElementById('model-list');
const modelPrecisionsBar = document.getElementById('model-precisions');
const quickPrecision = document.getElementById('quick-precision');
const quickKv = document.getElementById('quick-kv');
const modelReloadBtn = document.getElementById('model-reload');
const serverStatus = document.getElementById('server-status');
const serverStop = document.getElementById('server-stop');

const modeBadge = document.getElementById('mode-badge');
const modePopover = document.getElementById('mode-popover');
const modeList = document.getElementById('mode-list');
const popoverGrants = document.getElementById('popover-grants');
const settingsModifiedDot = document.getElementById('settings-modified-dot');

const quickEffort = document.getElementById('quick-effort');
const quickTemp = document.getElementById('quick-temp');

const setModelSelect = document.getElementById('set-model-select');
const setModel = document.getElementById('set-model');
const setBackend = document.getElementById('set-backend');
const setPrecision = document.getElementById('set-precision');
const setKv = document.getElementById('set-kv');
const setContext = document.getElementById('set-context');
const setThreads = document.getElementById('set-threads');
const setDraftTokens = document.getElementById('set-draft-tokens');
const setEffort = document.getElementById('set-effort');
const setTempRange = document.getElementById('set-temp-range');
const setTemp = document.getElementById('set-temp');
const setTempValue = document.getElementById('set-temp-value');
const setMaxTokens = document.getElementById('set-max-tokens');
const setPermissions = document.getElementById('set-permissions');
const setPermissionsDesc = document.getElementById('set-permissions-desc');
const settingsGrants = document.getElementById('settings-grants');
const mcpList = document.getElementById('mcp-list');
const toolsCount = document.getElementById('tools-count');
const toolsFilter = document.getElementById('tools-filter');
const toolsList = document.getElementById('tools-list');
const promptArea = document.getElementById('system-prompt');
const promptChars = document.getElementById('prompt-chars');

let currentState = null;
let loadedTools = [];
let pollingServer = false;

export async function refreshServer() {
  try {
    const status = await call('server.status');
    const running = status.state === 'running';
    serverStop.disabled = !['running', 'unresponsive'].includes(status.state);
    serverStatus.textContent = running
      ? `Server: running | RAM ${(status.ram_bytes / 1024 ** 3).toFixed(2)} GiB | CPU ${status.cpu_percent.toFixed(0)}%`
      : `Server: ${status.state.replaceAll('_', ' ')}`;
    serverStatus.title = [status.pid ? `PID ${status.pid}` : '', status.device ?? '',
      status.url ?? '', status.log ? `Log: ${status.log}` : '',
      'CPU: 100% = one CPU core. RAM: physical memory footprint on macOS (includes Metal), or RSS on Linux (excludes discrete VRAM).'].filter(Boolean).join('\n');
    return status;
  } catch (error) {
    serverStatus.textContent = 'Server: status unavailable';
    serverStatus.title = error.message;
    throw error;
  }
}

export async function ensureServer() {
  const status = await refreshServer();
  if (status.state !== 'stopped' && status.state !== 'unresponsive') return true;
  if (!window.confirm('The inference server is unavailable. Restart it before sending this message?')) return false;
  await call('server.reload');
  await refreshServer();
  return true;
}

export async function stopServer() {
  if (!window.confirm('Stop the shared inference server? Other sessions using it will lose their connection.')) return;
  await call('server.stop');
  await refreshServer();
  notice('Inference server stopped. Restart requires confirmation.', 'session');
}

serverStop.addEventListener('click', () => stopServer().catch(error => notice(`Stop failed: ${error.message}`, 'error')));
setInterval(async () => {
  if (pollingServer || document.hidden || !currentState) return;
  pollingServer = true;
  try {
    await refreshServer();
  } catch {
    // The indicator displays the error; avoid repeated transcript notices while disconnected.
  } finally {
    pollingServer = false;
  }
}, 2000);

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function shortModel(id) {
  if (!id) return 'Gemma 4 E2B';
  const profile = findModelProfile(id);
  if (profile?.name && profile.name !== profile.id) return profile.name;
  return id.split('/').pop() || id;
}

function findModelProfile(id) {
  const models = currentState?.models ?? [];
  if (!id) return models.find(m => m.id === DEFAULT_MODEL_ID) ?? null;
  return models.find(m => m.id === id) ?? null;
}

function supportedPrecisionsFor(id) {
  const profile = findModelProfile(id);
  if (profile?.precisions?.length) return profile.precisions;
  return currentState?.choices?.precision ?? ['auto', 'checkpoint', 'bf16', 'q8', 'q4', 'vq3d-compact'];
}

function supportedKvFor(id) {
  const profile = findModelProfile(id);
  if (profile?.kv_cache_precisions?.length) return profile.kv_cache_precisions;
  return currentState?.choices?.kv_cache_precision ?? ['auto', 'fp32', 'bf16', 'int8', 'vq3d', 'vq4d'];
}

function effortOptionsFor(id) {
  const profile = findModelProfile(id);
  if ((id || currentState?.managed) && profile?.reasoning_efforts?.length) return ['', ...profile.reasoning_efforts];
  return currentState?.choices?.reasoning_effort ?? [''];
}

function fillEffort(select, id, value) {
  const profile = findModelProfile(id);
  fillSelect(select, effortOptionsFor(id), v => v || (profile?.reasoning_efforts?.[0]
    ? `default (${profile.reasoning_efforts[0]})` : 'default'));
  select.value = value ?? '';
}

function syncDialogPrecisionOptions(modelId, preserveCurrent = true) {
  const precisions = supportedPrecisionsFor(modelId);
  const kvs = supportedKvFor(modelId);
  const prevP = setPrecision.value;
  const prevK = setKv.value;
  const profile = findModelProfile(modelId);
  fillSelect(setPrecision, precisions);
  fillSelect(setKv, kvs);
  if (preserveCurrent && precisions.includes(prevP)) setPrecision.value = prevP;
  else setPrecision.value = (profile?.default_precision && precisions.includes(profile.default_precision))
    ? profile.default_precision : precisions[0];
  if (preserveCurrent && kvs.includes(prevK)) setKv.value = prevK;
  else setKv.value = (profile?.default_kv_cache_precision && kvs.includes(profile.default_kv_cache_precision))
    ? profile.default_kv_cache_precision : kvs[0];
  const mtpRadio = form.querySelector('input[name="spec-mode"][value="mtp"]');
  if (mtpRadio && profile && !profile.supports_mtp) {
    mtpRadio.disabled = true;
    if (mtpRadio.checked) form.querySelector('input[name="spec-mode"][value="off"]').checked = true;
  } else if (mtpRadio && currentState?.managed) {
    mtpRadio.disabled = false;
  }
}

function syncDialogEffort(modelId) {
  const current = currentState?.active.reasoning_effort ?? '';
  const options = effortOptionsFor(modelId);
  fillEffort(setEffort, modelId, options.includes(current) ? current : '');
}

function fillSelect(select, values, labelFn = v => v) {
  select.replaceChildren(...values.map(v => {
    const opt = document.createElement('option');
    opt.value = v;
    opt.textContent = labelFn(v);
    return opt;
  }));
}

function closePopovers() {
  modelPopover.hidden = true;
  modePopover.hidden = true;
}

function renderGrants(container, grants) {
  container.replaceChildren();
  if (!grants?.length) {
    container.append(el('span', 'hint', 'No session-approved tools.'));
    return;
  }
  for (const name of grants) container.append(el('span', 'grant-chip', name));
  const revoke = el('button', 'ghost small', 'Revoke all');
  revoke.type = 'button';
  revoke.addEventListener('click', async () => {
    try {
      await call('permissions.reset');
      notice('Revoked all session tool approvals.', 'context');
    } catch (error) {
      notice(error.message, 'error');
    }
  });
  container.append(revoke);
}

function updateTopbarAndComposer(state) {
  if (!state?.active) return;
  const a = state.active;
  modelBtnName.textContent = shortModel(a.model);
  const parts = [];
  if (a.precision && a.precision !== 'auto') parts.push(a.precision);
  if (a.kv_cache_precision && a.kv_cache_precision !== 'auto') parts.push(a.kv_cache_precision);
  modelBtnMeta.textContent = parts.join('/');
  modelPendingDot.hidden = !state.runtime_pending;
  modelBtn.title = `Model: ${a.model || 'default (Gemma 4 E2B)'} · backend=${a.backend} · precision=${a.precision} · kv=${a.kv_cache_precision}` +
    (state.runtime_pending ? ' (pending reload)' : '');

  const grants = state.grants ?? [];
  modeBadge.textContent = grants.length ? `${a.permissions} (+${grants.length})` : a.permissions;
  modeBadge.className = `badge clickable mode-${a.permissions}`;

  const overrideCount = Object.keys(state.overrides ?? {}).length;
  settingsModifiedDot.hidden = overrideCount === 0;

  fillEffort(quickEffort, a.model, state.effective_reasoning_effort ?? a.reasoning_effort ?? '');
  const tempVal = Number(a.temperature ?? 0.6);
  const tempKey = String(Number(tempVal.toFixed(2)));
  let matched = false;
  for (const opt of quickTemp.options) {
    if (opt.dataset.custom) opt.remove();
  }
  for (const opt of quickTemp.options) {
    if (Math.abs(Number(opt.value) - tempVal) < 1e-4) {
      quickTemp.value = opt.value;
      matched = true;
      break;
    }
  }
  if (!matched) {
    const custom = document.createElement('option');
    custom.value = tempKey;
    custom.textContent = tempVal.toFixed(2);
    custom.dataset.custom = '1';
    quickTemp.append(custom);
    quickTemp.value = tempKey;
  }
}

function renderModelPopover() {
  if (!currentState) return;
  const q = modelSearch.value.trim().toLowerCase();
  const activeModel = currentState.active.model ?? '';
  const models = currentState.models ?? [];
  const filtered = models.filter(m => !q || m.id.toLowerCase().includes(q) ||
    (m.name ?? '').toLowerCase().includes(q) || (m.description ?? '').toLowerCase().includes(q) ||
    (m.group ?? '').toLowerCase().includes(q));
  modelList.replaceChildren();

  const cached = filtered.filter(m => m.cached);
  const remote = filtered.filter(m => !m.cached);
  const addGroup = (title, items) => {
    if (!items.length) return;
    modelList.append(el('div', 'popover-section-title', title));
    for (const m of items) {
      const isCur = m.id === activeModel;
      const row = el('button', 'popover-item' + (isCur ? ' active' : ''));
      row.type = 'button';
      const main = el('span', 'popover-item-main');
      main.append(el('span', 'popover-item-title', m.name || shortModel(m.id)),
        el('span', 'popover-item-sub', m.description || m.id));
      const chips = el('span', 'popover-chips');
      if (m.cached) chips.append(el('span', 'chip allow', 'cached'));
      if (m.precisions?.includes('vq3d-compact')) chips.append(el('span', 'chip', 'vq3d'));
      if (m.supports_vision) chips.append(el('span', 'chip', 'vision'));
      if (m.supports_mtp) chips.append(el('span', 'chip', 'mtp'));
      if (chips.children.length) main.append(chips);
      row.append(el('span', 'popover-check', isCur ? '✓' : ''), main);
      row.addEventListener('click', () => switchModel(m.id));
      modelList.append(row);
    }
  };
  addGroup('Cached locally', cached);
  addGroup('Supported models', remote);

  if (q && !models.some(m => m.id.toLowerCase() === q)) {
    const custom = el('button', 'popover-item');
    custom.type = 'button';
    const main = el('span', 'popover-item-main');
    main.append(el('span', 'popover-item-title', `Use "${modelSearch.value.trim()}"`),
      el('span', 'popover-item-sub', 'Press Enter to load custom repo or local directory'));
    custom.append(el('span', 'popover-check', '+'), main);
    custom.addEventListener('click', () => switchModel(modelSearch.value.trim()));
    modelList.append(custom);
  }
  if (!modelList.children.length) {
    modelList.append(el('p', 'empty', 'Type a model ID (@owner/model) or local path and press Enter.'));
  }

  modelPrecisionsBar.hidden = !currentState.managed;
  if (currentState.managed) {
    const precisions = supportedPrecisionsFor(activeModel);
    const kvs = supportedKvFor(activeModel);
    fillSelect(quickPrecision, precisions);
    fillSelect(quickKv, kvs);
    quickPrecision.value = precisions.includes(currentState.active.precision) ? currentState.active.precision : precisions[0];
    quickKv.value = kvs.includes(currentState.active.kv_cache_precision) ? currentState.active.kv_cache_precision : kvs[0];
  }
  modelReloadBtn.hidden = !currentState.managed;
}

async function switchModel(id) {
  closePopovers();
  const patch = {model: id};
  const precisions = supportedPrecisionsFor(id);
  const kvs = supportedKvFor(id);
  const profile = findModelProfile(id);
  if (currentState?.active) {
    if (!precisions.includes(currentState.active.precision)) {
      patch.precision = (profile?.default_precision && precisions.includes(profile.default_precision))
        ? profile.default_precision : 'auto';
    }
    if (!kvs.includes(currentState.active.kv_cache_precision)) {
      patch.kv_cache_precision = (profile?.default_kv_cache_precision && kvs.includes(profile.default_kv_cache_precision))
        ? profile.default_kv_cache_precision : 'auto';
    }
    if (profile && !profile.supports_mtp && currentState.active.mtp) patch.mtp = false;
  }
  try {
    const res = await call('settings.update', {patch, apply_now: Boolean(currentState?.managed)});
    syncSettings(res);
    notice(`Switched model to ${shortModel(res.active.model)} (${res.active.precision}/${res.active.kv_cache_precision})${res.reloaded ? ' — loaded' : ''}.`, 'session');
  } catch (error) {
    notice(`Model switch failed: ${error.message}`, 'error');
  }
}

function renderModePopover() {
  if (!currentState) return;
  const activeMode = currentState.active.permissions;
  modeList.replaceChildren();
  for (const [mode, desc] of PERMISSION_INFO) {
    const isCur = mode === activeMode;
    const row = el('button', 'popover-item' + (isCur ? ' active' : ''));
    row.type = 'button';
    const main = el('span', 'popover-item-main');
    main.append(el('span', 'popover-item-title', mode), el('span', 'popover-item-sub', desc));
    row.append(el('span', 'popover-check', isCur ? '✓' : ''), main);
    row.addEventListener('click', async () => {
      closePopovers();
      try {
        const res = await call('permissions.set', {mode});
        syncSettings(res);
        notice(`Permission mode: ${mode}.`, 'session');
      } catch (error) {
        notice(error.message, 'error');
      }
    });
    modeList.append(row);
  }
  renderGrants(popoverGrants, currentState.grants ?? []);
}

function updatePermissionDesc() {
  const found = PERMISSION_INFO.find(([m]) => m === setPermissions.value);
  setPermissionsDesc.textContent = found ? found[1] : '';
}

function renderToolsInventory() {
  const q = toolsFilter.value.trim().toLowerCase();
  const items = loadedTools.filter(t => !q || t.name.toLowerCase().includes(q) ||
    t.description.toLowerCase().includes(q) || t.capability.includes(q));
  toolsCount.textContent = String(items.length);
  toolsList.replaceChildren();
  if (!items.length) {
    toolsList.append(el('p', 'empty', loadedTools.length ? 'No matching tools.' : 'No tools active in this permission mode.'));
    return;
  }
  for (const t of items) {
    const row = el('div', 'tool-inv-row');
    const top = el('div', 'tool-inv-top');
    top.append(el('span', 'tool-inv-name', t.name),
      el('span', 'chip', t.capability),
      el('span', `chip ${t.access}`, t.access));
    row.append(top);
    if (t.description) row.append(el('div', 'tool-inv-desc', t.description));
    toolsList.append(row);
  }
}

function populateDialog(state) {
  const a = state.active;
  const c = state.choices ?? {};
  pathHint.textContent = state.save_enabled && state.settings_path
    ? `Auto-saved to ${state.settings_path}`
    : 'Session only (--no-save enabled)';
  runtimeNote.textContent = state.managed
    ? 'Managed server mode: runtime changes apply on the next turn, or click "Save & Reload" to apply immediately.'
    : 'Connected to an external server: model/backend/precision settings apply only in managed mode (`kidi agent --web`).';
  runtimePendingHint.textContent = state.runtime_pending
    ? 'Pending runtime changes will take effect on reload or next turn.'
    : '';
  reloadBtn.hidden = !state.managed;

  const modelOpts = [['', 'Default (Gemma 4 E2B)'], ...(state.models ?? []).map(m => [m.id, `${m.name || m.id}${m.cached ? ' [cached]' : ''}`])];
  setModelSelect.replaceChildren(...modelOpts.map(([val, label]) => {
    const opt = document.createElement('option');
    opt.value = val;
    opt.textContent = label;
    return opt;
  }));
  setModel.value = a.model ?? '';
  setModelSelect.value = modelOpts.some(([v]) => v === (a.model ?? '')) ? (a.model ?? '') : '';

  setBackend.value = a.backend ?? 'auto';
  setPrecision.value = a.precision ?? 'auto';
  setKv.value = a.kv_cache_precision ?? 'auto';
  syncDialogPrecisionOptions(a.model ?? '', false);
  if (supportedPrecisionsFor(a.model ?? '').includes(a.precision)) setPrecision.value = a.precision;
  if (supportedKvFor(a.model ?? '').includes(a.kv_cache_precision)) setKv.value = a.kv_cache_precision;
  setContext.value = String(a.context_size ?? 0);
  setThreads.value = String(a.threads ?? 0);
  setDraftTokens.value = String(a.draft_tokens ?? 0);
  const specMode = a.mtp ? 'mtp' : a.prompt_lookup ? 'prompt-lookup' : 'off';
  for (const r of form.querySelectorAll('input[name="spec-mode"]')) r.checked = r.value === specMode;
  for (const ctrl of [setModelSelect, setModel, setBackend, setPrecision, setKv, setContext, setThreads, setDraftTokens,
    ...form.querySelectorAll('input[name="spec-mode"]')]) {
    ctrl.disabled = !state.managed;
  }
  syncDialogPrecisionOptions(a.model ?? '', true);

  fillEffort(setEffort, a.model, state.effective_reasoning_effort ?? a.reasoning_effort ?? '');
  const temp = Number(a.temperature ?? 0.6);
  setTempRange.value = String(temp);
  setTemp.value = String(Number(temp.toFixed(2)));
  setTempValue.textContent = temp.toFixed(2);
  setMaxTokens.value = String(a.max_tokens ?? 16384);

  fillSelect(setPermissions, c.permissions ?? PERMISSION_INFO.map(([m]) => m));
  setPermissions.value = a.permissions ?? 'ask';
  updatePermissionDesc();
  renderGrants(settingsGrants, state.grants ?? []);

  mcpList.replaceChildren();
  const servers = state.mcp_servers ?? [];
  if (!servers.length) {
    mcpList.append(el('p', 'empty', 'No MCP servers configured in agent.yaml.'));
  } else {
    for (const s of servers) {
      const row = el('div', 'mcp-row');
      const info = el('div', 'mcp-info');
      const title = el('div', 'mcp-name', s.name);
      title.append(el('span', 'chip', s.transport));
      if (!s.default_enabled) title.append(el('span', 'chip', 'off by default'));
      info.append(title, el('div', 'mcp-target', s.target));
      const sw = el('label', 'switch');
      const cb = document.createElement('input');
      cb.type = 'checkbox';
      cb.checked = Boolean(s.enabled);
      cb.dataset.mcpServer = s.name;
      sw.append(cb);
      row.append(info, sw);
      mcpList.append(row);
    }
  }

  promptArea.value = a.system_prompt ?? '';
  promptChars.textContent = `${promptArea.value.length.toLocaleString()} chars`;
  updateSaveButtons();
}

function collectPatch() {
  const spec = form.querySelector('input[name="spec-mode"]:checked')?.value ?? 'off';
  const mcp = {};
  for (const cb of mcpList.querySelectorAll('input[data-mcp-server]')) {
    mcp[cb.dataset.mcpServer] = cb.checked;
  }
  const patch = {
    permissions: setPermissions.value,
    reasoning_effort: setEffort.value === currentState?.effective_reasoning_effort
      ? currentState.active.reasoning_effort : setEffort.value,
    temperature: Number(setTemp.value),
    max_tokens: Number(setMaxTokens.value),
    system_prompt: promptArea.value,
    mcp_enabled: mcp,
  };
  if (currentState?.managed) {
    patch.model = setModel.value.trim();
    patch.backend = setBackend.value.trim() || 'auto';
    patch.precision = setPrecision.value;
    patch.kv_cache_precision = setKv.value;
    patch.context_size = Number(setContext.value) || 0;
    patch.threads = Number(setThreads.value) || 0;
    patch.mtp = spec === 'mtp';
    patch.prompt_lookup = spec === 'prompt-lookup';
    patch.draft_tokens = Number(setDraftTokens.value) || 0;
  }
  return patch;
}

function runtimeDirty() {
  if (!currentState?.managed) return false;
  const a = currentState.active;
  const p = collectPatch();
  return p.model !== a.model || p.backend !== a.backend || p.precision !== a.precision ||
    p.kv_cache_precision !== a.kv_cache_precision || p.context_size !== a.context_size ||
    p.threads !== a.threads || p.mtp !== a.mtp || p.prompt_lookup !== a.prompt_lookup ||
    p.draft_tokens !== a.draft_tokens;
}

function updateSaveButtons() {
  const dirty = runtimeDirty() || Boolean(currentState?.runtime_pending);
  saveReloadBtn.hidden = !(currentState?.managed && dirty);
  saveBtn.className = saveReloadBtn.hidden ? 'primary small' : 'ghost small';
}

function selectTab(name) {
  for (const tab of dialog.querySelectorAll('.settings-tabs [role=tab]')) {
    tab.classList.toggle('active', tab.dataset.stab === name);
  }
  for (const panel of dialog.querySelectorAll('.stab-panel')) {
    panel.classList.toggle('active', panel.dataset.stab === name);
  }
}

export function syncSettings(state) {
  if (!state) return;
  if (state.active) {
    currentState = {...(currentState ?? {}), ...state};
  }
  updateTopbarAndComposer(currentState);
  refreshServer().catch(error => notice(error.message, 'error'));
  if (!modelPopover.hidden) renderModelPopover();
  if (!modePopover.hidden) renderModePopover();
  if (dialog.open) populateDialog(currentState);
}

export async function refreshSettings() {
  try {
    const state = await call('settings.get');
    syncSettings(state);
    return state;
  } catch (error) {
    notice(error.message, 'error');
    return null;
  }
}

export async function openSettings(tab = 'runtime') {
  closePopovers();
  const state = await refreshSettings();
  if (!state) return;
  selectTab(tab);
  populateDialog(state);
  dialog.returnValue = '';
  dialog.showModal();
  call('tools.list').then(res => {
    loadedTools = res.tools ?? [];
    renderToolsInventory();
  }).catch(() => {
    loadedTools = [];
    renderToolsInventory();
  });
}

async function saveDialog(applyNow) {
  try {
    const patch = collectPatch();
    const res = await call('settings.update', {patch, apply_now: applyNow});
    syncSettings(res);
    dialog.close('saved');
    const suffix = res.reloaded ? ' and reloaded server'
      : res.runtime_changed && res.managed ? ' (runtime change applies on next turn or reload)' : '';
    notice(`Settings saved${suffix}.`, 'session');
    if (res.warning) notice(`Warning: ${res.warning}`, 'warning');
  } catch (error) {
    notice(`Settings not saved: ${error.message}`, 'error');
  }
}

// Event wiring
document.getElementById('open-settings').addEventListener('click', () => openSettings('runtime'));
document.getElementById('settings-close-x').addEventListener('click', () => dialog.close('cancel'));
document.getElementById('model-more-settings').addEventListener('click', () => openSettings('runtime'));

for (const tab of dialog.querySelectorAll('.settings-tabs [role=tab]')) {
  tab.addEventListener('click', () => selectTab(tab.dataset.stab));
}

setModelSelect.addEventListener('change', () => {
  setModel.value = setModelSelect.value;
  syncDialogPrecisionOptions(setModel.value.trim(), true);
  syncDialogEffort(setModel.value.trim());
  updateSaveButtons();
});
setModel.addEventListener('change', () => {
  syncDialogPrecisionOptions(setModel.value.trim(), true);
  syncDialogEffort(setModel.value.trim());
  updateSaveButtons();
});
quickPrecision.addEventListener('change', async () => {
  try {
    const res = await call('settings.update', {patch: {precision: quickPrecision.value}, apply_now: true});
    syncSettings(res);
    notice(`Weight precision: ${res.active.precision}${res.reloaded ? ' (reloaded)' : ''}.`, 'session');
  } catch (error) {
    notice(`Precision update failed: ${error.message}`, 'error');
    renderModelPopover();
  }
});
quickKv.addEventListener('change', async () => {
  try {
    const res = await call('settings.update', {patch: {kv_cache_precision: quickKv.value}, apply_now: true});
    syncSettings(res);
    notice(`KV cache precision: ${res.active.kv_cache_precision}${res.reloaded ? ' (reloaded)' : ''}.`, 'session');
  } catch (error) {
    notice(`KV cache update failed: ${error.message}`, 'error');
    renderModelPopover();
  }
});
for (const ctrl of [setModel, setBackend, setPrecision, setKv, setContext, setThreads, setDraftTokens,
  ...form.querySelectorAll('input[name="spec-mode"]')]) {
  ctrl.addEventListener('input', updateSaveButtons);
  ctrl.addEventListener('change', updateSaveButtons);
}

setTempRange.addEventListener('input', () => {
  setTemp.value = setTempRange.value;
  setTempValue.textContent = Number(setTempRange.value).toFixed(2);
});
setTemp.addEventListener('input', () => {
  const v = Math.min(2, Math.max(0, Number(setTemp.value) || 0));
  setTempRange.value = String(v);
  setTempValue.textContent = v.toFixed(2);
});
setPermissions.addEventListener('change', updatePermissionDesc);
toolsFilter.addEventListener('input', renderToolsInventory);
promptArea.addEventListener('input', () => { promptChars.textContent = `${promptArea.value.length.toLocaleString()} chars`; });

document.getElementById('settings-default-prompt').addEventListener('click', () => {
  if (!currentState?.defaults) return;
  promptArea.value = currentState.defaults.system_prompt ?? '';
  promptChars.textContent = `${promptArea.value.length.toLocaleString()} chars`;
});

document.getElementById('settings-reset-all').addEventListener('click', async () => {
  try {
    const res = await call('settings.reset', {apply_now: false});
    syncSettings(res);
    populateDialog(res);
    notice('Restored all settings to defaults.', 'session');
  } catch (error) {
    notice(error.message, 'error');
  }
});

reloadBtn.addEventListener('click', async () => {
  try {
    await call('server.reload');
    notice('Background inference server reloaded.', 'session');
  } catch (error) {
    notice(`Reload failed: ${error.message}`, 'error');
  }
});
modelReloadBtn.addEventListener('click', async () => {
  closePopovers();
  try {
    await call('server.reload');
    notice('Background inference server reloaded.', 'session');
  } catch (error) {
    notice(`Reload failed: ${error.message}`, 'error');
  }
});

form.addEventListener('submit', event => {
  if (event.submitter?.value === 'cancel') return;
  event.preventDefault();
  saveDialog(false);
});
saveReloadBtn.addEventListener('click', () => saveDialog(true));

// Topbar popovers
modelBtn.addEventListener('click', async event => {
  event.stopPropagation();
  const opening = modelPopover.hidden;
  closePopovers();
  if (!opening) return;
  modelPopover.hidden = false;
  modelSearch.value = '';
  await refreshSettings();
  renderModelPopover();
  modelSearch.focus();
});

modelSearch.addEventListener('input', renderModelPopover);
modelSearch.addEventListener('keydown', event => {
  if (event.key === 'Enter' && modelSearch.value.trim()) {
    event.preventDefault();
    const first = modelList.querySelector('.popover-item');
    if (first) first.click();
    else switchModel(modelSearch.value.trim());
  } else if (event.key === 'Escape') {
    closePopovers();
  }
});

modeBadge.addEventListener('click', async event => {
  event.stopPropagation();
  const opening = modePopover.hidden;
  closePopovers();
  if (!opening) return;
  modePopover.hidden = false;
  await refreshSettings();
  renderModePopover();
});

document.addEventListener('click', event => {
  if (!modelPopover.hidden && !modelPopover.contains(event.target) && !modelBtn.contains(event.target))
    modelPopover.hidden = true;
  if (!modePopover.hidden && !modePopover.contains(event.target) && !modeBadge.contains(event.target))
    modePopover.hidden = true;
});

document.addEventListener('keydown', event => {
  if (event.key === 'Escape') closePopovers();
  if ((event.ctrlKey || event.metaKey) && event.key === ',') {
    event.preventDefault();
    if (dialog.open) dialog.close('cancel');
    else openSettings('runtime');
  }
});

// Composer quick controls (instant, persisted)
quickEffort.addEventListener('change', async () => {
  try {
    const res = await call('settings.update', {patch: {reasoning_effort: quickEffort.value}, apply_now: false});
    syncSettings(res);
    notice(`Reasoning effort: ${quickEffort.value || 'default'}.`, 'context');
  } catch (error) {
    notice(error.message, 'error');
    if (currentState) updateTopbarAndComposer(currentState);
  }
});

quickTemp.addEventListener('change', async () => {
  try {
    const res = await call('settings.update', {patch: {temperature: Number(quickTemp.value)}, apply_now: false});
    syncSettings(res);
    notice(`Temperature: ${Number(quickTemp.value).toFixed(2)}.`, 'context');
  } catch (error) {
    notice(error.message, 'error');
    if (currentState) updateTopbarAndComposer(currentState);
  }
});

on('settings_changed', state => syncSettings(state));
on('grants_changed', () => refreshSettings());

