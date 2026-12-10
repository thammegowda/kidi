import {call, on} from './rpc.js';
import {endStreaming, renderMarkdown, renderStreamingMarkdown} from './liteapp/markdown/markdown.mjs';
import {openDiff, openFile, showDiff, unifiedDiff} from './editor.js';
import {hasImages, setupAttachments, takeImages} from './attachments.js';
import {readAloudButton} from './speech.js';

const messages = document.getElementById('messages');
const prompt = document.getElementById('prompt');
const sendButton = document.getElementById('send');
const stopButton = document.getElementById('stop');

let turn = null;     // the assistant block of the running turn
let segment = null;  // the reply being streamed inside it
const toolCards = new Map();
const draftTools = new Map();
const approvals = new Map();
let busy = false;
let renderPending = new Set();

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function nearBottom() {
  return messages.scrollHeight - messages.scrollTop - messages.clientHeight < 80;
}

function append(node) {
  const follow = nearBottom();
  messages.append(node);
  if (follow) messages.scrollTop = messages.scrollHeight;
  return node;
}

function scrollIfFollowing(follow) {
  if (follow) messages.scrollTop = messages.scrollHeight;
}

// Coalesces Markdown re-rendering of streamed text to one pass per frame.
function scheduleRender(target) {
  renderPending.add(target);
  if (renderPending.size > 1) return;
  requestAnimationFrame(() => {
    const follow = nearBottom();
    for (const item of renderPending) {
      if (item.kind === 'answer') renderStreamingMarkdown(item.body, item.text);
      else if (item.kind === 'draft_tool') renderDraftTool(item);
      else item.body.textContent = item.text;
    }
    renderPending = new Set();
    scrollIfFollowing(follow);
  });
}

export function setBusy(value) {
  busy = value;
  sendButton.hidden = value;
  stopButton.hidden = !value;
  prompt.placeholder = value ? 'Kidi is working… (Stop to interrupt)' : 'Ask Kidi… (/ for commands)';
  document.body.classList.toggle('busy', value);
}

function userMessage(text, images = []) {
  const node = element('div', 'message user');
  const bubble = element('div', 'bubble', text);
  if (images.length) {
    const gallery = element('div', 'images');
    for (const url of images) {
      const image = document.createElement('img');
      image.src = url;
      image.alt = 'Attached image';
      gallery.append(image);
    }
    bubble.prepend(gallery);
  }
  node.append(bubble);
  append(node);
}

function startTurn() {
  turn = append(element('div', 'message assistant'));
  segment = null;
  return turn;
}

function ensureTurn() {
  return turn ?? startTurn();
}

function newSegment() {
  const container = ensureTurn();
  segment = {
    thinking: null,
    answer: null,
    node: container.appendChild(element('div', 'segment')),
  };
  return segment;
}

function thinkingBlock(target, text, {open = false} = {}) {
  const details = element('details', 'thinking');
  details.open = open;
  const summary = element('summary', '', 'Thinking');
  const body = element('div', 'thinking-body');
  details.append(summary, body);
  target.node.prepend(details);
  target.thinking = {kind: 'thinking', body, text, details, summary};
  body.textContent = text;
  return target.thinking;
}

function answerBlock(target, text) {
  const body = element('div', 'markdown');
  target.node.append(body, readAloudButton(body));
  target.answer = {kind: 'answer', body, text};
  renderMarkdown(body, text);
  return target.answer;
}

function onDelta({text, thinking}) {
  if (!segment) newSegment();
  if (thinking) {
    const block = segment.thinking ?? thinkingBlock(segment, '', {open: true});
    block.text += text;
    block.summary.textContent = 'Thinking…';
    scheduleRender(block);
  } else {
    if (segment.thinking) {
      segment.thinking.details.open = false;
      segment.thinking.summary.textContent = 'Thinking';
    }
    const block = segment.answer ?? answerBlock(segment, '');
    block.text += text;
    scheduleRender(block);
  }
}

function onReply(reply) {
  clearDraftTools();
  const target = segment ?? newSegment();
  if (!reply.streamed_reasoning && reply.reasoning_content) thinkingBlock(target, reply.reasoning_content);
  if (target.thinking) {
    target.thinking.details.open = false;
    target.thinking.summary.textContent = 'Thinking';
  }
  if (!reply.streamed_content && reply.content) answerBlock(target, reply.content);
  // The streamed text is complete: render it once more as a whole, including its last line.
  else if (target.answer) {
    renderPending.delete(target.answer);
    endStreaming(target.answer.body);
    renderMarkdown(target.answer.body, target.answer.text);
  }
  segment = null;
}

function describe(name, args) {
  if (!args || typeof args !== 'object') return String(args ?? '');
  if (typeof args.command === 'string') return '$ ' + args.command;
  if (typeof args.path === 'string') {
    const suffix = args.append ? ' (append)' : args.offset ? ` @${args.offset}` : '';
    return args.path + suffix;
  }
  return JSON.stringify(args);
}

// Decodes a JSON string literal starting just after its opening quote; tolerates an unfinished tail.
function decodePartialJsonString(raw, start) {
  let out = '';
  let i = start;
  while (i < raw.length) {
    const ch = raw[i++];
    if (ch === '"') return {value: out, closed: true, end: i};
    if (ch !== '\\') {
      out += ch;
      continue;
    }
    if (i >= raw.length) break;
    const esc = raw[i++];
    if (esc === 'n') out += '\n';
    else if (esc === 'r') out += '\r';
    else if (esc === 't') out += '\t';
    else if (esc === '"' || esc === '\\' || esc === '/') out += esc;
    else if (esc === 'b') out += '\b';
    else if (esc === 'f') out += '\f';
    else if (esc === 'u') {
      if (i + 4 > raw.length) break;
      const code = Number.parseInt(raw.slice(i, i + 4), 16);
      if (!Number.isNaN(code)) out += String.fromCharCode(code);
      i += 4;
    } else {
      out += esc;
    }
  }
  return {value: out, closed: false, end: i};
}

// Extracts readable fields (path, append, content/new_text/command) from a partial tool-call stream.
function parsePartialTool(raw) {
  const result = {path: '', append: false, preview: '', previewField: ''};
  const jsonString = key => {
    const match = new RegExp(`"${key}"\\s*:\\s*"`).exec(raw);
    return match ? decodePartialJsonString(raw, match.index + match[0].length) : null;
  };
  const xmlParam = key => {
    const open = `<parameter=${key}>`;
    const start = raw.indexOf(open);
    if (start < 0) return null;
    const from = start + open.length;
    const end = raw.indexOf('</parameter>', from);
    const value = (end < 0 ? raw.slice(from) : raw.slice(from, end)).replace(/^\n/, '');
    return {value, closed: end >= 0};
  };
  const path = jsonString('path') ?? xmlParam('path');
  if (path?.closed) result.path = path.value;
  result.append = /"append"\s*:\s*true\b|<parameter=append>\s*true\b/.test(raw);
  for (const key of ['content', 'new_text', 'command']) {
    const field = jsonString(key) ?? xmlParam(key);
    if (field) {
      result.preview = field.value;
      result.previewField = key;
      break;
    }
  }
  return result;
}

function formatBytes(bytes) {
  return bytes < 1024 ? `${bytes} B` : `${(bytes / 1024).toFixed(1)} KB`;
}

function renderDraftTool(entry) {
  const parsed = parsePartialTool(entry.raw);
  entry.label.textContent = entry.name || 'tool';
  const parts = [];
  if (parsed.path) parts.push(parsed.path + (parsed.append ? ' (append)' : ''));
  if (parsed.preview) {
    const lines = parsed.preview.split('\n').length;
    parts.push(`${lines} ${lines === 1 ? 'line' : 'lines'}`);
  } else {
    parts.push('generating…');
  }
  parts.push(formatBytes(entry.raw.length));
  entry.detail.textContent = parts.join(' · ');

  const text = parsed.preview || entry.raw;
  const shown = text.length > 8000 ? '…\n' + text.slice(-8000) : text;
  const atBottom = entry.body.scrollHeight - entry.body.scrollTop - entry.body.clientHeight < 40;
  entry.body.textContent = shown;
  if (atBottom) entry.body.scrollTop = entry.body.scrollHeight;
}

function clearDraftTools() {
  for (const entry of draftTools.values()) {
    clearInterval(entry.interval);
    renderPending.delete(entry);
    entry.card.remove();
  }
  draftTools.clear();
}

function onToolDelta({index, name, text}) {
  if (segment?.thinking) {
    segment.thinking.details.open = false;
    segment.thinking.summary.textContent = 'Thinking';
  }
  segment = null;
  let entry = draftTools.get(index);
  if (!entry) {
    const card = element('details', 'tool drafting');
    card.open = true;
    const summary = element('summary');
    const status = element('span', 'tool-status running');
    const label = element('span', 'tool-name', name || 'tool');
    const detail = element('span', 'tool-detail', 'generating…');
    const timer = element('span', 'tool-time', '0.0s');
    summary.append(status, label, detail, timer);
    const wrap = element('div', 'tool-body');
    const body = element('pre', 'tool-stream');
    wrap.append(body);
    card.append(summary, wrap);
    entry = {
      kind: 'draft_tool',
      card,
      label,
      detail,
      timer,
      body,
      name: name || '',
      raw: '',
      started: performance.now(),
      interval: null,
    };
    entry.interval = setInterval(() => {
      entry.timer.textContent = ((performance.now() - entry.started) / 1000).toFixed(1) + 's';
    }, 100);
    draftTools.set(index, entry);
    const follow = nearBottom();
    ensureTurn().append(card);
    scrollIfFollowing(follow);
  }
  if (name) entry.name = name;
  if (text) entry.raw += text;
  scheduleRender(entry);
}

function toolCard(id, name, args, {done = false, result = '', error = false} = {}) {
  const card = element('details', 'tool');
  const summary = element('summary');
  const status = element('span', 'tool-status running');
  const label = element('span', 'tool-name', name);
  const detail = element('span', 'tool-detail', describe(name, args).split('\n')[0]);
  const timer = element('span', 'tool-time');
  summary.append(status, label, detail, timer);
  const body = element('div', 'tool-body');
  if (typeof args?.command === 'string' && args.command.includes('\n')) body.append(element('pre', 'tool-args', args.command));
  if (typeof args?.content === 'string' && typeof args?.path === 'string') {
    const actions = element('div', 'tool-actions');
    const view = element('button', 'ghost small', 'View change');
    view.type = 'button';
    view.addEventListener('click', event => { event.preventDefault(); openDiff(args.path, 'session'); });
    const open = element('button', 'ghost small', 'Open file');
    open.type = 'button';
    open.addEventListener('click', event => { event.preventDefault(); openFile(args.path); });
    actions.append(view, open);
    body.append(actions);
  } else if (typeof args?.path === 'string' && name === 'read_file') {
    const open = element('button', 'ghost small', 'Open file');
    open.type = 'button';
    open.addEventListener('click', event => { event.preventDefault(); openFile(args.path); });
    body.append(open);
  }
  const output = element('pre', 'tool-output');
  body.append(output);
  card.append(summary, body);
  const entry = {card, status, output, timer, started: performance.now(), interval: null};
  toolCards.set(id, entry);
  if (done) finishTool(entry, result, error, false);
  else entry.interval = setInterval(() => {
    entry.timer.textContent = ((performance.now() - entry.started) / 1000).toFixed(1) + 's';
  }, 100);
  return card;
}

function formatResult(content) {
  try {
    const value = JSON.parse(content);
    if (value && typeof value === 'object' && 'output' in value) {
      const lines = [];
      if (value.output) lines.push(value.output.replace(/\n$/, ''));
      lines.push(`exit ${value.exit_code}${value.timed_out ? ' (timed out)' : ''}${value.truncated ? ' (truncated)' : ''}`);
      return lines.join('\n');
    }
    if (value && typeof value === 'object' && 'error' in value) return value.error;
    if (value && typeof value === 'object' && 'content' in value) return value.content;
    if (Array.isArray(value)) return value.join('\n');
  } catch {}
  return content;
}

function finishTool(entry, content, error, timed = true) {
  clearInterval(entry.interval);
  entry.interval = null;
  entry.status.className = 'tool-status ' + (error ? 'failed' : 'done');
  if (!timed) entry.timer.textContent = '';
  entry.output.textContent = formatResult(content);
  if (error) entry.card.open = true;
}

function onTool({id, name, arguments: args}) {
  clearDraftTools();
  segment = null;
  ensureTurn().append(toolCard(id, name, args));
  scrollIfFollowing(nearBottom());
}

function onToolResult({id, content, error}) {
  const entry = toolCards.get(id);
  if (entry) finishTool(entry, content, error);
}

function onApproval(payload) {
  const card = element('div', 'approval');
  card.append(element('div', 'approval-title', `Allow ${payload.tool}?`));
  const args = payload.arguments ?? {};
  if (payload.diff) {
    const header = element('div', 'approval-detail',
      `${payload.diff.exists ? 'Edit' : 'Create'} ${payload.diff.path}`);
    const preview = element('div', 'approval-diff');
    card.append(header, preview);
    requestAnimationFrame(() => unifiedDiff(preview, payload.diff.path, payload.diff.old, payload.diff.new));
    const full = element('button', 'ghost small', 'Open side by side');
    full.type = 'button';
    full.addEventListener('click', () => showDiff(payload.diff.path,
      {old: payload.diff.old, new: payload.diff.new, label: 'proposed change'}, {title: 'Proposed by the agent'}));
    card.append(full);
  } else {
    card.append(element('pre', 'approval-args', typeof args.command === 'string'
      ? '$ ' + args.command : JSON.stringify(args, null, 2)));
  }
  if (payload.unsandboxed)
    card.append(element('div', 'approval-warning',
      'Runs as your user, unsandboxed. "Always this session" allows any command.'));
  const buttons = element('div', 'approval-buttons');
  for (const [label, decision, style] of [['Allow', 'once', 'primary'], ['Always this session', 'session', ''],
    ['Deny', 'deny', 'danger']]) {
    const button = element('button', style, label);
    button.type = 'button';
    button.addEventListener('click', () => call('approval.respond', {id: payload.id, decision}).catch(() => {}));
    buttons.append(button);
  }
  card.append(buttons);
  approvals.set(payload.id, {card, payload});
  ensureTurn().append(card);
  messages.scrollTop = messages.scrollHeight;
}

// An answered approval shrinks to one line so the conversation stays compact.
function onApprovalDone({id, decision}) {
  const entry = approvals.get(id);
  if (!entry) return;
  approvals.delete(id);
  const {card, payload} = entry;
  const allowed = decision === 'allow';
  const label = allowed ? 'Allowed' : decision === 'deny' ? 'Denied' : 'Cancelled';
  card.className = `approval resolved ${allowed ? 'allowed' : 'refused'}`;
  card.replaceChildren(
    element('span', 'approval-mark', allowed ? '✓' : '✗'),
    element('span', 'approval-result', label),
    element('span', 'tool-name', payload.tool),
    element('span', 'tool-detail', payload.diff ? payload.diff.path : describe(payload.tool, payload.arguments)));
}

export function notice(text, kind = 'info') {
  const node = element('div', `notice ${kind}`, text);
  if (turn) turn.append(node);
  else append(node);
}

// A tool needs a service connected: Connect signs in through the browser and the tool call resumes on its own.
const setups = new Map();

function onSetup(payload) {
  const card = element('div', 'approval');
  card.append(element('div', 'approval-title', `Connect ${payload.service}?`),
    element('div', 'approval-detail', `${payload.tool} needs it: ${payload.reason}.`));
  const status = element('div', 'approval-detail');
  const buttons = element('div', 'approval-buttons');
  const connect = element('button', 'primary', `Connect ${payload.service}`);
  const later = element('button', '', 'Not now');
  for (const button of [connect, later]) button.type = 'button';
  const entry = {card, payload, status, tab: null};
  connect.addEventListener('click', () => {
    // A tab opened inside the click is allowed by popup blockers; it is pointed at the sign-in page once known.
    entry.tab = window.open('', '_blank');
    if (entry.tab) entry.tab.opener = null;
    buttons.remove();
    status.textContent = 'Opening the sign-in page…';
    call('setup.respond', {id: payload.id, decision: 'connect', origin: location.origin}).catch(error => {
      status.textContent = error.message;
      entry.tab?.close();
    });
  });
  later.addEventListener('click', () => call('setup.respond', {id: payload.id, decision: 'decline'}).catch(() => {}));
  buttons.append(connect, later);
  card.append(buttons, status);
  setups.set(payload.id, entry);
  ensureTurn().append(card);
  messages.scrollTop = messages.scrollHeight;
}

function onSetupOpen({id, url}) {
  const entry = setups.get(id);
  if (!entry) return;
  if (entry.tab && !entry.tab.closed) entry.tab.location = url;
  const link = element('a', '', 'sign-in page');
  link.href = url;
  link.target = '_blank';
  link.rel = 'noopener';
  entry.status.replaceChildren(`Finish signing in to ${entry.payload.service} in the `, link,
    ' that opened; this continues on its own.');
}

function onSetupDone({id, decision}) {
  const entry = setups.get(id);
  if (!entry) return;
  setups.delete(id);
  const signedIn = decision === 'returned';
  entry.card.className = `approval resolved ${signedIn ? 'allowed' : 'refused'}`;
  entry.card.replaceChildren(
    element('span', 'approval-mark', signedIn ? '✓' : '✗'),
    element('span', 'approval-result', signedIn ? 'Signed in to' : decision === 'declined' ? 'Not connected:' : 'Cancelled:'),
    element('span', 'tool-name', entry.payload.service));
}

function onDone(result) {
  clearDraftTools();
  for (const entry of toolCards.values()) if (entry.interval) finishTool(entry, '', true);
  // The session already reported the failure as a notice; only cancellations need saying.
  if (!result.ok && /^cancelled|approval cancelled/.test(result.error ?? '')) notice('Stopped.', 'warning');
  turn = null;
  segment = null;
  setBusy(false);
}

// Draws a saved conversation: user messages, replies with their reasoning and tool calls, and tool results.
export function renderHistory(history) {
  clearDraftTools();
  messages.replaceChildren();
  toolCards.clear();
  const results = new Map(history.filter(item => item.role === 'tool').map(item => [item.tool_call_id, item.content]));
  turn = null;
  for (const message of history) {
    if (message.role === 'user') {
      userMessage(message.content, message.images);
      turn = null;
    } else if (message.role === 'assistant') {
      const target = newSegment();
      if (message.reasoning_content) thinkingBlock(target, message.reasoning_content);
      if (message.content) answerBlock(target, message.content);
      for (const call of message.tool_calls ?? []) {
        const result = results.get(call.id);
        let failed = false;
        try { failed = 'error' in JSON.parse(result ?? '{}'); } catch {}
        turn.append(toolCard(call.id, call.name, call.arguments, {done: true, result: result ?? '', error: failed}));
      }
    }
  }
  turn = null;
  segment = null;
  messages.scrollTop = messages.scrollHeight;
}

export function clear() {
  clearDraftTools();
  messages.replaceChildren();
  turn = null;
  segment = null;
}

const SLASH_COMMANDS = [
  {cmd: '/model', insert: '/model ', desc: 'Open model picker or switch live (/model @owner/model)'},
  {cmd: '/settings', insert: '/settings', desc: 'Open Settings dialog (or /settings show to print)'},
  {cmd: '/set', insert: '/set ', desc: 'Change and save a setting (/set effort high, /set mcp.playwright off)'},
  {cmd: '/reload', insert: '/reload', desc: 'Reload managed background inference server'},
  {cmd: '/server', insert: '/server', desc: 'Show inference server status and resource usage'},
  {cmd: '/server-stop', insert: '/server-stop', desc: 'Stop shared inference server'},
  {cmd: '/reset-settings', insert: '/reset-settings', desc: 'Restore one setting or all settings to defaults'},
  {cmd: '/permissions', insert: '/permissions ', desc: 'Show/switch permission mode or /permissions reset'},
  {cmd: '/tools', insert: '/tools', desc: 'List active tools and their access levels'},
  {cmd: '/jobs', insert: '/jobs', desc: 'List background shell jobs'},
  {cmd: '/job-stop', insert: '/job-stop ', desc: 'Stop a running background job by ID'},
  {cmd: '/context', insert: '/context', desc: 'Show exact prompt and context token counts'},
  {cmd: '/compact', insert: '/compact', desc: 'Summarize older conversation history'},
  {cmd: '/reset', insert: '/reset', desc: 'Clear conversation (keep session approvals)'},
  {cmd: '/new', insert: '/new', desc: 'Start a new conversation'},
  {cmd: '/help', insert: '/help', desc: 'Show all commands'},
];

const HELP = SLASH_COMMANDS.map(c => `${c.cmd.padEnd(16)} ${c.desc}`).join('\n');

const slashMenu = document.getElementById('slash-menu');
let slashMatches = [];
let slashIndex = 0;

function hideSlashMenu() {
  slashMenu.hidden = true;
  slashMatches = [];
  slashIndex = 0;
}

function updateSlashMenu() {
  const value = prompt.value;
  if (!value.startsWith('/') || value.includes('\n') || value.includes(' ')) {
    hideSlashMenu();
    return;
  }
  const needle = value.toLowerCase();
  slashMatches = SLASH_COMMANDS.filter(c => c.cmd.startsWith(needle));
  if (!slashMatches.length) {
    hideSlashMenu();
    return;
  }
  slashIndex = Math.min(slashIndex, slashMatches.length - 1);
  slashMenu.replaceChildren(...slashMatches.map((item, idx) => {
    const row = element('button', 'slash-item' + (idx === slashIndex ? ' selected' : ''));
    row.type = 'button';
    row.append(element('span', 'slash-cmd', item.cmd), element('span', 'slash-desc', item.desc));
    row.addEventListener('mousedown', event => {
      event.preventDefault();
      applySlashChoice(item);
    });
    return row;
  }));
  slashMenu.hidden = false;
}

function applySlashChoice(item) {
  prompt.value = item.insert;
  resize();
  hideSlashMenu();
  prompt.focus();
  if (!item.insert.endsWith(' ')) send();
}

async function command(text) {
  const trimmed = text.trim();
  const [name, ...rest] = trimmed.split(/\s+/);
  try {
    if (name === '/help') return notice(HELP, 'context');
    if (name === '/new') return document.getElementById('new-chat').click();
    if (name === '/settings') {
      if (rest[0] === 'show') {
        const s = await call('settings.get');
        return notice(s.formatted || JSON.stringify(s.active, null, 2), 'context');
      }
      document.getElementById('open-settings').click();
      return;
    }
    if (name === '/model') {
      const target = trimmed.slice(6).trim();
      if (!target) {
        document.getElementById('model-btn').click();
        return;
      }
      const res = await call('settings.update', {key: 'model', value: target, apply_now: true});
      return notice(`Switched model to ${res.active.model || 'default'}${res.reloaded ? ' (loaded)' : ''}.`, 'session');
    }
    if (name === '/set') {
      const space = trimmed.indexOf(' ', 5);
      if (space === -1) return notice('Usage: /set <key> <value>  (or click Settings)', 'warning');
      const key = trimmed.slice(5, space).trim();
      const value = trimmed.slice(space + 1).trim();
      const res = await call('settings.update', {key, value, apply_now: false});
      const tail = res.runtime_changed && res.managed ? ' (applies on next turn, or run /reload)' : '';
      return notice(`Saved ${key}=${value}${tail}.`, 'session');
    }
    if (name === '/reload') {
      await call('server.reload');
      return notice('Background inference server reloaded.', 'session');
    }
    if (name === '/server') {
      const {refreshServer} = await import('./settings.js');
      const status = await refreshServer();
      return notice(JSON.stringify(status, null, 2), 'context');
    }
    if (name === '/server-stop') {
      const {stopServer} = await import('./settings.js');
      return await stopServer();
    }
    if (name === '/reset-settings') {
      const key = rest[0] ?? '';
      const res = await call('settings.reset', {key, apply_now: false});
      const msg = key ? `Restored ${key} to default` : 'Restored all settings to defaults';
      const tail = res.runtime_changed && res.managed ? ' (applies on next turn, or run /reload)' : '';
      return notice(`${msg}${tail}.`, 'session');
    }
    if (name === '/reset') {
      await call('chat.reset');
      clear();
      return notice('Conversation cleared; session approvals unchanged.', 'context');
    }
    if (name === '/compact') {
      setBusy(true);
      return await call('chat.compact');
    }
    if (name === '/context') {
      const usage = await call('chat.context');
      return notice(`${usage.prompt_tokens.toLocaleString()} / ${usage.context_tokens.toLocaleString()} context tokens (including the system prompt and tools)`,
        'context');
    }
    if (name === '/permissions') {
      const arg = rest[0] ?? '';
      if (arg === 'reset') {
        const result = await call('permissions.reset');
        return notice(`Permission mode: ${result.mode}. Session-approved tools: none`, 'context');
      }
      if (arg) {
        const result = await call('permissions.set', {mode: arg});
        return notice(`Permission mode: ${result.active.permissions}.`, 'session');
      }
      const result = await call('permissions.get');
      return notice(`Permission mode: ${result.mode}. Session-approved tools: ${result.grants.join(', ') || 'none'}`,
        'context');
    }
    if (name === '/tools') {
      const res = await call('tools.list');
      const lines = res.tools.map(t => `${t.name.padEnd(20)} [${t.capability}/${t.access}]`);
      return notice(lines.length ? lines.join('\n') : 'No active tools in this permission mode.', 'context');
    }
    if (name === '/jobs') {
      const {jobs} = await call('jobs.list');
      if (!jobs.length) return notice('No jobs.', 'context');
      return notice(jobs.map(j => `#${j.id} [${j.running ? 'running' : `exit ${j.exit_code}`}] ${j.command}`).join('\n'),
        'context');
    }
    if (name === '/job-stop') {
      const id = Number(rest[0]);
      if (!Number.isInteger(id) || id <= 0) return notice('Usage: /job-stop <id>', 'warning');
      await call('jobs.stop', {id});
      return notice(`Stopped job #${id}.`, 'context');
    }
    notice(`Unknown command ${name}. Type /help for commands.`, 'warning');
  } catch (error) {
    setBusy(false);
    notice(error.message, 'error');
  }
}

async function send() {
  hideSlashMenu();
  let text = prompt.value;
  if ((!text.trim() && !hasImages()) || busy) return;
  if (text.trim().startsWith('/') && !hasImages()) {
    prompt.value = '';
    resize();
    return command(text);
  }
  if (!text.trim()) text = 'Describe this image.';
  setBusy(true);
  try {
    const {ensureServer} = await import('./settings.js');
    if (!await ensureServer()) {
      setBusy(false);
      return;
    }
  } catch (error) {
    setBusy(false);
    notice(error.message, 'error');
    return;
  }
  prompt.value = '';
  resize();
  const images = takeImages();
  setBusy(true);
  try {
    await call('chat.send', images.length ? {text, images} : {text});
  } catch (error) {
    setBusy(false);
    notice(error.message, 'error');
  }
}

function resize() {
  prompt.style.height = 'auto';
  prompt.style.height = Math.min(prompt.scrollHeight, 200) + 'px';
}

prompt.addEventListener('input', () => {
  resize();
  updateSlashMenu();
});
prompt.addEventListener('blur', () => setTimeout(hideSlashMenu, 120));
prompt.addEventListener('keydown', event => {
  if (!slashMenu.hidden && slashMatches.length) {
    if (event.key === 'ArrowDown') {
      event.preventDefault();
      slashIndex = (slashIndex + 1) % slashMatches.length;
      updateSlashMenu();
      return;
    }
    if (event.key === 'ArrowUp') {
      event.preventDefault();
      slashIndex = (slashIndex - 1 + slashMatches.length) % slashMatches.length;
      updateSlashMenu();
      return;
    }
    if (event.key === 'Tab') {
      event.preventDefault();
      applySlashChoice(slashMatches[slashIndex]);
      return;
    }
    if (event.key === 'Escape') {
      event.preventDefault();
      hideSlashMenu();
      return;
    }
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
      const exact = slashMatches.find(c => c.cmd === prompt.value.trim());
      if (!exact) {
        event.preventDefault();
        applySlashChoice(slashMatches[slashIndex]);
        return;
      }
    }
  }
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    send();
  }
});
document.getElementById('composer').addEventListener('submit', event => {
  event.preventDefault();
  send();
});
stopButton.addEventListener('click', () => call('chat.cancel').catch(() => {}));

setupAttachments(text => notice(text, 'warning'));

on('user', ({text, images}) => {
  userMessage(text, images);
  startTurn();
  setBusy(true);
});
on('delta', onDelta);
on('tool_delta', onToolDelta);
on('reply', onReply);
on('tool', onTool);
on('tool_result', onToolResult);
on('approval', onApproval);
on('approval_done', onApprovalDone);
on('setup', onSetup);
on('setup_open', onSetupOpen);
on('setup_done', onSetupDone);
on('notice', ({text, kind}) => notice(text, kind));
on('compact', ({started, detail}) => notice(started ? 'Compacting the conversation…' : detail, 'context'));
on('repetition_retry', ({detail}) => {
  clearDraftTools();
  if (segment?.thinking) {
    segment.thinking.details.open = false;
    segment.thinking.summary.textContent = 'Thinking (stopped: repetition loop)';
  }
  segment = null;
  notice(`${detail || 'Repetition loop detected'}; retrying…`, 'warning');
});
on('done', onDone);
