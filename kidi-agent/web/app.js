import {call, connect, on, subscribe} from './rpc.js';
import {notice, renderHistory, setBusy} from './chat.js';
import {filesChanged} from './editor.js';
import {newChat, refreshChanges, refreshFiles, refreshJobs, refreshSessions, setTitle} from './sidebar.js';
import './terminal.js';
import './theme.js';
import {enableSplitters} from './liteapp/ide/splitters.mjs';
import './layout.js';
import {refreshSettings, syncSettings} from './settings.js';
import {setupSpeech} from './speech.js';

const phase = document.getElementById('status-phase');
const contextWrap = document.getElementById('status-context-wrap');
const contextFill = document.getElementById('status-context-fill');
const contextText = document.getElementById('status-context');
let phaseTimer = null;
let phaseStarted = 0;
let phaseTool = false;

function showStatus(status) {
  if (!status) return;
  document.getElementById('status-model').textContent = (status.model ?? '').split('/').pop();
  const context = status.context;
  if (context?.context_tokens) {
    const pct = Math.min(100, 100 * context.prompt_tokens / context.context_tokens);
    contextWrap.hidden = false;
    contextFill.style.width = `${pct.toFixed(1)}%`;
    contextFill.className = 'context-fill' + (pct >= 85 ? ' danger' : pct >= 65 ? ' warn' : '');
    contextText.textContent = `${pct.toFixed(1)}% · ${context.prompt_tokens.toLocaleString()}/${context.context_tokens.toLocaleString()}`;
  } else {
    contextWrap.hidden = true;
    contextText.textContent = '';
  }
  const speed = status.speed;
  document.getElementById('status-speed').textContent = !speed ? ''
    : `${speed.tokens_per_second.toFixed(1)} tok/s` +
      (speed.decode_only ? ` · prefill ${speed.prefill_seconds.toFixed(1)}s` : '');
}

function showPhase(text, running, tool = false) {
  const continuing = phaseTimer !== null && !tool && !phaseTool;
  clearInterval(phaseTimer);
  if (!running) {
    phaseTimer = null;
    phase.textContent = text ?? '';
    phase.classList.remove('running');
    return;
  }
  if (!continuing) phaseStarted = performance.now();
  phaseTool = tool;
  phase.classList.add('running');
  const update = () => { phase.textContent = `${text} ${((performance.now() - phaseStarted) / 1000).toFixed(1)}s`; };
  update();
  phaseTimer = setInterval(update, 100);
}

function banner(text, action) {
  const element = document.getElementById('banner');
  element.replaceChildren(text);
  if (action) {
    const button = document.createElement('button');
    button.className = 'primary small';
    button.textContent = action[0];
    button.addEventListener('click', action[1]);
    element.append(' ', button);
  }
  element.hidden = false;
}

// Subscribing delivers a "sync" event (the conversation and whether a turn is running) and then replays the running
// turn, so the page draws a consistent state whenever it connects.
let synced = null;
on('sync', state => {
  renderHistory(state.messages);
  setBusy(state.busy);
  synced?.(state);
  synced = null;
});

async function synchronize(info) {
  info ??= await call('app.info');
  showStatus(info.status);
  const state = new Promise(resolve => { synced = resolve; });
  subscribe();
  return state;
}

async function start() {
  enableSplitters();
  try {
    await connect({
      onClosed: () => banner('Connection lost. Reconnecting…'),
      onReconnected: async () => {
        document.getElementById('banner').hidden = true;
        await synchronize();
      },
    });
  } catch {
    banner('Cannot reach the agent. Open the link printed by `kidi agent --web` (it works once per server).');
    return;
  }
  on('status', status => {
    showStatus(status);
    if (status.phase === 'Ready' || status.phase === 'Stopped' || status.phase === 'Server stopped')
      showPhase(status.phase, false);
  });
  on('busy', ({phase: text, tool}) => showPhase(text, true, tool));
  on('user', ({text}) => { if (document.getElementById('chat-title').textContent === 'New conversation') setTitle(text); });
  on('idle', () => showPhase('', false));
  on('done', result => {
    showStatus(result.status);
    showPhase(result.ok ? 'Ready' : 'Stopped', false);
    refreshChanges();
    refreshJobs();
  });
  on('tool', () => refreshJobs());
  on('tool_result', () => refreshJobs());
  on('files_changed', ({paths, source}) => {
    filesChanged(paths);
    refreshFiles();
    if (source === 'agent' || source === 'editor') refreshChanges();
  });
  const info = await call('app.info');
  document.title = `${info.name} — Kidi Agent`;
  const workspace = document.getElementById('workspace-name');
  workspace.textContent = info.name;
  workspace.title = info.workspace;
  if (info.settings) syncSettings({...info.settings, grants: info.grants ?? []});
  setupSpeech(info.speech, text => notice(text, 'error'));
  showStatus(info.status);
  const history = await synchronize(info);
  if (!history.messages.length && !history.busy)
    notice(`Workspace ${info.workspace} · permissions: ${info.mode}. Type /help for commands or press Ctrl+, for Settings.`, 'session');
  document.getElementById('new-chat').addEventListener('click', newChat);
  document.getElementById('status-compact').addEventListener('click', async () => {
    try {
      setBusy(true);
      await call('chat.compact');
    } catch (error) {
      setBusy(false);
      notice(error.message, 'error');
    }
  });
  await refreshFiles();
  refreshChanges();
  refreshJobs();
  refreshSessions();
  refreshSettings();
  document.getElementById('prompt').focus();
}

start();
