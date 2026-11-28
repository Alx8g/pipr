const dropZone = document.getElementById('dropZone');
const fileInput = document.getElementById('fileInput');
const emptyState = document.getElementById('emptyState');
const archiveList = document.getElementById('archiveList');
const addMore = document.getElementById('addMore');
const addButton = document.getElementById('addButton');

const items = new Map();
const pending = [];
let nextId = 1;
let workerBusy = false;
let activeDecode = null;

let worker;
try {
  worker = new Worker('./worker.js', { type: 'module' });
} catch {
  worker = null;
}

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function formatBytes(bytes) {
  if (!Number.isFinite(bytes)) return 'unknown size';
  if (bytes === 0) return '0 B';
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  let value = bytes;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit += 1;
  }
  const digits = unit === 0 || value >= 10 ? 0 : 1;
  return `${value.toFixed(digits)} ${units[unit]}`;
}

function formatPercent(value) {
  const rounded = value >= 10 ? Math.round(value).toString() : value.toFixed(1);
  return rounded.endsWith('.0') ? rounded.slice(0, -2) : rounded;
}

function compressionLine(rawBytes, archiveBytes) {
  if (rawBytes === 0) return `0 B original, ${formatBytes(archiveBytes)} archive`;
  const change = ((rawBytes - archiveBytes) / rawBytes) * 100;
  let description = 'same size';
  if (change > 0.05) description = `${formatPercent(change)}% smaller`;
  else if (change < -0.05) description = `${formatPercent(Math.abs(change))}% larger`;
  return `${formatBytes(rawBytes)} original, ${formatBytes(archiveBytes)} archive, ${description}`;
}

function stageLabel(stage) {
  switch (stage) {
    case 'reading': return 'Reading archive';
    case 'loading-decoder': return 'Loading decoder';
    case 'deriving-key': return 'Deriving key';
    case 'decrypting': return 'Decrypting';
    case 'decoding': return 'Decoding';
    case 'finishing': return 'Finishing';
    case 'building-zip': return 'Building ZIP';
    default: return 'Working';
  }
}

function statusText(item) {
  switch (item.status) {
    case 'scanning': return 'Checking archive';
    case 'password': return 'Encrypted archive';
    case 'queued': return 'Waiting';
    case 'working': return stageLabel(item.stage);
    case 'done': return item.zipBuilding ? 'Building ZIP' : 'Ready';
    case 'error': return 'Error';
    default: return '';
  }
}

function archiveBaseName(filename) {
  const clean = filename.replace(/\.pipr$/i, '');
  return clean || 'archive';
}

function safeDownloadName(name, fallback) {
  const leaf = String(name || '').split(/[\\/]/).pop().replace(/[\x00-\x1f\x7f]/g, '');
  return leaf || fallback || 'extracted file';
}

function outputName(item) {
  return safeDownloadName(item.meta?.filename, archiveBaseName(item.file.name));
}

function zipName(item) {
  return `${archiveBaseName(item.file.name)}.zip`;
}

function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  anchor.style.display = 'none';
  document.body.append(anchor);
  anchor.click();
  setTimeout(() => {
    anchor.remove();
    URL.revokeObjectURL(url);
  }, 30000);
}

function downloadSingle(item) {
  if (!item.resultBuffer) return;
  downloadBlob(new Blob([item.resultBuffer], { type: 'application/octet-stream' }), outputName(item));
}

function downloadEntry(item, entry) {
  if (!item.resultBuffer || entry.isDir) return;
  if (!Number.isSafeInteger(entry.offset) || !Number.isSafeInteger(entry.size) ||
      entry.offset < 0 || entry.size < 0 || entry.offset + entry.size > item.resultBuffer.byteLength) {
    return;
  }
  const bytes = new Uint8Array(item.resultBuffer, entry.offset, entry.size);
  const fallback = safeDownloadName(entry.path, 'extracted file');
  downloadBlob(new Blob([bytes], { type: 'application/octet-stream' }), fallback);
}

function downloadZip(item) {
  if (!item.zipBuffer) return;
  downloadBlob(new Blob([item.zipBuffer], { type: 'application/zip' }), zipName(item));
}

function requestZip(item) {
  if (!worker) return;
  if (item.zipBuffer) {
    downloadZip(item);
    return;
  }
  if (item.zipBuilding || !item.resultBuffer) return;
  const resultBuffer = item.resultBuffer;
  item.resultBuffer = null;
  item.zipBuilding = true;
  item.zipError = '';
  updateItem(item);
  try {
    worker.postMessage(
      { type: 'buildZip', jobId: item.id, meta: item.meta, resultBuffer },
      [resultBuffer],
    );
  } catch {
    item.resultBuffer = resultBuffer;
    item.zipBuilding = false;
    item.zipError = 'ZIP packaging could not be started.';
    updateItem(item);
  }
}

function progressElement() {
  const line = element('div', 'progress-line');
  line.append(element('span'));
  return line;
}

function populateFileRows(item, list) {
  const fragment = document.createDocumentFragment();
  for (const entry of item.meta.entries) {
    const row = element('li', 'file-row');
    const path = element('span', 'file-path', entry.path);
    path.title = entry.path;
    const size = element('span', 'file-size', entry.isDir ? '' : formatBytes(entry.size));
    row.append(path, size);
    if (entry.isDir) {
      row.append(element('span'));
    } else {
      const button = element('button', 'link-button', 'Download');
      button.type = 'button';
      button.disabled = !item.resultBuffer;
      button.addEventListener('click', () => downloadEntry(item, entry));
      row.append(button);
    }
    fragment.append(row);
  }
  list.append(fragment);
}

function renderSingleResult(item, body) {
  const title = element('div', 'result-title');
  title.append(element('span', 'output-name', outputName(item)));
  const stats = element('p', 'result-stats', compressionLine(item.meta.rawSize, item.file.size));
  const actions = element('div', 'result-actions');
  const button = element('button', 'primary-button', 'Download');
  button.type = 'button';
  button.addEventListener('click', () => downloadSingle(item));
  actions.append(button);
  body.append(title, stats, actions);
}

function renderSolidResult(item, body) {
  const entries = Array.isArray(item.meta.entries) ? item.meta.entries : [];
  const fileCount = entries.filter((entry) => !entry.isDir).length;
  const totalBytes = entries.reduce((sum, entry) => sum + (entry.isDir ? 0 : entry.size), 0);
  const title = element('div', 'result-title');
  title.append(element('span', 'output-name', `${entries.length} entries`));
  const totals = element('p', 'result-stats', `${fileCount} files, ${formatBytes(totalBytes)} total`);
  const savings = element('p', 'result-stats', compressionLine(totalBytes, item.file.size));
  const actions = element('div', 'result-actions');
  const zipButton = element('button', 'primary-button', item.zipBuilding ? 'Building ZIP' : 'Download as ZIP');
  zipButton.type = 'button';
  zipButton.disabled = item.zipBuilding;
  zipButton.addEventListener('click', () => requestZip(item));
  actions.append(zipButton);
  body.append(title, totals, savings, actions);
  if (item.zipError) body.append(element('p', 'error-text', item.zipError));

  const details = element('details', 'file-details');
  const summary = element('summary', '', 'Files');
  const rows = element('ul', 'file-rows');
  details.append(summary, rows);
  details.addEventListener('toggle', () => {
    if (details.open && !details.dataset.loaded) {
      details.dataset.loaded = 'true';
      populateFileRows(item, rows);
    }
  });
  body.append(details);
}

function renderDoneBody(item, body) {
  if (!item.meta) {
    body.append(element('p', 'error-text', 'The decoded result is unavailable.'));
    return;
  }
  if (item.meta.solid) renderSolidResult(item, body);
  else renderSingleResult(item, body);
}

function renderBody(item, body) {
  body.replaceChildren();
  if (item.status === 'scanning' || item.status === 'queued' || item.status === 'working') {
    body.append(progressElement());
  } else if (item.status === 'error') {
    body.append(element('p', 'error-text', item.error || 'The archive could not be opened.'));
  } else if (item.status === 'done') {
    renderDoneBody(item, body);
  }
}

function updateItem(item) {
  const view = item.view;
  if (!view) return;
  view.root.dataset.status = item.status;
  view.name.textContent = item.file.name;
  view.status.textContent = statusText(item);
  view.passwordForm.hidden = item.status !== 'password';
  view.passwordError.textContent = item.passwordError || '';
  const key = [
    item.status,
    item.resultBuffer ? 'result' : 'no-result',
    item.zipBuilding ? 'building' : 'not-building',
    item.zipBuffer ? 'zip' : 'no-zip',
    item.error,
    item.zipError,
  ].join('|');
  if (key !== item.renderKey) {
    item.renderKey = key;
    renderBody(item, view.body);
  }
}

function createView(item) {
  const root = element('article', 'archive');
  const top = element('div', 'archive-top');
  const heading = element('div');
  const name = element('h2', 'archive-name', item.file.name);
  const status = element('p', 'archive-status');
  heading.append(name, status);
  const pill = element('span', 'status-pill');
  pill.setAttribute('aria-hidden', 'true');
  top.append(heading, pill);

  const passwordForm = element('form', 'password-form');
  passwordForm.hidden = true;
  const passwordInput = element('input', 'password-input');
  passwordInput.type = 'password';
  passwordInput.placeholder = 'Password';
  passwordInput.autocomplete = 'off';
  passwordInput.required = true;
  passwordInput.setAttribute('aria-label', `Password for ${item.file.name}`);
  const openButton = element('button', 'primary-button', 'Open');
  openButton.type = 'submit';
  passwordForm.append(passwordInput, openButton);
  passwordForm.addEventListener('submit', (event) => {
    event.preventDefault();
    if (!passwordInput.value) {
      item.passwordError = 'Enter the archive password.';
      updateItem(item);
      return;
    }
    item.passwordError = '';
    enqueueItem(item, passwordInput.value);
  });

  const passwordError = element('p', 'field-error');
  const body = element('div', 'archive-body');
  root.append(top, passwordForm, passwordError, body);
  item.view = { root, name, status, passwordForm, passwordInput, passwordError, body };
  passwordInput.addEventListener('input', () => {
    if (!item.passwordError) return;
    item.passwordError = '';
    updateItem(item);
  });
  return root;
}

function updateLayout() {
  const hasFiles = items.size !== 0;
  dropZone.classList.toggle('has-files', hasFiles);
  addMore.hidden = !hasFiles;
}

function enqueueItem(item, password) {
  if (!worker) {
    item.status = 'error';
    item.error = 'This browser cannot run the decoder.';
    updateItem(item);
    return;
  }
  item.status = 'queued';
  item.stage = '';
  item.error = '';
  updateItem(item);
  pending.push({ item, password });
  pumpQueue();
}

async function pumpQueue() {
  if (!worker || workerBusy) return;
  const next = pending.shift();
  if (!next) return;
  const { item, password } = next;
  workerBusy = true;
  activeDecode = item;
  item.status = 'working';
  item.stage = 'reading';
  updateItem(item);
  try {
    const buffer = await item.file.arrayBuffer();
    worker.postMessage({ type: 'decode', jobId: item.id, buffer, password }, [buffer]);
  } catch {
    workerBusy = false;
    activeDecode = null;
    item.status = 'error';
    item.error = 'The archive could not be read.';
    updateItem(item);
    pumpQueue();
  }
}

function finishDecode(item) {
  if (activeDecode === item) activeDecode = null;
  workerBusy = false;
  pumpQueue();
}

function magicOf(bytes) {
  let value = '';
  for (const byte of bytes) value += String.fromCharCode(byte);
  return value;
}

async function inspectItem(item) {
  try {
    const header = new Uint8Array(await item.file.slice(0, 4).arrayBuffer());
    const magic = magicOf(header);
    if (magic === 'PPRX') {
      item.encrypted = true;
      item.status = 'password';
      updateItem(item);
    } else if (magic === 'PPR2') {
      enqueueItem(item);
    } else {
      item.status = 'error';
      item.error = 'Not a pipr archive.';
      updateItem(item);
    }
  } catch {
    item.status = 'error';
    item.error = 'The archive could not be read.';
    updateItem(item);
  }
}

function addFiles(fileList) {
  const files = Array.from(fileList || []).filter((file) => file && typeof file.arrayBuffer === 'function');
  if (files.length === 0) return;
  for (const file of files) {
    const item = {
      id: nextId,
      file,
      encrypted: false,
      status: 'scanning',
      stage: '',
      error: '',
      passwordError: '',
      resultBuffer: null,
      meta: null,
      zipBuffer: null,
      zipBuilding: false,
      zipError: '',
      autoDownloaded: false,
      renderKey: '',
      view: null,
    };
    nextId += 1;
    items.set(item.id, item);
    archiveList.append(createView(item));
    updateItem(item);
    inspectItem(item);
  }
  updateLayout();
}

function handleWorkerResult(message) {
  const item = items.get(message.jobId);
  if (!item) {
    finishDecode(null);
    return;
  }
  item.resultBuffer = message.data;
  item.meta = message.meta;
  if (item.view) item.view.passwordInput.value = '';
  item.status = 'done';
  item.stage = '';
  item.error = '';
  item.passwordError = '';
  updateItem(item);
  finishDecode(item);
  if (!item.meta?.solid && !item.autoDownloaded) {
    item.autoDownloaded = true;
    setTimeout(() => {
      if (item.status === 'done') downloadSingle(item);
    }, 300);
  }
}

function handleWorkerError(message) {
  const item = items.get(message.jobId);
  if (!item) {
    finishDecode(null);
    return;
  }
  if (message.code === 'wrong-password') {
    item.status = 'password';
    item.passwordError = 'Wrong password or the archive is corrupt.';
    item.error = '';
    updateItem(item);
    setTimeout(() => item.view?.passwordInput.focus(), 0);
  } else {
    item.status = 'error';
    item.error = message.message || 'The archive could not be decoded.';
    updateItem(item);
  }
  finishDecode(item);
}

if (worker) {
  worker.addEventListener('message', (event) => {
    const message = event.data;
    if (!message || typeof message !== 'object') return;
    if (message.type === 'progress') {
      const item = items.get(message.jobId);
      if (!item) return;
      item.stage = message.stage;
      updateItem(item);
    } else if (message.type === 'result') {
      handleWorkerResult(message);
    } else if (message.type === 'error') {
      handleWorkerError(message);
    } else if (message.type === 'zipResult') {
      const item = items.get(message.jobId);
      if (!item) return;
      item.resultBuffer = message.result;
      item.zipBuffer = message.zip;
      item.zipBuilding = false;
      item.zipError = '';
      updateItem(item);
      downloadZip(item);
    } else if (message.type === 'zipError') {
      const item = items.get(message.jobId);
      if (!item) return;
      if (message.result instanceof ArrayBuffer) item.resultBuffer = message.result;
      item.zipBuilding = false;
      item.zipError = message.message || 'The ZIP archive could not be created.';
      updateItem(item);
    }
  });

  worker.addEventListener('error', () => {
    if (activeDecode) {
      activeDecode.status = 'error';
      activeDecode.error = 'The decoder worker stopped unexpectedly.';
      updateItem(activeDecode);
      finishDecode(activeDecode);
    }
  });
} else {
  emptyState.querySelector('.drop-subtitle').textContent = 'This browser cannot run the decoder';
}

function openFilePicker() {
  fileInput.click();
}

fileInput.addEventListener('change', () => {
  addFiles(fileInput.files);
  fileInput.value = '';
});

addButton.addEventListener('click', (event) => {
  event.stopPropagation();
  openFilePicker();
});

dropZone.addEventListener('click', (event) => {
  if (event.target.closest('button, input, summary, a')) return;
  if (items.size === 0 || event.target === dropZone) openFilePicker();
});

dropZone.addEventListener('keydown', (event) => {
  if (document.activeElement !== dropZone) return;
  if (event.key === 'Enter' || event.key === ' ') {
    event.preventDefault();
    openFilePicker();
  }
});

let dragDepth = 0;
dropZone.addEventListener('dragenter', (event) => {
  event.preventDefault();
  dragDepth += 1;
  dropZone.classList.add('dragging');
});

dropZone.addEventListener('dragover', (event) => {
  event.preventDefault();
  event.dataTransfer.dropEffect = 'copy';
  dropZone.classList.add('dragging');
});

dropZone.addEventListener('dragleave', (event) => {
  event.preventDefault();
  dragDepth = Math.max(0, dragDepth - 1);
  if (dragDepth === 0) dropZone.classList.remove('dragging');
});

dropZone.addEventListener('drop', (event) => {
  event.preventDefault();
  dragDepth = 0;
  dropZone.classList.remove('dragging');
  addFiles(event.dataTransfer.files);
});

window.addEventListener('dragover', (event) => event.preventDefault());
window.addEventListener('drop', (event) => event.preventDefault());

if ('serviceWorker' in navigator && window.isSecureContext) {
  navigator.serviceWorker.register('./sw.js').catch(() => {});
}

updateLayout();
