import { CREATE_ENCRYPTED_MEMORY_CAP_BYTES, CREATE_ENCRYPTED_MEMORY_CAP_LABEL, CREATE_MEMORY_CAP_BYTES, CREATE_MEMORY_CAP_LABEL, createFileArchivePath, mergeCreateFiles, recipientNote } from './pipr_creator.js';
import { compressionLine, formatBytes, formatPercent } from './format.js';

const dropZone = document.getElementById('dropZone');
const fileInput = document.getElementById('fileInput');
const createFileInput = document.getElementById('createFileInput');
const createFolderInput = document.getElementById('createFolderInput');
const emptyState = document.getElementById('emptyState');
const archiveList = document.getElementById('archiveList');
const addMore = document.getElementById('addMore');
const addButton = document.getElementById('addButton');
const chooseButton = document.getElementById('chooseButton');
const createOpenButton = document.getElementById('createButton');

const items = new Map();
const pending = [];
let nextId = 1;
let workerBusy = false;
let activeDecode = null;
let creatorWorker = null;
let activeCreate = null;
let createPickerItem = null;
let standaloneCreateId = null;

function createWorkerInstance() {
  try {
    return new Worker('./worker.js', { type: 'module' });
  } catch {
    return null;
  }
}

let worker = createWorkerInstance();

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function compressionStatsElement(rawBytes, archiveBytes) {
  const text = compressionLine(rawBytes, archiveBytes);
  return text ? element('p', 'result-stats', text) : null;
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

function createStageLabel(stage) {
  switch (stage) {
    case 'loading-encoder': return 'Loading compressor';
    case 'reading': return 'Reading files';
    case 'hashing': return 'Hashing files';
    case 'compressing': return 'Compressing';
    case 'encrypting': return 'Encrypting';
    case 'finishing': return 'Finishing';
    default: return 'Creating archive';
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

function blobOutput(value, type) {
  return value instanceof Blob ? value : new Blob([value], { type });
}

function resultByteLength(value) {
  return value instanceof Blob ? value.size : value?.byteLength || 0;
}

function downloadSingle(item) {
  if (!item.resultBuffer) return;
  downloadBlob(blobOutput(item.resultBuffer, 'application/octet-stream'), outputName(item));
}

function downloadEntry(item, entry) {
  if (!item.resultBuffer || entry.isDir) return;
  const length = resultByteLength(item.resultBuffer);
  if (!Number.isSafeInteger(entry.offset) || !Number.isSafeInteger(entry.size) ||
      entry.offset < 0 || entry.size < 0 || entry.offset + entry.size > length) {
    return;
  }
  const bytes = item.resultBuffer instanceof Blob
    ? item.resultBuffer.slice(entry.offset, entry.offset + entry.size, 'application/octet-stream')
    : new Uint8Array(item.resultBuffer, entry.offset, entry.size);
  const fallback = safeDownloadName(entry.path, 'extracted file');
  downloadBlob(blobOutput(bytes, 'application/octet-stream'), fallback);
}

function downloadZip(item) {
  if (!item.zipBuffer) return;
  downloadBlob(blobOutput(item.zipBuffer, 'application/zip'), zipName(item));
}

function droppedPayloadFile(file, path) {
  const archivePath = path || file.webkitRelativePath || file.name;
  return {
    source: file,
    path: archivePath,
    name: file.name,
    size: file.size,
    lastModified: file.lastModified,
    fromDirectory: archivePath.includes('/'),
    arrayBuffer: () => file.arrayBuffer(),
    slice: (start, end) => file.slice(start, end),
  };
}

function readEntryFile(entry) {
  return new Promise((resolve, reject) => entry.file(resolve, reject));
}

function readEntryBatch(reader) {
  return new Promise((resolve, reject) => reader.readEntries(resolve, reject));
}

async function readDirectoryEntries(reader) {
  const entries = [];
  for (;;) {
    const batch = await readEntryBatch(reader);
    if (!batch.length) return entries;
    entries.push(...batch);
  }
}

async function collectDroppedEntry(entry, path, files) {
  if (entry.isFile) {
    const file = await readEntryFile(entry);
    files.push(droppedPayloadFile(file, path));
    return;
  }
  if (!entry.isDirectory) return;
  const reader = entry.createReader();
  const children = await readDirectoryEntries(reader);
  for (const child of children) {
    await collectDroppedEntry(child, `${path}/${child.name}`, files);
  }
}

async function collectDroppedHandle(handle, path, files) {
  if (!handle) return;
  if (handle.kind === 'file' && typeof handle.getFile === 'function') {
    files.push(droppedPayloadFile(await handle.getFile(), path));
    return;
  }
  if (handle.kind !== 'directory' || typeof handle.entries !== 'function') return;
  for await (const [name, child] of handle.entries()) {
    await collectDroppedHandle(child, `${path}/${name}`, files);
  }
}

function snapshotDropItems(dataTransfer) {
  return Array.from(dataTransfer?.items || [])
    .filter((item) => item.kind === 'file')
    .map((item) => {
      let entry = null;
      let file = null;
      let handlePromise = null;
      const getAsEntry = item.webkitGetAsEntry || item.getAsEntry;
      if (typeof getAsEntry === 'function') {
        try {
          entry = getAsEntry.call(item);
        } catch {
          entry = null;
        }
      }
      if (!entry && typeof item.getAsFileSystemHandle === 'function') {
        try {
          handlePromise = Promise.resolve(item.getAsFileSystemHandle()).catch(() => null);
        } catch {
          handlePromise = null;
        }
      }
      try {
        file = item.getAsFile();
      } catch {
        file = null;
      }
      return { entry, file, handlePromise };
    });
}

async function resolveDroppedFiles(dataTransfer) {
  const snapshots = snapshotDropItems(dataTransfer);
  if (!snapshots.some((item) => item.entry || item.handlePromise)) {
    return {
      files: Array.from(dataTransfer?.files || []).map((file) => droppedPayloadFile(file)),
      hadDirectory: false,
    };
  }
  const files = [];
  let hadDirectory = false;
  let unreadableDirectory = false;
  for (const item of snapshots) {
    const collected = [];
    let usedStructuredEntry = false;
    let itemUnreadableDirectory = false;
    if (item.entry) {
      hadDirectory = hadDirectory || Boolean(item.entry.isDirectory);
      try {
        await collectDroppedEntry(item.entry, item.entry.name, collected);
        usedStructuredEntry = true;
      } catch {
        itemUnreadableDirectory = Boolean(item.entry.isDirectory);
      }
    } else if (item.handlePromise) {
      const handle = await item.handlePromise;
      if (handle) {
        hadDirectory = hadDirectory || handle.kind === 'directory';
        try {
          await collectDroppedHandle(handle, handle.name || item.file?.name || 'folder', collected);
          usedStructuredEntry = collected.length !== 0 || handle.kind === 'directory';
        } catch {
          itemUnreadableDirectory = handle.kind === 'directory';
        }
      }
    }
    unreadableDirectory = unreadableDirectory || itemUnreadableDirectory;
    if (collected.length) files.push(...collected);
    if (!usedStructuredEntry && item.file && !itemUnreadableDirectory) {
      files.push(droppedPayloadFile(item.file));
    }
  }
  return { files, hadDirectory, unreadableDirectory };
}

function showDropError(message) {
  openStandaloneCreator();
  const item = standaloneCreateId ? items.get(standaloneCreateId) : null;
  if (!item || item.creator.status === 'working') return;
  item.creator.error = message;
  updateItem(item);
}

async function handleDrop(dataTransfer) {
  const dropped = await resolveDroppedFiles(dataTransfer);
  if (dropped.files.length) {
    addFiles(dropped.files);
    if (dropped.unreadableDirectory) showDropError('Part of the dropped folder could not be read.');
  } else if (dropped.unreadableDirectory) {
    showDropError('This browser could not read the dropped folder. Choose the folder instead.');
  } else if (dropped.hadDirectory) {
    showDropError('The dropped folder is empty.');
  }
}

function newCreatorState() {
  return {
    open: false,
    files: [],
    encrypt: false,
    password: '',
    confirm: '',
    status: 'idle',
    stage: '',
    done: 0,
    total: 0,
    error: '',
    resultBuffer: null,
    archiveParts: null,
    meta: null,
    shareStatus: '',
    showNote: false,
  };
}

function createFileCountLabel(count) {
  return count === 1 ? '1 file' : `${count} files`;
}

function createOutputName(creator) {
  return safeDownloadName(creator.meta?.suggestedName, 'files.pipr');
}

function createProgressText(creator) {
  const label = createStageLabel(creator.stage);
  if (creator.total > 0 && creator.done >= 0) {
    const percent = Math.min(100, Math.max(0, (creator.done / creator.total) * 100));
    return `${label}, ${formatPercent(percent)}%`;
  }
  return label;
}

function updateCreatorProgress(item) {
  const creator = item.creator;
  const body = item.view?.body;
  if (!creator || !body || creator.status !== 'working') return;
  const line = body.querySelector('.create-progress-line');
  const fill = line?.querySelector('span');
  const label = body.querySelector('.create-stage');
  if (label) label.textContent = createProgressText(creator);
  if (!line || !fill) return;
  if (creator.total > 0) {
    const percent = Math.min(100, Math.max(0, (creator.done / creator.total) * 100));
    line.classList.add('determinate');
    fill.style.setProperty('--progress', `${percent}%`);
    line.setAttribute('aria-valuenow', String(Math.round(percent)));
  } else {
    line.classList.remove('determinate');
    fill.style.removeProperty('--progress');
    line.removeAttribute('aria-valuenow');
  }
}

function openCreatePicker(item, input) {
  if (!input || item.creator.status === 'working') return;
  createPickerItem = item;
  input.click();
}

function createPasswordRow(item) {
  const creator = item.creator;
  const row = element('div', 'create-passwords');
  const password = element('input', 'password-input');
  password.type = 'password';
  password.placeholder = 'Password';
  password.autocomplete = 'new-password';
  password.value = creator.password;
  password.setAttribute('aria-label', 'New archive password');
  const confirm = element('input', 'password-input');
  confirm.type = 'password';
  confirm.placeholder = 'Repeat password';
  confirm.autocomplete = 'new-password';
  confirm.value = creator.confirm;
  confirm.setAttribute('aria-label', 'Repeat new archive password');
  password.addEventListener('input', () => {
    creator.password = password.value;
  });
  confirm.addEventListener('input', () => {
    creator.confirm = confirm.value;
  });
  row.append(password, confirm);
  return row;
}

function resetCreatorFiles(item) {
  const creator = item.creator;
  creator.selectionVersion = (creator.selectionVersion || 0) + 1;
  creator.status = 'idle';
  creator.error = '';
  creator.shareStatus = '';
  creator.showNote = false;
  creator.resultBuffer = null;
  creator.archiveParts = null;
  creator.meta = null;
  updateItem(item);
}

function removeCreatorFile(item, index) {
  const creator = item.creator;
  if (creator.status === 'working' || index < 0 || index >= creator.files.length) return;
  creator.files.splice(index, 1);
  resetCreatorFiles(item);
}

function populateCreatorFileRows(item, rows) {
  const fragment = document.createDocumentFragment();
  item.creator.files.forEach((file, index) => {
    const row = element('li', 'file-row');
    const archivePath = createFileArchivePath(file);
    const path = element('span', 'file-path', archivePath);
    path.title = archivePath;
    const size = element('span', 'file-size', formatBytes(file.size || 0));
    const remove = element('button', 'link-button', 'Remove');
    remove.type = 'button';
    remove.addEventListener('click', () => removeCreatorFile(item, index));
    row.append(path, size, remove);
    fragment.append(row);
  });
  rows.append(fragment);
}

function selectedFilesDetails(item) {
  const creator = item.creator;
  const details = element('details', 'file-details create-file-details');
  const summary = element('summary', '', 'Selected files');
  const rows = element('ul', 'file-rows');
  details.append(summary, rows);
  details.open = Boolean(creator.showFiles);
  if (details.open) {
    details.dataset.loaded = 'true';
    populateCreatorFileRows(item, rows);
  }
  details.addEventListener('toggle', () => {
    creator.showFiles = details.open;
    if (details.open && !details.dataset.loaded) {
      details.dataset.loaded = 'true';
      populateCreatorFileRows(item, rows);
    }
  });
  return details;
}

function renderCreateIdle(item, panel) {
  const creator = item.creator;
  const title = element('div', 'result-title');
  title.append(element('span', 'output-name', item.createOnly ? 'Create a pipr' : 'Send files back'));
  panel.append(title);

  const chooser = element('div', 'create-choice');
  const chooseFiles = element('button', 'secondary-button', 'Choose files');
  chooseFiles.type = 'button';
  chooseFiles.addEventListener('click', () => openCreatePicker(item, createFileInput));
  chooser.append(chooseFiles);
  if (createFolderInput) {
    const chooseFolder = element('button', 'secondary-button', 'Choose folder');
    chooseFolder.type = 'button';
    chooseFolder.addEventListener('click', () => openCreatePicker(item, createFolderInput));
    chooser.append(chooseFolder);
  }
  panel.append(chooser);
  panel.append(element('p', 'result-stats', 'Your browser calls this upload; nothing leaves your device.'));

  const totalBytes = creator.files.reduce((sum, file) => sum + (file.size || 0), 0);
  const summary = creator.files.length
    ? `${createFileCountLabel(creator.files.length)}, ${formatBytes(totalBytes)}`
    : `Fast mode, up to ${formatBytes(creator.encrypt ? CREATE_ENCRYPTED_MEMORY_CAP_BYTES : CREATE_MEMORY_CAP_BYTES)}`;
  panel.append(element('p', 'result-stats', summary));
  if (creator.files.length) panel.append(selectedFilesDetails(item));

  const encryptLabel = element('label', 'check-row');
  const encryptInput = element('input');
  encryptInput.type = 'checkbox';
  encryptInput.checked = creator.encrypt;
  encryptInput.addEventListener('change', () => {
    creator.encrypt = encryptInput.checked;
    creator.error = '';
    updateItem(item);
  });
  encryptLabel.append(encryptInput, document.createTextNode('Encrypt with a password'));
  panel.append(encryptLabel);
  if (creator.encrypt) panel.append(createPasswordRow(item));

  const actions = element('div', 'result-actions');
  const createButton = element('button', 'primary-button', 'Create pipr');
  createButton.type = 'button';
  createButton.addEventListener('click', () => startCreate(item));
  actions.append(createButton);
  if (creator.files.length) {
    const clearButton = element('button', 'link-button', 'Clear');
    clearButton.type = 'button';
    clearButton.addEventListener('click', () => {
      creator.files = [];
      resetCreatorFiles(item);
    });
    actions.append(clearButton);
  }
  if (!item.createOnly) {
    const closeButton = element('button', 'link-button', 'Close');
    closeButton.type = 'button';
    closeButton.addEventListener('click', () => {
      creator.open = false;
      creator.error = '';
      creator.shareStatus = '';
      updateItem(item);
    });
    actions.append(closeButton);
  }
  panel.append(actions);
  if (creator.error) panel.append(element('p', 'error-text', creator.error));
  if (creator.shareStatus) panel.append(element('p', 'result-stats', creator.shareStatus));
}

function renderCreateWorking(item, panel) {
  const creator = item.creator;
  const title = element('div', 'result-title');
  title.append(element('span', 'output-name', 'Creating pipr'));
  const line = progressElement();
  line.classList.add('create-progress-line');
  const status = element('p', 'result-stats create-stage', createProgressText(creator));
  const actions = element('div', 'result-actions');
  const cancel = element('button', 'link-button', 'Cancel');
  cancel.type = 'button';
  cancel.addEventListener('click', () => cancelCreate(item));
  actions.append(cancel);
  panel.append(title, line, status, actions);
}

function creatorArchiveParts(creator) {
  if (Array.isArray(creator.archiveParts) && creator.archiveParts.length) return creator.archiveParts;
  if (creator.resultBuffer) return [creator.resultBuffer];
  return [];
}

function creatorHasArchive(creator) {
  return creatorArchiveParts(creator).length !== 0;
}

function createdFile(creator) {
  return new File(creatorArchiveParts(creator), createOutputName(creator), { type: 'application/octet-stream' });
}

function downloadCreated(item) {
  const creator = item.creator;
  const parts = creatorArchiveParts(creator);
  if (!parts.length) return;
  downloadBlob(new Blob(parts, { type: 'application/octet-stream' }), createOutputName(creator));
}

async function downloadWithRecipientNote(item, file, note) {
  const creator = item.creator;
  downloadBlob(file, file.name);
  let copied = false;
  try {
    if (!navigator.clipboard || typeof navigator.clipboard.writeText !== 'function') {
      throw new Error('clipboard unavailable');
    }
    await navigator.clipboard.writeText(note);
    copied = true;
  } catch {
    copied = false;
  }
  creator.shareStatus = copied
    ? 'Archive downloaded. Recipient note copied.'
    : 'Archive downloaded. Copy the recipient note below.';
  creator.showNote = !copied;
}

async function shareCreated(item) {
  const creator = item.creator;
  if (!creatorHasArchive(creator) || !creator.meta) return;
  const file = createdFile(creator);
  const note = recipientNote(creator.meta.encrypted);
  creator.shareStatus = '';
  creator.showNote = false;

  let shared = false;
  let cancelled = false;
  if (typeof navigator.share === 'function' && typeof navigator.canShare === 'function') {
    const shareData = { files: [file], text: note };
    try {
      if (navigator.canShare(shareData)) {
        await navigator.share(shareData);
        shared = true;
      }
    } catch (error) {
      cancelled = error && error.name === 'AbortError';
    }
  }

  if (shared) {
    creator.shareStatus = 'Shared with the recipient note.';
  } else if (cancelled) {
    creator.shareStatus = 'Sharing cancelled.';
  } else {
    await downloadWithRecipientNote(item, file, note);
  }
  updateItem(item);
}

function resetStandaloneCreator(item) {
  item.creator = newCreatorState();
  item.renderKey = '';
  ensureCreatorWorker();
  updateItem(item);
}

function renderCreateDone(item, panel) {
  const creator = item.creator;
  const meta = creator.meta;
  const title = element('div', 'result-title');
  title.append(element('span', 'output-name', createOutputName(creator)));
  const stats = compressionStatsElement(meta.inputSize ?? meta.rawSize, meta.archiveSize);
  const actions = element('div', 'result-actions');
  const shareButton = element('button', 'primary-button', 'Share');
  shareButton.type = 'button';
  shareButton.addEventListener('click', () => shareCreated(item));
  const downloadButton = element('button', 'secondary-button', 'Download');
  downloadButton.type = 'button';
  downloadButton.addEventListener('click', () => downloadCreated(item));
  actions.append(shareButton, downloadButton);
  if (item.createOnly) {
    const anotherButton = element('button', 'link-button', 'Create another');
    anotherButton.type = 'button';
    anotherButton.addEventListener('click', () => resetStandaloneCreator(item));
    actions.append(anotherButton);
  } else {
    const closeButton = element('button', 'link-button', 'Close');
    closeButton.type = 'button';
    closeButton.addEventListener('click', () => {
      item.creator = newCreatorState();
      updateItem(item);
    });
    actions.append(closeButton);
  }
  panel.append(title);
  if (stats) panel.append(stats);
  panel.append(actions);
  if (creator.shareStatus) panel.append(element('p', 'result-stats', creator.shareStatus));
  if (creator.showNote) panel.append(element('p', 'recipient-note', recipientNote(meta.encrypted)));
}

function renderCreateSection(item, body) {
  const creator = item.creator;
  const section = element('div', 'send-back');
  if (!creator.open) section.append(element('p', 'made-line', 'pipr made this'));
  else section.classList.add('send-back-open');
  if (!creator.open) {
    const actions = element('div', 'result-actions create-intro-actions');
    const sendButton = element('button', 'secondary-button', 'Send files back');
    sendButton.type = 'button';
    sendButton.addEventListener('click', () => {
      creator.open = true;
      ensureCreatorWorker();
      updateItem(item);
    });
    actions.append(sendButton);
    section.append(actions);
  } else {
    const panel = element('div', 'create-panel');
    if (creator.status === 'working') renderCreateWorking(item, panel);
    else if (creator.status === 'done' && creatorHasArchive(creator) && creator.meta) renderCreateDone(item, panel);
    else renderCreateIdle(item, panel);
    section.append(panel);
  }
  body.append(section);
}

function ensureCreatorWorker() {
  if (creatorWorker) return creatorWorker;
  creatorWorker = createWorkerInstance();
  if (!creatorWorker) return null;
  creatorWorker.addEventListener('message', (event) => {
    const message = event.data;
    if (!message || typeof message !== 'object') return;
    if (message.type === 'createProgress') {
      const item = items.get(message.jobId);
      if (!item || activeCreate !== item) return;
      item.creator.stage = message.stage;
      item.creator.done = Number.isFinite(message.done) ? message.done : 0;
      item.creator.total = Number.isFinite(message.total) ? message.total : 0;
      updateItem(item);
    } else if (message.type === 'createResult') {
      const item = items.get(message.jobId);
      if (!item || activeCreate !== item) return;
      activeCreate = null;
      item.creator.status = 'done';
      item.creator.stage = '';
      item.creator.done = 0;
      item.creator.total = 0;
      item.creator.error = '';
      item.creator.resultBuffer = message.archive || null;
      item.creator.archiveParts = Array.isArray(message.archiveParts) ? message.archiveParts : null;
      item.creator.meta = message.meta;
      item.creator.files = [];
      item.creator.password = '';
      item.creator.confirm = '';
      updateItem(item);
    } else if (message.type === 'createError') {
      const item = items.get(message.jobId);
      if (!item || activeCreate !== item) return;
      activeCreate = null;
      item.creator.status = 'error';
      item.creator.stage = '';
      item.creator.done = 0;
      item.creator.total = 0;
      item.creator.error = message.message || 'The archive could not be created.';
      updateItem(item);
    }
  });
  creatorWorker.addEventListener('error', () => {
    const item = activeCreate;
    if (creatorWorker) {
      creatorWorker.terminate();
      creatorWorker = null;
    }
    activeCreate = null;
    if (item) {
      item.creator.status = 'error';
      item.creator.stage = '';
      item.creator.error = 'The archive creator stopped unexpectedly.';
      updateItem(item);
    }
  });
  try {
    creatorWorker.postMessage({ type: 'warmup' });
  } catch {}
  return creatorWorker;
}

async function startCreate(item) {
  const creator = item.creator;
  if (creator.mergeQueue) await creator.mergeQueue;
  creator.error = '';
  creator.shareStatus = '';
  creator.showNote = false;
  if (!creator.files.length) {
    creator.error = 'Choose files before creating an archive.';
    updateItem(item);
    return;
  }
  const totalBytes = creator.files.reduce((sum, file) => sum + (file.size || 0), 0);
  const memoryCap = creator.encrypt ? CREATE_ENCRYPTED_MEMORY_CAP_BYTES : CREATE_MEMORY_CAP_BYTES;
  const memoryCapLabel = creator.encrypt ? CREATE_ENCRYPTED_MEMORY_CAP_LABEL : CREATE_MEMORY_CAP_LABEL;
  if (totalBytes > memoryCap) {
    creator.error = creator.encrypt
      ? `Encrypted browser creation is limited to ${memoryCapLabel} of files.`
      : `Browser creation is limited to ${memoryCapLabel} of files.`;
    updateItem(item);
    return;
  }
  if (activeCreate) {
    creator.error = 'Wait for the current archive creation to finish.';
    updateItem(item);
    return;
  }
  let password = '';
  if (creator.encrypt) {
    if (!creator.password) {
      creator.error = 'Enter a password or turn encryption off.';
      updateItem(item);
      return;
    }
    if (creator.password !== creator.confirm) {
      creator.error = 'The passwords do not match.';
      updateItem(item);
      return;
    }
    password = creator.password;
  }
  const instance = ensureCreatorWorker();
  if (!instance) {
    creator.error = 'This browser cannot run the archive creator.';
    updateItem(item);
    return;
  }
  creator.status = 'working';
  creator.stage = 'loading-encoder';
  creator.done = 0;
  creator.total = 0;
  creator.resultBuffer = null;
  creator.archiveParts = null;
  creator.meta = null;
  activeCreate = item;
  updateItem(item);
  const workerFiles = creator.files.map((file) => ({
    source: file.source && typeof file.source === 'object' ? file.source : file,
    path: createFileArchivePath(file),
    name: file.name,
    size: file.size,
    lastModified: file.lastModified,
  }));
  try {
    instance.postMessage({
      type: 'createArchive',
      jobId: item.id,
      files: workerFiles,
      password,
    });
    creator.password = '';
    creator.confirm = '';
  } catch {
    activeCreate = null;
    creator.status = 'error';
    creator.error = 'The selected files could not be sent to the archive creator.';
    updateItem(item);
  }
}

function cancelCreate(item) {
  if (activeCreate !== item) return;
  if (creatorWorker) {
    creatorWorker.terminate();
    creatorWorker = null;
  }
  activeCreate = null;
  item.creator.status = 'idle';
  item.creator.stage = '';
  item.creator.done = 0;
  item.creator.total = 0;
  item.creator.error = '';
  item.creator.shareStatus = 'Archive creation cancelled.';
  updateItem(item);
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
      resultBuffer instanceof ArrayBuffer ? [resultBuffer] : undefined,
    );
  } catch {
    item.resultBuffer = resultBuffer;
    item.zipBuilding = false;
    item.zipError = 'ZIP packaging could not be started.';
    updateItem(item);
  }
}

function progressElement() {
  const line = element('div', 'progress-ring');
  line.setAttribute('role', 'progressbar');
  line.setAttribute('aria-label', 'Working');
  line.append(element('span'));
  return line;
}

function stateSymbol(status) {
  if (['scanning', 'queued', 'working'].includes(status)) return progressElement();
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('viewBox', '0 0 64 64');
  svg.setAttribute('aria-hidden', 'true');
  const path = document.createElementNS(svg.namespaceURI, 'path');
  const shapes = {
    done: 'M12 33l13 13 28-30',
    password: 'M21 29v-9a11 11 0 0 1 22 0v9M18 29h28a3 3 0 0 1 3 3v23H15V32a3 3 0 0 1 3-3Zm14 11v6',
    error: 'M32 10v29m0 12v1',
  };
  path.setAttribute('d', shapes[status] || shapes.error);
  svg.append(path);
  return svg;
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
  const stats = compressionStatsElement(item.meta.rawSize, item.file.size);
  const actions = element('div', 'result-actions');
  const button = element('button', 'primary-button', 'Download');
  button.type = 'button';
  button.addEventListener('click', () => downloadSingle(item));
  actions.append(button);
  body.append(title);
  if (stats) body.append(stats);
  body.append(actions);
}

function renderSolidResult(item, body) {
  const entries = Array.isArray(item.meta.entries) ? item.meta.entries : [];
  const fileCount = entries.filter((entry) => !entry.isDir).length;
  const totalBytes = entries.reduce((sum, entry) => sum + (entry.isDir ? 0 : entry.size), 0);
  const title = element('div', 'result-title');
  title.append(element('span', 'output-name', `${entries.length} entries`));
  const totals = element('p', 'result-stats', `${fileCount} files, ${formatBytes(totalBytes)} total`);
  const savings = compressionStatsElement(totalBytes, item.file.size);
  const actions = element('div', 'result-actions');
  const zipButton = element('button', 'primary-button', item.zipBuilding ? 'Building ZIP' : 'Download as ZIP');
  zipButton.type = 'button';
  zipButton.disabled = item.zipBuilding;
  zipButton.addEventListener('click', () => requestZip(item));
  actions.append(zipButton);
  body.append(title, totals);
  if (savings) body.append(savings);
  body.append(actions);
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
  if (!item.creator?.open) {
    if (item.meta.solid) renderSolidResult(item, body);
    else renderSingleResult(item, body);
  }
  renderCreateSection(item, body);
}

function renderBody(item, body) {
  body.replaceChildren();
  if (item.status === 'error') {
    body.append(element('p', 'error-text', item.error || 'The archive could not be opened.'));
  } else if (item.status === 'done') {
    renderDoneBody(item, body);
  }
}

function renderStandaloneCreator(item, body) {
  body.replaceChildren();
  const creator = item.creator;
  const panel = element('div', 'create-panel standalone-panel');
  if (creator.status === 'working') renderCreateWorking(item, panel);
  else if (creator.status === 'done' && creatorHasArchive(creator) && creator.meta) renderCreateDone(item, panel);
  else renderCreateIdle(item, panel);
  body.append(panel);
}

function creatorFilesRenderKey(files) {
  return (files || []).map((file) => [
    createFileArchivePath(file),
    file?.name || '',
    file?.size || 0,
    file?.lastModified || 0,
  ].join('\u0000')).join('\u0001');
}

function updateStandaloneItem(item) {
  const view = item.view;
  if (!view) return;
  const creator = item.creator;
  view.root.dataset.status = creator.status === 'working' ? 'working' : 'done';
  view.root.setAttribute('aria-busy', String(creator.status === 'working'));
  const key = [
    creator.status,
    creatorFilesRenderKey(creator.files),
    creator.encrypt ? 'encrypt' : 'plain',
    creator.error,
    creator.shareStatus,
    creatorHasArchive(creator) ? 'create-result' : 'no-create-result',
    creator.showNote ? 'show-note' : 'hide-note',
  ].join('|');
  if (key !== item.renderKey) {
    item.renderKey = key;
    renderStandaloneCreator(item, view.body);
  }
  updateCreatorProgress(item);
}

function updateItem(item) {
  if (item.createOnly) {
    updateStandaloneItem(item);
    return;
  }
  const view = item.view;
  if (!view) return;
  view.root.dataset.status = item.status;
  if (view.symbol.dataset.status !== item.status) {
    view.symbol.dataset.status = item.status;
    view.symbol.replaceChildren(stateSymbol(item.status));
  }
  view.root.setAttribute('aria-busy', String(['scanning', 'queued', 'working'].includes(item.status)));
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
    item.creator?.open ? 'create-open' : 'create-closed',
    item.creator?.status,
    creatorFilesRenderKey(item.creator?.files),
    item.creator?.encrypt ? 'encrypt' : 'plain',
    item.creator?.error,
    item.creator?.shareStatus,
    item.creator && creatorHasArchive(item.creator) ? 'create-result' : 'no-create-result',
    item.creator?.showNote ? 'show-note' : 'hide-note',
  ].join('|');
  if (key !== item.renderKey) {
    item.renderKey = key;
    renderBody(item, view.body);
  }
  updateCreatorProgress(item);
}

function createView(item) {
  const root = element('article', 'archive');
  root.setAttribute('aria-label', item.file.name);
  const symbol = element('div', 'state-symbol');
  const top = element('div', 'archive-top');
  const heading = element('div');
  const name = element('h2', 'archive-name', item.file.name);
  const status = element('p', 'archive-status');
  status.setAttribute('role', 'status');
  heading.append(name, status);
  top.append(heading);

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
  passwordError.setAttribute('role', 'alert');
  const body = element('div', 'archive-body');
  root.append(symbol, top, passwordForm, passwordError, body);
  item.view = { root, symbol, name, status, passwordForm, passwordInput, passwordError, body };
  passwordInput.addEventListener('input', () => {
    if (!item.passwordError) return;
    item.passwordError = '';
    updateItem(item);
  });
  return root;
}

function createStandaloneView(item) {
  const root = element('article', 'archive standalone-create');
  root.setAttribute('aria-label', 'Create a pipr');
  const body = element('div', 'archive-body');
  root.append(body);
  item.view = { root, body };
  return root;
}

function queueCreatorFileMerge(item, files) {
  const creator = item.creator;
  const selectionVersion = creator.selectionVersion || 0;
  const priorMerge = creator.mergeQueue || Promise.resolve();
  creator.mergeQueue = priorMerge.catch(() => {}).then(async () => {
    const merged = await mergeCreateFiles(creator.files, files);
    if ((creator.selectionVersion || 0) !== selectionVersion || creator.status === 'working') return;
    creator.files = merged;
    creator.status = 'idle';
    creator.error = '';
    creator.shareStatus = '';
    creator.showNote = false;
    creator.resultBuffer = null;
    creator.archiveParts = null;
    creator.meta = null;
    updateItem(item);
  }).catch(() => {
    if ((creator.selectionVersion || 0) !== selectionVersion || creator.status === 'working') return;
    creator.error = 'The selected files could not be read.';
    updateItem(item);
  });
}

function openStandaloneCreator(files = []) {
  let item = standaloneCreateId ? items.get(standaloneCreateId) : null;
  if (!item) {
    item = {
      id: nextId,
      file: { name: 'Create a pipr' },
      createOnly: true,
      creator: newCreatorState(),
      renderKey: '',
      view: null,
    };
    nextId += 1;
    standaloneCreateId = item.id;
    items.set(item.id, item);
    archiveList.prepend(createStandaloneView(item));
  }
  if (files.length && item.creator.status !== 'working') {
    queueCreatorFileMerge(item, files);
  }
  ensureCreatorWorker();
  updateItem(item);
  updateLayout();
  item.view.root.scrollIntoView({ block: 'nearest' });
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
    worker.postMessage({ type: 'decode', jobId: item.id, input: item.file, password });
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

async function hasPiprMagic(file) {
  try {
    const header = new Uint8Array(await file.slice(0, 4).arrayBuffer());
    const magic = magicOf(header);
    return magic === 'PPR2' || magic === 'PPRX';
  } catch {
    return false;
  }
}

async function addFiles(fileList) {
  const files = Array.from(fileList || []).filter((file) => file && typeof file.arrayBuffer === 'function');
  if (files.length === 0) return;
  const archiveFiles = [];
  const sendFiles = [];
  const magicResults = await Promise.all(files.map((file) => (file.fromDirectory ? false : hasPiprMagic(file))));
  files.forEach((file, index) => {
    const nestedPayload = Boolean(file.fromDirectory);
    if (!nestedPayload && (magicResults[index] || file.name.toLowerCase().endsWith('.pipr'))) archiveFiles.push(file);
    else sendFiles.push(file);
  });
  for (const file of archiveFiles) {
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
      creator: newCreatorState(),
      renderKey: '',
      view: null,
    };
    nextId += 1;
    items.set(item.id, item);
    archiveList.append(createView(item));
    updateItem(item);
    inspectItem(item);
  }
  if (sendFiles.length) openStandaloneCreator(sendFiles);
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
  if (item.meta?.solid && !item.zipBuffer && !item.zipBuilding) requestZip(item);
  finishDecode(item);
  if (!item.meta?.solid && !item.autoDownloaded && !item.encrypted) {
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
      if (!item.encrypted) downloadZip(item);
    } else if (message.type === 'zipError') {
      const item = items.get(message.jobId);
      if (!item) return;
      if (message.result) item.resultBuffer = message.result;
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

chooseButton.addEventListener('click', openFilePicker);

fileInput.addEventListener('change', () => {
  addFiles(fileInput.files);
  fileInput.value = '';
});

function handleCreateInput(input) {
  const item = createPickerItem;
  createPickerItem = null;
  const files = Array.from(input.files || []);
  if (item && files.length && item.creator.status !== 'working') {
    item.creator.selectionVersion = (item.creator.selectionVersion || 0) + 1;
    item.creator.files = files;
    item.creator.status = 'idle';
    item.creator.error = '';
    item.creator.shareStatus = '';
    item.creator.showNote = false;
    item.creator.resultBuffer = null;
    item.creator.archiveParts = null;
    item.creator.meta = null;
    updateItem(item);
  }
  input.value = '';
}

if (createFileInput) {
  createFileInput.addEventListener('change', () => handleCreateInput(createFileInput));
}
if (createFolderInput) {
  createFolderInput.addEventListener('change', () => handleCreateInput(createFolderInput));
}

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
  handleDrop(event.dataTransfer).catch(() => {
    showDropError('The dropped files could not be read.');
  });
});

window.addEventListener('dragover', (event) => event.preventDefault());
window.addEventListener('drop', (event) => event.preventDefault());

if (createOpenButton) {
  createOpenButton.addEventListener('click', (event) => {
    event.stopPropagation();
    openStandaloneCreator();
  });
}

if (worker) {
  try {
    worker.postMessage({ type: 'warmup' });
  } catch {}
}

if ('serviceWorker' in navigator && window.isSecureContext) {
  navigator.serviceWorker.register('./sw.js').catch(() => {});
}

updateLayout();
