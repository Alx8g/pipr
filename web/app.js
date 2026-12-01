import { CREATE_ENCRYPTED_MEMORY_CAP_BYTES, CREATE_ENCRYPTED_MEMORY_CAP_LABEL, CREATE_MEMORY_CAP_BYTES, CREATE_MEMORY_CAP_LABEL, createFileArchivePath, mergeCreateFiles, recipientNote } from './pipr_creator.js';
import { compressionLine, formatBytes, formatPercent } from './format.js';

const textEncoder = new TextEncoder();
const dropZone = document.getElementById('dropZone');
const fileInput = document.getElementById('fileInput');
const createFileInput = document.getElementById('createFileInput');
const createFolderInput = document.getElementById('createFolderInput');
const emptyState = document.getElementById('emptyState');
const archiveList = document.getElementById('archiveList');
const addMore = document.getElementById('addMore');
const addButton = document.getElementById('addButton');
const chooseButton = document.getElementById('chooseButton');
const dragOverlay = document.getElementById('dragOverlay');
const folderPickerSupported = Boolean(createFolderInput && 'webkitdirectory' in createFolderInput);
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

function savingsElement(rawBytes, archiveBytes) {
  if (!Number.isFinite(rawBytes) || !Number.isFinite(archiveBytes) || rawBytes <= 0) return null;
  const wrap = element('div', 'savings-visual');
  const before = element('div', 'savings-number');
  before.append(element('strong', '', formatBytes(rawBytes)), element('span', '', 'before'));
  const after = element('div', 'savings-number');
  after.append(element('strong', '', formatBytes(archiveBytes)), element('span', '', 'after'));
  wrap.append(before, after);
  if (archiveBytes < rawBytes) {
    const change = (1 - archiveBytes / rawBytes) * 100;
    const percent = change < 0.1 ? '<0.1' : formatPercent(change);
    wrap.append(element('div', 'savings-percent', `${percent}% smaller`));
  } else {
    wrap.append(element('div', 'result-stats', 'packed into one file'));
  }
  return wrap;
}

function instructionsBlock(note) {
  const area = element('textarea', 'instruction-note');
  area.readOnly = true;
  area.value = note;
  area.setAttribute('aria-label', 'Instructions for the recipient');
  return area;
}

async function copyInstructions(text) {
  if (!navigator.clipboard || typeof navigator.clipboard.writeText !== 'function') return false;
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    return false;
  }
}

function stageLabel(stage) {
  switch (stage) {
    case 'reading': return 'Reading your file';
    case 'loading-decoder': return 'Getting ready';
    case 'deriving-key': return 'Checking password';
    case 'decrypting': return 'Unlocking';
    case 'decoding': return 'Opening';
    case 'finishing': return 'Finishing';
    case 'building-zip': return 'Preparing your files';
    default: return 'Working';
  }
}

function createStageLabel(stage) {
  switch (stage) {
    case 'loading-encoder': return 'Getting ready';
    case 'reading': return 'Reading files';
    case 'hashing': return 'Checking files';
    case 'compressing': return 'Making files smaller';
    case 'encrypting': return 'Locking with password';
    case 'finishing': return 'Finishing';
    default: return 'Packing files';
  }
}

function statusText(item) {
  switch (item.status) {
    case 'scanning': return 'Checking file';
    case 'password': return 'Password protected';
    case 'queued': return 'Waiting';
    case 'working': return stageLabel(item.stage);
    case 'done': return item.zipBuilding ? 'Preparing your files' : 'Ready';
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
    outputName: '',
    showPasswords: false,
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
  return safeDownloadName(creator.outputName || creator.meta?.suggestedName, 'files.pipr');
}

function normalizeOutputName(value) {
  const clean = safeDownloadName(value, 'files.pipr').trim();
  return clean.toLowerCase().endsWith('.pipr') ? clean : `${clean}.pipr`;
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
  const wrapper = element('div', 'create-password-wrap');
  const row = element('div', 'create-passwords');
  const makeField = (labelText, value, key, autocomplete) => {
    const label = element('label', 'password-field');
    label.append(element('span', '', labelText));
    const input = element('input', 'password-input');
    input.type = creator.showPasswords ? 'text' : 'password';
    input.autocomplete = autocomplete;
    input.value = value;
    input.addEventListener('input', () => {
      creator[key] = input.value;
    });
    label.append(input);
    return { label, input };
  };
  const password = makeField('Password', creator.password, 'password', 'new-password');
  const confirm = makeField('Password again', creator.confirm, 'confirm', 'new-password');
  row.append(password.label, confirm.label);
  wrapper.append(row);

  const tools = element('div', 'password-tools');
  const show = element('button', 'link-button', creator.showPasswords ? 'Hide passwords' : 'Show passwords');
  show.type = 'button';
  show.addEventListener('click', () => {
    creator.showPasswords = !creator.showPasswords;
    item.renderKey = '';
    updateItem(item);
  });
  const generate = element('button', 'link-button', 'Generate password');
  generate.type = 'button';
  generate.addEventListener('click', () => {
    const alphabet = 'abcdefghijklmnopqrstuvwxyz234567';
    const bytes = new Uint8Array(16);
    crypto.getRandomValues(bytes);
    const raw = Array.from(bytes, (byte) => alphabet[byte & 31]).join('');
    const generated = `${raw.slice(0, 4)}-${raw.slice(4, 8)}-${raw.slice(8, 12)}-${raw.slice(12)}`;
    creator.password = generated;
    creator.confirm = generated;
    creator.showPasswords = true;
    creator.error = '';
    item.renderKey = '';
    updateItem(item);
  });
  const copyPassword = element('button', 'link-button', 'Copy password');
  copyPassword.type = 'button';
  copyPassword.addEventListener('click', async () => {
    if (!creator.password) return;
    const copied = await copyInstructions(creator.password);
    creator.error = copied ? '' : 'Copy the password manually.';
    creator.shareStatus = copied ? 'Password copied.' : '';
    updateItem(item);
  });
  tools.append(show, generate, copyPassword);
  wrapper.append(tools);
  return wrapper;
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
  details.open = creator.showFiles ?? creator.files.length <= 8;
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
  title.append(element('span', 'output-name', item.createOnly ? 'Pack files' : 'Pack files to send back'));
  panel.append(title);

  const chooser = element('div', 'create-choice');
  const chooseFiles = element('button', 'secondary-button', 'Choose files');
  chooseFiles.type = 'button';
  chooseFiles.addEventListener('click', () => openCreatePicker(item, createFileInput));
  chooser.append(chooseFiles);
  if (folderPickerSupported) {
    const chooseFolder = element('button', 'secondary-button', 'Choose folder');
    chooseFolder.type = 'button';
    chooseFolder.addEventListener('click', () => openCreatePicker(item, createFolderInput));
    chooser.append(chooseFolder);
  }
  panel.append(chooser);
  panel.append(element('p', 'result-stats', 'Your files stay on this device while pipr packs them.'));

  const totalBytes = creator.files.reduce((sum, file) => sum + (file.size || 0), 0);
  panel.append(element('p', 'limit-note', creator.encrypt
    ? 'Browser limit with a password: 1 GB or 4,096 files at once.'
    : 'Browser limit: 1 GB or 4,096 files at once.'));
  if (creator.files.length) {
    panel.append(element('p', 'file-summary', `${createFileCountLabel(creator.files.length)} selected, ${formatBytes(totalBytes)} total`));
    panel.append(selectedFilesDetails(item));
  }

  const nameLabel = element('label', 'filename-field');
  nameLabel.append(element('span', 'field-label', 'Name your file'));
  const nameInput = element('input', 'filename-input');
  nameInput.type = 'text';
  nameInput.value = creator.outputName || creator.meta?.suggestedName || 'files.pipr';
  const nameError = element('p', 'field-error');
  const validateName = () => {
    if (/[\\/\x00-\x1f\x7f]/.test(nameInput.value)) {
      nameError.textContent = 'The file name cannot contain slashes or control characters.';
      return false;
    }
    nameError.textContent = '';
    return true;
  };
  nameInput.addEventListener('input', () => {
    creator.outputName = nameInput.value;
    validateName();
  });
  nameInput.addEventListener('blur', () => {
    if (!validateName()) return;
    creator.outputName = normalizeOutputName(nameInput.value);
    nameInput.value = creator.outputName;
  });
  nameLabel.append(nameInput, nameError);
  validateName();
  panel.append(nameLabel);

  const encryptLabel = element('label', 'check-row');
  const encryptInput = element('input');
  encryptInput.type = 'checkbox';
  encryptInput.checked = creator.encrypt;
  encryptInput.addEventListener('change', () => {
    creator.encrypt = encryptInput.checked;
    creator.error = '';
    updateItem(item);
    if (creator.encrypt) setTimeout(() => panel.querySelector('.password-input')?.focus(), 0);
  });
  encryptLabel.append(encryptInput, document.createTextNode('Add a password'));
  panel.append(encryptLabel);
  if (creator.encrypt) {
    panel.append(element('p', 'password-help', 'Only people with the password can open the file. Send the password in a separate message.'));
    panel.append(createPasswordRow(item));
  }

  const actions = element('div', 'result-actions');
  const count = creator.files.length;
  const createButton = element('button', 'primary-button', count === 1 ? 'Pack 1 file' : count > 1 ? `Pack ${count} files` : 'Pack files');
  createButton.type = 'button';
  if (!count) createButton.disabled = true;
  createButton.addEventListener('click', () => startCreate(item));
  actions.append(createButton);
  if (creator.files.length) {
    const addFilesButton = element('button', 'secondary-button', 'Choose more files');
    addFilesButton.type = 'button';
    addFilesButton.addEventListener('click', () => openCreatePicker(item, createFileInput));
    const clearButton = element('button', 'link-button', 'Clear');
    clearButton.type = 'button';
    clearButton.addEventListener('click', () => {
      creator.files = [];
      creator.outputName = '';
      resetCreatorFiles(item);
    });
    actions.append(addFilesButton, clearButton);
  }
  panel.append(actions);
  if (creator.error) panel.append(element('p', 'error-text', creator.error));
  if (creator.shareStatus) panel.append(element('p', 'result-stats', creator.shareStatus));
}


function renderCreateWorking(item, panel) {
  const creator = item.creator;
  const title = element('div', 'result-title');
  title.append(element('span', 'output-name', 'Packing files'));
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

async function saveCreatedAndCopy(item) {
  const creator = item.creator;
  if (!creatorHasArchive(creator) || !creator.meta) return;
  const file = createdFile(creator);
  const note = recipientNote(creator.meta.encrypted);
  downloadBlob(file, file.name);
  const copied = await copyInstructions(note);
  creator.shareStatus = copied
    ? 'File saved. Instructions copied. Attach the file in your message, then paste the instructions.'
    : 'File saved. Copy these instructions.';
  creator.showNote = true;
  updateItem(item);
}

async function shareCreated(item) {
  const creator = item.creator;
  if (!creatorHasArchive(creator) || !creator.meta) return;
  const file = createdFile(creator);
  const note = recipientNote(creator.meta.encrypted);
  creator.shareStatus = '';
  creator.showNote = true;
  if (typeof navigator.share === 'function' && typeof navigator.canShare === 'function') {
    const shareData = { files: [file], text: note };
    try {
      if (navigator.canShare(shareData)) {
        await navigator.share(shareData);
        creator.shareStatus = 'File ready to send. The instructions were included.';
        updateItem(item);
        return;
      }
    } catch (error) {
      if (error && error.name === 'AbortError') {
        creator.shareStatus = 'Sharing cancelled.';
        updateItem(item);
        return;
      }
    }
  }
  await saveCreatedAndCopy(item);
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
  const note = recipientNote(meta.encrypted);
  const title = element('div', 'result-title');
  title.append(element('span', 'output-name', `${createOutputName(creator)} is ready`));
  panel.append(title);
  const savings = savingsElement(meta.inputSize ?? meta.rawSize, meta.archiveSize);
  if (savings) panel.append(savings);
  else {
    const stats = compressionStatsElement(meta.inputSize ?? meta.rawSize, meta.archiveSize);
    if (stats) panel.append(stats);
  }
  if (meta.encrypted) panel.append(element('p', 'password-reminder', 'Password protected. Send the password in a separate message.'));

  const actions = element('div', 'result-actions');
  const canShare = typeof navigator.share === 'function' && typeof navigator.canShare === 'function';
  const primary = element('button', 'primary-button', canShare ? 'Send file' : 'Save file and copy instructions');
  primary.type = 'button';
  primary.addEventListener('click', () => shareCreated(item));
  const save = element('button', 'secondary-button', 'Save file');
  save.type = 'button';
  save.addEventListener('click', () => {
    downloadCreated(item);
    creator.shareStatus = 'The download has started. Check your browser downloads.';
    updateItem(item);
  });
  const copy = element('button', 'secondary-button', 'Copy instructions');
  copy.type = 'button';
  copy.addEventListener('click', async () => {
    const copied = await copyInstructions(note);
    creator.shareStatus = copied ? 'Instructions copied.' : 'Copy these instructions.';
    creator.showNote = true;
    updateItem(item);
  });
  actions.append(primary, save, copy);
  if (item.createOnly) {
    const anotherButton = element('button', 'link-button', 'Pack more files');
    anotherButton.type = 'button';
    anotherButton.addEventListener('click', () => resetStandaloneCreator(item));
    actions.append(anotherButton);
  }
  panel.append(actions);
  panel.append(element('p', 'result-next-steps', 'Attach the saved file in your message, then paste these instructions.'));
  panel.append(instructionsBlock(note));
  if (creator.shareStatus) panel.append(element('p', 'result-stats', creator.shareStatus));
  setTimeout(() => primary.focus(), 0);
}


function renderCreateSection(item, body) {
  const creator = item.creator;
  const section = element('div', 'send-back');
  if (!creator.open) section.append(element('p', 'made-line', 'Need to reply with files?'));
  else section.classList.add('send-back-open');
  if (!creator.open) {
    const actions = element('div', 'result-actions create-intro-actions');
    const sendButton = element('button', 'secondary-button', 'Pack files to send back');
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
      item.creator.error = message.message || 'The file could not be packed. Try again with fewer or smaller files.';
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
      item.creator.error = 'Packing stopped before the file was finished. Try again with fewer or smaller files.';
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
  if (/[\\/\x00-\x1f\x7f]/.test(creator.outputName || '')) {
    creator.error = 'The file name cannot contain slashes or control characters.';
    updateItem(item);
    return;
  }
  if (creator.outputName) creator.outputName = normalizeOutputName(creator.outputName);
  if (!creator.files.length) {
    creator.error = 'Choose files to pack.';
    updateItem(item);
    return;
  }
  const totalBytes = creator.files.reduce((sum, file) => sum + (file.size || 0), 0);
  const memoryCap = creator.encrypt ? CREATE_ENCRYPTED_MEMORY_CAP_BYTES : CREATE_MEMORY_CAP_BYTES;
  const memoryCapLabel = creator.encrypt ? CREATE_ENCRYPTED_MEMORY_CAP_LABEL : CREATE_MEMORY_CAP_LABEL;
  if (totalBytes > memoryCap) {
    creator.error = creator.encrypt
      ? `Packing with a password is limited to ${memoryCapLabel} of files at once in this browser.`
      : `Browser packing is limited to ${memoryCapLabel} of files at once.`;
    updateItem(item);
    return;
  }
  if (activeCreate) {
    creator.error = 'Wait for the current file to finish packing.';
    updateItem(item);
    return;
  }
  let passwordBytes = null;
  if (creator.encrypt) {
    if (!creator.password) {
      creator.error = 'Enter a password.';
      updateItem(item);
      return;
    }
    if (!creator.confirm) {
      creator.error = 'Enter the password again.';
      updateItem(item);
      return;
    }
    if (creator.password !== creator.confirm) {
      creator.error = 'The two passwords do not match.';
      updateItem(item);
      return;
    }
    passwordBytes = textEncoder.encode(creator.password);
  }
  const instance = ensureCreatorWorker();
  if (!instance) {
    creator.error = 'This browser cannot pack pipr files. Try a current version of Safari, Chrome, Firefox, or Edge.';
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
    const transfer = [];
    let password = null;
    if (passwordBytes && passwordBytes.length) {
      password = passwordBytes.buffer.slice(passwordBytes.byteOffset, passwordBytes.byteOffset + passwordBytes.byteLength);
      transfer.push(password);
      passwordBytes.fill(0);
    }
    instance.postMessage({
      type: 'createArchive',
      jobId: item.id,
      files: workerFiles,
      password,
    }, transfer);
    creator.password = '';
    creator.confirm = '';
  } catch {
    if (passwordBytes) passwordBytes.fill(0);
    activeCreate = null;
    creator.status = 'error';
    creator.error = 'These files could not be read. Try choosing them again.';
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
  item.creator.shareStatus = 'Packing cancelled.';
  updateItem(item);
}

function requestZip(item, saveWhenReady = false) {
  if (!worker) return;
  if (item.zipBuffer) {
    if (saveWhenReady) downloadZip(item);
    return;
  }
  if (saveWhenReady) item.zipSaveRequested = true;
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
    item.zipError = 'The zip file could not be started.';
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
      const button = element('button', 'link-button', 'Save');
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
  title.append(element('span', 'output-name', `${outputName(item)} is ready`));
  const actions = element('div', 'result-actions');
  const button = element('button', 'primary-button', 'Save file');
  button.type = 'button';
  button.addEventListener('click', () => {
    downloadSingle(item);
    if (!item.saveStatus) {
      item.saveStatus = 'The download has started. Check your browser downloads.';
      updateItem(item);
    }
  });
  actions.append(button);
  body.append(title);
  body.append(element('p', 'result-stats', formatBytes(item.meta.rawSize)));
  body.append(actions);
  if (item.saveStatus) body.append(element('p', 'result-stats', item.saveStatus));
}

function renderSolidResult(item, body) {
  const entries = Array.isArray(item.meta.entries) ? item.meta.entries : [];
  const fileCount = entries.filter((entry) => !entry.isDir).length;
  const directoryCount = entries.filter((entry) => entry.isDir).length;
  const totalBytes = entries.reduce((sum, entry) => sum + (entry.isDir ? 0 : entry.size), 0);
  const title = element('div', 'result-title');
  const countText = directoryCount
    ? `${fileCount} files and ${directoryCount} folders are ready`
    : `${fileCount === 1 ? '1 file' : `${fileCount} files`} ready`;
  title.append(element('span', 'output-name', countText));
  const actions = element('div', 'result-actions');
  const zipButton = element('button', 'primary-button', item.zipBuilding ? 'Preparing files' : 'Save all as ZIP');
  zipButton.type = 'button';
  zipButton.disabled = item.zipBuilding;
  zipButton.addEventListener('click', () => {
    requestZip(item, true);
    if (!item.zipBuffer) {
      item.saveStatus = 'Preparing your files. The download will start when they are ready.';
      updateItem(item);
    }
  });
  actions.append(zipButton);
  body.append(title, element('p', 'result-stats', `${formatBytes(totalBytes)} total`));
  body.append(actions);
  body.append(element('p', 'result-stats', 'They will download together as one zip file.'));
  if (item.saveStatus) body.append(element('p', 'result-stats', item.saveStatus));
  if (item.zipError) body.append(element('p', 'error-text', item.zipError));

  const details = element('details', 'file-details');
  const summary = element('summary', '', 'Files');
  const rows = element('ul', 'file-rows');
  details.append(summary, rows);
  details.open = entries.length <= 8;
  if (details.open) {
    details.dataset.loaded = 'true';
    populateFileRows(item, rows);
  }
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
    body.append(element('p', 'error-text', item.error || 'The file could not be opened.'));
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
    creator.showPasswords ? 'show-passwords' : 'hide-passwords',
    creator.outputName,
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
    item.saveStatus,
    item.creator?.open ? 'create-open' : 'create-closed',
    item.creator?.status,
    creatorFilesRenderKey(item.creator?.files),
    item.creator?.encrypt ? 'encrypt' : 'plain',
    item.creator?.showPasswords ? 'show-passwords' : 'hide-passwords',
    item.creator?.outputName,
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
  const passwordLabel = element('label', 'password-field');
  passwordLabel.append(element('span', '', 'Password'));
  const passwordInput = element('input', 'password-input');
  passwordInput.type = 'password';
  passwordInput.autocomplete = 'current-password';
  passwordInput.required = true;
  passwordInput.setAttribute('aria-label', `Password for ${item.file.name}`);
  passwordLabel.append(passwordInput);
  const showButton = element('button', 'secondary-button', 'Show');
  showButton.type = 'button';
  showButton.addEventListener('click', () => {
    const showing = passwordInput.type === 'text';
    passwordInput.type = showing ? 'password' : 'text';
    showButton.textContent = showing ? 'Show' : 'Hide';
    passwordInput.focus();
  });
  const openButton = element('button', 'primary-button', 'Open file');
  openButton.type = 'submit';
  passwordForm.append(passwordLabel, showButton, openButton);
  passwordForm.addEventListener('submit', (event) => {
    event.preventDefault();
    if (!passwordInput.value) {
      item.passwordError = 'Enter the password the sender gave you.';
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
  root.setAttribute('aria-label', 'Pack files');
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
    if (!creator.outputName && creator.files.length) creator.outputName = 'files.pipr';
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
    creator.error = 'Some files could not be read. Try choosing them again.';
    updateItem(item);
  });
}

function openStandaloneCreator(files = []) {
  let item = standaloneCreateId ? items.get(standaloneCreateId) : null;
  if (!item) {
    item = {
      id: nextId,
      file: { name: 'Pack files' },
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
    item.error = 'This browser cannot open pipr files. Try a current version of Safari, Chrome, Firefox, or Edge.';
    updateItem(item);
    return;
  }
  item.status = 'queued';
  item.stage = '';
  item.error = '';
  updateItem(item);
  const passwordBytes = typeof password === 'string' && password.length ? textEncoder.encode(password) : null;
  pending.push({ item, passwordBytes });
  pumpQueue();
}

async function pumpQueue() {
  if (!worker || workerBusy) return;
  const next = pending.shift();
  if (!next) return;
  const { item, passwordBytes } = next;
  workerBusy = true;
  activeDecode = item;
  item.status = 'working';
  item.stage = 'reading';
  updateItem(item);
  try {
    const transfer = [];
    let password = null;
    if (passwordBytes && passwordBytes.length) {
      password = passwordBytes.buffer.slice(passwordBytes.byteOffset, passwordBytes.byteOffset + passwordBytes.byteLength);
      transfer.push(password);
      passwordBytes.fill(0);
    }
    worker.postMessage({ type: 'decode', jobId: item.id, input: item.file, password }, transfer);
    if (item.view) item.view.passwordInput.value = '';
  } catch {
    workerBusy = false;
    activeDecode = null;
    item.status = 'error';
    item.error = 'The file could not be read.';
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
      item.error = 'This file cannot be opened by pipr. Check that it ends in .pipr, or ask the sender for a new copy.';
      updateItem(item);
    }
  } catch {
    item.status = 'error';
    item.error = 'The file could not be read.';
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
      zipSaveRequested: false,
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

}

function handleWorkerError(message) {
  const item = items.get(message.jobId);
  if (!item) {
    finishDecode(null);
    return;
  }
  if (message.code === 'password-required' || message.code === 'wrong-password') {
    item.status = 'password';
    item.passwordError = message.code === 'wrong-password'
      ? 'That password did not work. Check it and try again. If it still fails, ask the sender for a new copy.'
      : 'Enter the password the sender gave you.';
    if (item.view) item.view.passwordInput.select();
    item.error = '';
    updateItem(item);
    setTimeout(() => item.view?.passwordInput.focus(), 0);
  } else {
    item.status = 'error';
    item.error = message.message || 'This file could not be opened. Try downloading it again, or ask the sender for a new copy.';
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
      if (item.zipSaveRequested) {
        item.zipSaveRequested = false;
        downloadZip(item);
      }
    } else if (message.type === 'zipError') {
      const item = items.get(message.jobId);
      if (!item) return;
      if (message.result) item.resultBuffer = message.result;
      item.zipBuilding = false;
      item.zipError = message.message || 'The files could not be put into a zip. Try saving files one at a time.';
      item.zipSaveRequested = false;
      updateItem(item);
    }
  });

  worker.addEventListener('error', () => {
    if (activeDecode) {
      activeDecode.status = 'error';
      activeDecode.error = 'Opening stopped before the file was finished. Try again, or use a current browser.';
      updateItem(activeDecode);
      finishDecode(activeDecode);
    }
  });
} else {
  emptyState.querySelector('.drop-subtitle').textContent = 'This browser cannot open pipr files. Try a current version of Safari, Chrome, Firefox, or Edge.';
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
    item.creator.status = 'idle';
    item.creator.error = '';
    item.creator.shareStatus = '';
    item.creator.showNote = false;
    item.creator.resultBuffer = null;
    item.creator.archiveParts = null;
    item.creator.meta = null;
    queueCreatorFileMerge(item, files);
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

let dragDepth = 0;
function draggedFiles(event) {
  return Array.from(event.dataTransfer?.types || []).includes('Files');
}
function showDragOverlay(show) {
  if (dragOverlay) dragOverlay.hidden = !show;
  dropZone.classList.toggle('dragging', show);
}
window.addEventListener('dragenter', (event) => {
  if (!draggedFiles(event)) return;
  event.preventDefault();
  dragDepth += 1;
  showDragOverlay(true);
});
window.addEventListener('dragover', (event) => {
  if (!draggedFiles(event)) return;
  event.preventDefault();
  event.dataTransfer.dropEffect = 'copy';
  showDragOverlay(true);
});
window.addEventListener('dragleave', (event) => {
  if (!draggedFiles(event)) return;
  dragDepth = Math.max(0, dragDepth - 1);
  if (dragDepth === 0) showDragOverlay(false);
});
window.addEventListener('drop', (event) => {
  if (!draggedFiles(event)) return;
  event.preventDefault();
  dragDepth = 0;
  showDragOverlay(false);
  handleDrop(event.dataTransfer).catch(() => {
    showDropError('The dropped files could not be read.');
  });
});
window.addEventListener('keydown', (event) => {
  if (event.key === 'Escape') {
    dragDepth = 0;
    showDragOverlay(false);
  }
});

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
