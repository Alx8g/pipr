import { Crc32, crc32 } from './zip_writer.js';

const textEncoder = new TextEncoder();

export const CREATE_MEMORY_CAP_BYTES = 128 * 1024 * 1024;
export const CREATE_MEMORY_CAP_LABEL = '128 MB';
export const CREATE_MAX_FILES = 4096;

export function createError(message, code = 'create-failed') {
  const error = new Error(message);
  error.code = code;
  return error;
}

function cancellationError() {
  return createError('Archive creation cancelled.', 'create-cancelled');
}

function checkCancelled(isCancelled) {
  if (typeof isCancelled === 'function' && isCancelled()) throw cancellationError();
}

function notify(callback, stage, done = 0, total = 0) {
  if (typeof callback === 'function') callback({ stage, done, total });
}

function asUint8Array(data, label) {
  if (data instanceof Uint8Array) return data;
  if (data instanceof ArrayBuffer) return new Uint8Array(data);
  if (ArrayBuffer.isView(data)) return new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  throw createError(`${label} must be binary data`, 'create-input');
}

function asciiLower(value) {
  return value.replace(/[A-Z]/g, (letter) => letter.toLowerCase());
}

function basenameOf(path) {
  const slash = path.lastIndexOf('/');
  return slash === -1 ? path : path.slice(slash + 1);
}

function extensionOf(path) {
  const base = basenameOf(path);
  const dot = base.lastIndexOf('.');
  if (dot === -1 || dot === 0) return '';
  return asciiLower(base.slice(dot + 1));
}

function reverseLowerBasename(path) {
  return Array.from(asciiLower(basenameOf(path))).reverse().join('');
}

function compareCreatePaths(a, b) {
  const extensionA = extensionOf(a.archivePath);
  const extensionB = extensionOf(b.archivePath);
  if (extensionA !== extensionB) return extensionA < extensionB ? -1 : 1;
  const reverseA = reverseLowerBasename(a.archivePath);
  const reverseB = reverseLowerBasename(b.archivePath);
  if (reverseA !== reverseB) return reverseA < reverseB ? -1 : 1;
  if (a.size !== b.size) return a.size - b.size;
  if (a.archivePath !== b.archivePath) return a.archivePath < b.archivePath ? -1 : 1;
  return 0;
}

export function validateArchivePath(path) {
  if (typeof path !== 'string' || path.length === 0) {
    throw createError('A file name is empty.', 'invalid-path');
  }
  const bytes = textEncoder.encode(path);
  if (bytes.length > 4096) {
    throw createError('A file name is too long for a pipr archive.', 'invalid-path');
  }
  if (path.includes('\0')) {
    throw createError('File names cannot contain NUL bytes.', 'invalid-path');
  }
  if (path.startsWith('/')) {
    throw createError('Absolute file paths cannot be archived.', 'invalid-path');
  }
  if (path.includes('\\')) {
    throw createError('File names with backslashes are not supported in browser creation.', 'invalid-path');
  }
  if (/[\x00-\x1f\x7f]/.test(path)) {
    throw createError('File names with control characters are not supported in browser creation.', 'invalid-path');
  }
  for (const part of path.split('/')) {
    if (!part || part === '.' || part === '..') {
      throw createError('A file path cannot be archived safely.', 'invalid-path');
    }
    if (/^[A-Za-z]:/.test(part)) {
      throw createError('Drive style file paths cannot be archived.', 'invalid-path');
    }
    if (textEncoder.encode(part).length > 255) {
      throw createError('A file name is too long for common filesystems.', 'invalid-path');
    }
  }
  return path;
}

export function validateStoredName(name) {
  validateArchivePath(name);
  if (name.includes('/') || name === '.' || name === '..') {
    throw createError('A file name cannot be stored in the archive header.', 'invalid-path');
  }
  if (textEncoder.encode(name).length > 255) {
    throw createError('A file name is too long for the archive header.', 'invalid-path');
  }
  return name;
}

function timestampParts(value) {
  let milliseconds;
  if (value instanceof Date) milliseconds = value.getTime();
  else if (Number.isFinite(value)) milliseconds = value;
  else milliseconds = Date.now();
  if (!Number.isFinite(milliseconds)) milliseconds = Date.now();
  const sec = Math.floor(milliseconds / 1000);
  const nsec = Math.max(0, Math.min(999999999, Math.round((milliseconds - sec * 1000) * 1000000)));
  return { sec, nsec };
}

function utf8ByteLength(value) {
  return textEncoder.encode(value).length;
}

function truncateUtf8(value, maxBytes) {
  if (utf8ByteLength(value) <= maxBytes) return value;
  let result = '';
  let bytes = 0;
  for (const character of value) {
    const characterBytes = utf8ByteLength(character);
    if (bytes + characterBytes > maxBytes) break;
    result += character;
    bytes += characterBytes;
  }
  return result;
}

function numberedCreateFileName(directory, stem, extension, index) {
  const marker = ` ${index}`;
  const stemBytesAvailable = 255 - utf8ByteLength(marker) - utf8ByteLength(extension);
  if (stemBytesAvailable >= 0) {
    const candidateStem = truncateUtf8(stem, stemBytesAvailable);
    return `${directory}${candidateStem}${marker}${extension}`;
  }
  const base = `${stem}${extension}`;
  const baseBytesAvailable = 255 - utf8ByteLength(marker);
  return `${directory}${truncateUtf8(base, baseBytesAvailable)}${marker}`;
}

function createFileSource(file) {
  return file && file.source && typeof file.source === 'object' ? file.source : file;
}

export function createFileArchivePath(file) {
  if (file && typeof file.path === 'string' && file.path) return file.path;
  if (file && typeof file.webkitRelativePath === 'string' && file.webkitRelativePath) return file.webkitRelativePath;
  return file && typeof file.name === 'string' ? file.name : '';
}

function createFileSize(file) {
  const source = createFileSource(file);
  if (Number.isSafeInteger(file?.size)) return file.size;
  return Number.isSafeInteger(source?.size) ? source.size : 0;
}

function createFileModified(file) {
  const source = createFileSource(file);
  if (Number.isSafeInteger(file?.lastModified)) return file.lastModified;
  return Number.isSafeInteger(source?.lastModified) ? source.lastModified : 0;
}

function createFileMergeKey(file) {
  const identityPath = file?.originalPath || createFileArchivePath(file);
  return [
    identityPath,
    file?.name || createFileSource(file)?.name || '',
    createFileSize(file),
    createFileModified(file),
  ].join('\u0000');
}

async function createFileSourcesEqual(first, second) {
  const firstSource = createFileSource(first);
  const secondSource = createFileSource(second);
  if (firstSource === secondSource) return true;
  if (!firstSource || !secondSource) return false;
  if (createFileSize(first) !== createFileSize(second)) return false;
  if (typeof firstSource.slice !== 'function' || typeof secondSource.slice !== 'function') return false;

  const size = createFileSize(first);
  const chunkSize = 4 * 1024 * 1024;
  for (let offset = 0; offset < size; offset += chunkSize) {
    const end = Math.min(size, offset + chunkSize);
    const [firstBuffer, secondBuffer] = await Promise.all([
      firstSource.slice(offset, end).arrayBuffer(),
      secondSource.slice(offset, end).arrayBuffer(),
    ]);
    const firstBytes = new Uint8Array(firstBuffer);
    const secondBytes = new Uint8Array(secondBuffer);
    if (firstBytes.length !== secondBytes.length) return false;
    for (let index = 0; index < firstBytes.length; index += 1) {
      if (firstBytes[index] !== secondBytes[index]) return false;
    }
  }
  return true;
}

function createPathIndex(paths) {
  const index = { filePaths: new Set(), directoryPaths: new Set() };
  for (const path of paths) addCreatePathToIndex(index, path);
  return index;
}

function addCreatePathToIndex(index, path) {
  index.filePaths.add(path);
  for (const directory of parentDirectories(path)) index.directoryPaths.add(directory);
}

function createFilePathInUse(path, pathIndex) {
  if (pathIndex.filePaths.has(path) || pathIndex.directoryPaths.has(path)) return true;
  for (const directory of parentDirectories(path)) {
    if (pathIndex.filePaths.has(directory)) return true;
  }
  return false;
}

function uniqueCreateFilePath(path, pathIndex, suffixCounters) {
  if (!createFilePathInUse(path, pathIndex)) return path;
  const slash = path.lastIndexOf('/');
  const directory = slash === -1 ? '' : `${path.slice(0, slash + 1)}`;
  const base = slash === -1 ? path : path.slice(slash + 1);
  const dot = base.lastIndexOf('.');
  const stem = dot > 0 ? base.slice(0, dot) : base;
  const extension = dot > 0 ? base.slice(dot) : '';
  let index = suffixCounters.get(path) || 2;
  for (;;) {
    const candidates = [numberedCreateFileName(directory, stem, extension, index)];
    const rootCandidate = numberedCreateFileName('', stem, extension, index);
    if (rootCandidate !== candidates[0]) candidates.push(rootCandidate);
    for (const candidate of candidates) {
      if (!createFilePathInUse(candidate, pathIndex)) {
        suffixCounters.set(path, index + 1);
        return candidate;
      }
    }
    index += 1;
  }
}

function createFileWithPath(file, archivePath) {
  const originalPath = createFileArchivePath(file);
  if (archivePath === originalPath) return file;
  const source = createFileSource(file);
  const entry = {
    source,
    path: archivePath,
    originalPath: file?.originalPath || originalPath,
    name: file?.name || source?.name || '',
    size: createFileSize(file),
    lastModified: createFileModified(file),
  };
  if (Number.isSafeInteger(file?.mode)) entry.mode = file.mode;
  return entry;
}

export async function mergeCreateFiles(existingFiles, addedFiles) {
  const merged = [...existingFiles];
  const pathIndex = createPathIndex(merged.map(createFileArchivePath));
  const suffixCounters = new Map();
  for (const addedFile of addedFiles) {
    const addedKey = createFileMergeKey(addedFile);
    let duplicate = false;
    for (const existingFile of merged) {
      if (createFileMergeKey(existingFile) !== addedKey) continue;
      if (await createFileSourcesEqual(existingFile, addedFile)) {
        duplicate = true;
        break;
      }
    }
    if (duplicate) continue;
    const archivePath = uniqueCreateFilePath(createFileArchivePath(addedFile), pathIndex, suffixCounters);
    const entry = createFileWithPath(addedFile, archivePath);
    merged.push(entry);
    addCreatePathToIndex(pathIndex, archivePath);
  }
  return merged;
}

function fileDescriptor(input, index) {
  if (!input || typeof input !== 'object') {
    throw createError('Browser creation received an invalid file.', 'create-input');
  }
  const source = input.source && typeof input.source === 'object' ? input.source : input;
  const explicitPath = typeof input.path === 'string' ? input.path
    : typeof input.relativePath === 'string' ? input.relativePath
    : typeof source.webkitRelativePath === 'string' && source.webkitRelativePath ? source.webkitRelativePath
    : '';
  const sourceName = typeof input.name === 'string' && input.name ? input.name
    : typeof source.name === 'string' ? source.name
    : '';
  const archivePath = validateArchivePath(explicitPath || sourceName || `file-${index + 1}`);
  const data = input.data !== undefined ? asUint8Array(input.data, 'file data') : null;
  const rawSize = Number.isSafeInteger(input.size) ? input.size
    : Number.isSafeInteger(source.size) ? source.size
    : data ? data.length
    : NaN;
  if (!Number.isSafeInteger(rawSize) || rawSize < 0) {
    throw createError('A file size is unavailable.', 'create-input');
  }
  const stamp = timestampParts(input.lastModified ?? input.mtime ?? source.lastModified);
  return {
    source,
    data,
    archivePath,
    size: rawSize,
    mode: Number.isSafeInteger(input.mode) ? input.mode & 0o777 : 0o644,
    mtimeSec: stamp.sec,
    mtimeNsec: stamp.nsec,
    dataOffset: 0,
  };
}

function parentDirectories(path) {
  const directories = [];
  let slash = path.indexOf('/');
  while (slash !== -1) {
    directories.push(path.slice(0, slash));
    slash = path.indexOf('/', slash + 1);
  }
  return directories;
}

export function planCreateFiles(inputFiles) {
  if (!Array.isArray(inputFiles) || inputFiles.length === 0) {
    throw createError('Choose files before creating an archive.', 'create-input');
  }
  if (inputFiles.length > CREATE_MAX_FILES) {
    throw createError(`Browser creation is limited to ${CREATE_MAX_FILES} files.`, 'memory-cap');
  }
  const files = inputFiles.map(fileDescriptor);
  const seen = new Set();
  let totalBytes = 0;
  for (const file of files) {
    if (seen.has(file.archivePath)) {
      throw createError(`Two selected files use the same archive path: ${file.archivePath}`, 'create-input');
    }
    seen.add(file.archivePath);
    totalBytes += file.size;
    if (totalBytes > CREATE_MEMORY_CAP_BYTES) {
      throw createError(`Browser creation is limited to ${CREATE_MEMORY_CAP_LABEL} of files.`, 'memory-cap');
    }
  }

  files.sort(compareCreatePaths);
  const solid = files.length > 1 || files.some((file) => file.archivePath.includes('/'));
  const directories = [];
  if (solid) {
    const seenDirectories = new Set();
    const filePaths = new Set(files.map((file) => file.archivePath));
    for (const file of files) {
      for (const directory of parentDirectories(file.archivePath)) {
        if (filePaths.has(directory)) {
          throw createError(`A file and folder use the same archive path: ${directory}`, 'create-input');
        }
        if (!seenDirectories.has(directory)) seenDirectories.add(directory);
      }
    }
    for (const path of Array.from(seenDirectories).sort()) {
      directories.push({
        type: 2,
        path,
        mode: 0o755,
        mtimeSec: 0,
        mtimeNsec: 0,
        size: 0,
        crc32: 0,
      });
    }
  }
  return {
    files,
    directories,
    solid,
    totalBytes,
    inputName: solid ? '' : validateStoredName(files[0].archivePath),
  };
}

class ByteWriter {
  constructor() {
    this.parts = [];
    this.length = 0;
  }

  push(byte) {
    this.parts.push(Uint8Array.of(byte & 0xff));
    this.length += 1;
  }

  write(bytes) {
    if (!bytes.length) return;
    this.parts.push(bytes);
    this.length += bytes.length;
  }

  uvar(value) {
    let remaining = value;
    while (remaining >= 0x80) {
      this.push((remaining % 0x80) | 0x80);
      remaining = Math.floor(remaining / 0x80);
    }
    this.push(remaining);
  }

  u32le(value) {
    const position = this.length;
    this.push(value & 0xff);
    this.push((value >>> 8) & 0xff);
    this.push((value >>> 16) & 0xff);
    this.push((value >>> 24) & 0xff);
    return position;
  }

  finish() {
    const output = new Uint8Array(this.length);
    let offset = 0;
    for (const part of this.parts) {
      output.set(part, offset);
      offset += part.length;
    }
    return output;
  }
}

function zigzagEncode(value) {
  return value >= 0 ? value * 2 : (-value * 2) - 1;
}

export function serializeSolidManifest(entries, dataSize) {
  const writer = new ByteWriter();
  writer.write(textEncoder.encode('PSLD'));
  writer.push(1);
  writer.push(0);
  writer.push(0);
  writer.push(0);
  writer.uvar(entries.length);
  writer.uvar(dataSize);
  const crcPositions = [];
  for (const entry of entries) {
    const pathBytes = textEncoder.encode(entry.path);
    writer.push(entry.type);
    writer.uvar(pathBytes.length);
    writer.uvar(entry.mode);
    writer.uvar(zigzagEncode(entry.mtimeSec));
    writer.uvar(entry.mtimeNsec);
    writer.uvar(entry.size);
    crcPositions.push(writer.u32le(entry.crc32 >>> 0));
    writer.write(pathBytes);
  }
  return { manifest: writer.finish(), crcPositions };
}

async function readFileChunks(file, emit) {
  if (file.data) {
    await emit(file.data);
    return;
  }
  const source = file.source;
  if (source && typeof source.stream === 'function') {
    const reader = source.stream().getReader();
    try {
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        if (value && value.length) await emit(asUint8Array(value, 'file chunk'));
      }
    } finally {
      if (typeof reader.releaseLock === 'function') reader.releaseLock();
    }
    return;
  }
  if (source && typeof source.arrayBuffer === 'function') {
    const bytes = new Uint8Array(await source.arrayBuffer());
    if (bytes.length) await emit(bytes);
    return;
  }
  throw createError('A selected file could not be read.', 'create-input');
}

function writeU32leAt(bytes, offset, value) {
  bytes[offset] = value & 0xff;
  bytes[offset + 1] = (value >>> 8) & 0xff;
  bytes[offset + 2] = (value >>> 16) & 0xff;
  bytes[offset + 3] = (value >>> 24) & 0xff;
}

export async function packSolidStream(plan, onProgress, isCancelled) {
  let dataSize = 0;
  for (const file of plan.files) {
    file.dataOffset = dataSize;
    dataSize += file.size;
  }
  const fileEntries = plan.files.map((file) => ({
    type: 1,
    path: file.archivePath,
    mode: file.mode,
    mtimeSec: file.mtimeSec,
    mtimeNsec: file.mtimeNsec,
    size: file.size,
    crc32: 0,
  }));
  const entries = [...plan.directories, ...fileEntries];
  const { manifest, crcPositions } = serializeSolidManifest(entries, dataSize);
  const stream = new Uint8Array(manifest.length + dataSize);
  stream.set(manifest, 0);
  let readDone = 0;
  for (let fileIndex = 0; fileIndex < plan.files.length; fileIndex += 1) {
    const file = plan.files[fileIndex];
    const fileCrc = new Crc32();
    let written = 0;
    await readFileChunks(file, async (chunk) => {
      checkCancelled(isCancelled);
      if (written + chunk.length > file.size) {
        throw createError('A selected file changed while it was being read.', 'create-input');
      }
      const target = manifest.length + file.dataOffset + written;
      stream.set(chunk, target);
      fileCrc.update(chunk);
      written += chunk.length;
      readDone += chunk.length;
      notify(onProgress, 'reading', readDone, plan.totalBytes);
    });
    if (written !== file.size) {
      throw createError('A selected file could not be read completely.', 'create-input');
    }
    writeU32leAt(stream, crcPositions[plan.directories.length + fileIndex], fileCrc.value());
  }
  notify(onProgress, 'reading', plan.totalBytes, plan.totalBytes);
  return {
    stream,
    rawCrc32: crc32(stream),
    fileCount: plan.files.length,
    directoryCount: plan.directories.length,
  };
}

export async function readSingleFile(plan, onProgress, isCancelled) {
  const file = plan.files[0];
  const stream = new Uint8Array(file.size);
  const rawCrc = new Crc32();
  let written = 0;
  await readFileChunks(file, async (chunk) => {
    checkCancelled(isCancelled);
    if (written + chunk.length > file.size) {
      throw createError('The selected file changed while it was being read.', 'create-input');
    }
    stream.set(chunk, written);
    rawCrc.update(chunk);
    written += chunk.length;
    notify(onProgress, 'reading', written, file.size);
  });
  if (written !== file.size) {
    throw createError('The selected file could not be read completely.', 'create-input');
  }
  notify(onProgress, 'reading', file.size, file.size);
  return {
    stream,
    rawCrc32: rawCrc.value(),
    fileCount: 1,
    directoryCount: 0,
  };
}

async function sha256Bytes(bytes) {
  const subtle = globalThis.crypto && globalThis.crypto.subtle;
  if (!subtle) {
    throw createError('Secure browser crypto is required to create a pipr archive.', 'unsupported-browser');
  }
  return new Uint8Array(await subtle.digest('SHA-256', bytes));
}

function writeHeaderU64(view, offset, value) {
  view.setBigUint64(offset, BigInt(value), true);
}

export async function buildPpr2Archive(raw, options) {
  const bytes = asUint8Array(raw, 'raw archive payload');
  const solid = Boolean(options && options.solid);
  const inputName = options && options.inputName ? validateStoredName(options.inputName) : '';
  const compressFast = options && options.compressFast;
  if (typeof compressFast !== 'function') {
    throw createError('The browser compressor is unavailable.', 'encoder-unavailable');
  }
  const rawCrc32 = options && Number.isSafeInteger(options.precomputedCrc32) ? options.precomputedCrc32 >>> 0 : crc32(bytes);
  const rawSha256 = await sha256Bytes(bytes);
  if (options && typeof options.onProgress === 'function') options.onProgress({ stage: 'compressing', done: 0, total: 0 });
  const compressed = asUint8Array(await compressFast(bytes), 'compressed payload');

  const nameBytes = inputName ? textEncoder.encode(inputName) : new Uint8Array(0);
  const hasName = nameBytes.length !== 0;
  const headerSize = 78 + (hasName ? 1 + nameBytes.length : 0);
  const archive = new Uint8Array(headerSize + compressed.length);
  const view = new DataView(archive.buffer);
  archive.set([0x50, 0x50, 0x52, 0x32], 0);
  archive[4] = hasName ? 3 : 1;
  archive[5] = (solid ? 1 : 0) | (hasName ? 0x40 : 0);
  writeHeaderU64(view, 6, bytes.length);
  archive.set(rawSha256, 14);
  view.setUint32(46, rawCrc32, true);
  writeHeaderU64(view, 50, bytes.length);
  writeHeaderU64(view, 58, 0);
  writeHeaderU64(view, 66, compressed.length);

  const headerCrc = new Crc32();
  headerCrc.update(archive.subarray(0, 74));
  if (hasName) {
    headerCrc.update(Uint8Array.of(nameBytes.length));
    headerCrc.update(nameBytes);
  }
  view.setUint32(74, headerCrc.value(), true);
  if (hasName) {
    archive[78] = nameBytes.length;
    archive.set(nameBytes, 79);
  }
  archive.set(compressed, headerSize);
  return archive;
}

function writeBe64(bytes, offset, value) {
  let remaining = BigInt(value);
  for (let i = 7; i >= 0; i -= 1) {
    bytes[offset + i] = Number(remaining & 0xffn);
    remaining >>= 8n;
  }
}

export async function encryptPprxArchive(plainArchive, password, deriveKey) {
  const plain = asUint8Array(plainArchive, 'plaintext archive');
  if (typeof password !== 'string' || password.length === 0) {
    throw createError('Enter a password or turn encryption off.', 'password-required');
  }
  if (typeof deriveKey !== 'function') {
    throw createError('The browser encryption helper is unavailable.', 'encoder-unavailable');
  }
  const cryptoObject = globalThis.crypto;
  if (!cryptoObject || !cryptoObject.subtle || typeof cryptoObject.getRandomValues !== 'function') {
    throw createError('Encrypted archives need WebCrypto support in a secure browser context.', 'unsupported-browser');
  }

  const header = new Uint8Array(48);
  header.set([0x50, 0x50, 0x52, 0x58, 1, 1, 1, 0, 17, 8, 1, 0], 0);
  cryptoObject.getRandomValues(header.subarray(12, 28));
  cryptoObject.getRandomValues(header.subarray(28, 40));
  writeBe64(header, 40, plain.length);

  const keyBytes = asUint8Array(await deriveKey(password, header.slice(12, 28)), 'derived key');
  if (keyBytes.length !== 32) {
    keyBytes.fill(0);
    throw createError('Password key derivation failed.', 'create-failed');
  }
  let key;
  try {
    key = await cryptoObject.subtle.importKey('raw', keyBytes, { name: 'AES-GCM' }, false, ['encrypt']);
  } finally {
    keyBytes.fill(0);
  }
  const encrypted = new Uint8Array(await cryptoObject.subtle.encrypt(
    {
      name: 'AES-GCM',
      iv: header.subarray(28, 40),
      additionalData: header,
      tagLength: 128,
    },
    key,
    plain,
  ));
  const output = new Uint8Array(header.length + encrypted.length);
  output.set(header, 0);
  output.set(encrypted, header.length);
  return output;
}

function commonRootDirectory(files) {
  let root = null;
  for (const file of files) {
    const slash = file.archivePath.indexOf('/');
    if (slash === -1) return '';
    const component = file.archivePath.slice(0, slash);
    if (root === null) root = component;
    else if (root !== component) return '';
  }
  return root || '';
}

export function suggestedArchiveName(plan) {
  if (!plan.solid) return `${plan.inputName}.pipr`;
  const root = commonRootDirectory(plan.files);
  return `${root || 'files'}.pipr`;
}

export function recipientNote(encrypted) {
  let note = 'Open this pipr archive in any browser with zero install (files stay on your device): https://alx8g.github.io/pipr/';
  if (encrypted) note += ' It is password protected. Use the password I sent separately.';
  return note;
}

export async function createPiprArchive(inputFiles, options = {}) {
  const plan = planCreateFiles(inputFiles);
  const isCancelled = options.isCancelled;
  checkCancelled(isCancelled);
  notify(options.onProgress, 'reading', 0, plan.totalBytes);
  const packed = plan.solid
    ? await packSolidStream(plan, options.onProgress, isCancelled)
    : await readSingleFile(plan, options.onProgress, isCancelled);
  checkCancelled(isCancelled);

  notify(options.onProgress, 'hashing', 0, 0);
  const plainArchive = await buildPpr2Archive(packed.stream, {
    solid: plan.solid,
    inputName: plan.inputName,
    compressFast: options.compressFast,
    precomputedCrc32: packed.rawCrc32,
    onProgress: options.onProgress,
  });
  checkCancelled(isCancelled);

  const encrypted = typeof options.password === 'string' && options.password.length !== 0;
  let archive = plainArchive;
  if (encrypted) {
    notify(options.onProgress, 'encrypting', 0, 0);
    archive = await encryptPprxArchive(plainArchive, options.password, options.deriveKey);
    plainArchive.fill(0);
  }
  checkCancelled(isCancelled);
  notify(options.onProgress, 'finishing', 0, 0);
  return {
    archive,
    solid: plan.solid,
    encrypted,
    rawSize: packed.stream.length,
    inputSize: plan.totalBytes,
    plainSize: plainArchive.length,
    fileCount: packed.fileCount,
    directoryCount: packed.directoryCount,
    inputName: plan.inputName,
    suggestedName: suggestedArchiveName(plan),
  };
}
