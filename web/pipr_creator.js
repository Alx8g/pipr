import { Crc32, crc32 } from './zip_writer.js';
import { PPRX_CHUNK_SIZE, PPRX_HEADER_SIZE, PPRX_TAG_SIZE, derivePprxChunkNonce, makePprxChunkAad, makePprxV2Header, pprxChunkCount, pprxChunkPlainSize, writeBe64 } from './pipr_crypto.js';

const textEncoder = new TextEncoder();

export const CREATE_MEMORY_CAP_BYTES = 1024 * 1024 * 1024;
export const CREATE_MEMORY_CAP_LABEL = '1 GB';
export const CREATE_ENCRYPTED_MEMORY_CAP_BYTES = CREATE_MEMORY_CAP_BYTES;
export const CREATE_ENCRYPTED_MEMORY_CAP_LABEL = CREATE_MEMORY_CAP_LABEL;
export const CREATE_STREAM_BLOCK_SIZE = 2 * 1024 * 1024;
const CREATE_ENCRYPTED_STREAMING_THRESHOLD_BYTES = 32 * 1024 * 1024;
export const FAST_BLOCK_METHOD_STORE = 1;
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

export function asciiUppercase(value) {
  return value.replace(/[a-z]/g, (letter) => letter.toUpperCase());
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
  for (let index = 0; index < path.length; index += 1) {
    const code = path.charCodeAt(index);
    if (code >= 0xd800 && code <= 0xdbff) {
      const next = index + 1 < path.length ? path.charCodeAt(index + 1) : 0;
      if (next >= 0xdc00 && next <= 0xdfff) {
        index += 1;
        continue;
      }
      throw createError('File names must be valid Unicode.', 'invalid-path');
    }
    if (code >= 0xdc00 && code <= 0xdfff) {
      throw createError('File names must be valid Unicode.', 'invalid-path');
    }
  }
  for (const part of path.split('/')) {
    if (!part || part === '.' || part === '..') {
      throw createError('A file path cannot be archived safely.', 'invalid-path');
    }
    if (/^[A-Za-z]:/.test(part)) {
      throw createError('Drive style file paths cannot be archived.', 'invalid-path');
    }
    if (/[<>:"|?*]/.test(part)) {
      throw createError('File names cannot contain Windows punctuation such as colon, question mark, or pipe.', 'invalid-path');
    }
    const deviceBase = asciiUppercase(part.split('.')[0]);
    if (/^(CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])$/.test(deviceBase)) {
      throw createError('Windows device names cannot be archived.', 'invalid-path');
    }
    if (part.endsWith('.') || part.endsWith(' ')) {
      throw createError('File names cannot end in a dot or space.', 'invalid-path');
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
    const foldedPath = asciiUppercase(file.archivePath);
    if (seen.has(foldedPath)) {
      throw createError(`Two selected files use the same archive path or differ only by letter case: ${file.archivePath}`, 'create-input');
    }
    seen.add(foldedPath);
    totalBytes += file.size;
    if (totalBytes > CREATE_MEMORY_CAP_BYTES) {
      throw createError(`Browser creation is limited to ${CREATE_MEMORY_CAP_LABEL} of files.`, 'memory-cap');
    }
  }

  files.sort(compareCreatePaths);
  const solid = files.length > 1 || files.some((file) => file.archivePath.includes('/'));
  const directories = [];
  if (solid) {
    const seenDirectories = new Map();
    const filePaths = new Set(files.map((file) => asciiUppercase(file.archivePath)));
    for (const file of files) {
      for (const directory of parentDirectories(file.archivePath)) {
        const foldedDirectory = asciiUppercase(directory);
        if (filePaths.has(foldedDirectory)) {
          throw createError(`A file and folder use the same archive path ignoring letter case: ${directory}`, 'create-input');
        }
        const existingDirectory = seenDirectories.get(foldedDirectory);
        if (existingDirectory !== undefined && existingDirectory !== directory) {
          throw createError(`Two selected folders use names that differ only by letter case: ${directory}`, 'create-input');
        }
        if (existingDirectory === undefined) seenDirectories.set(foldedDirectory, directory);
      }
    }
    for (const path of Array.from(seenDirectories.values()).sort()) {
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

async function readFileRange(file, start, end) {
  if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start < 0 || end < start || end > file.size) {
    throw createError('A selected file range is invalid.', 'create-input');
  }
  const length = end - start;
  if (file.data) {
    const bytes = asUint8Array(file.data, 'file data').subarray(start, end);
    if (bytes.length !== length) throw createError('A selected file changed while it was being read.', 'create-input');
    return bytes;
  }
  const source = createFileSource(file);
  if (source && typeof source.slice === 'function') {
    const bytes = new Uint8Array(await source.slice(start, end).arrayBuffer());
    if (bytes.length !== length) throw createError('A selected file changed while it was being read.', 'create-input');
    return bytes;
  }
  if (source && typeof source.arrayBuffer === 'function' && start === 0 && end === file.size) {
    const bytes = new Uint8Array(await source.arrayBuffer());
    if (bytes.length !== length) throw createError('A selected file changed while it was being read.', 'create-input');
    return bytes;
  }
  throw createError('A selected file could not be read in ranges.', 'create-input');
}

function sliceSectionPiece(section, start, end, fallback) {
  if (section.bytes) return section.bytes.subarray(start, end);
  const file = section.file;
  if (file && file.data) return asUint8Array(file.data, 'file data').subarray(start, end);
  const source = file ? createFileSource(file) : null;
  if (source && typeof source.slice === 'function') return source.slice(start, end);
  return fallback;
}

function logicalSections(plan, manifest) {
  const sections = [];
  if (manifest && manifest.length) sections.push({ bytes: manifest, size: manifest.length });
  for (const file of plan.files) sections.push({ file, size: file.size });
  return sections;
}

async function readLogicalRange(sections, offset, length) {
  if (!Number.isSafeInteger(offset) || !Number.isSafeInteger(length) || offset < 0 || length < 0) {
    throw createError('Archive input range is invalid.', 'create-input');
  }
  if (length === 0) return { bytes: new Uint8Array(0), outputParts: [new Uint8Array(0)] };
  const end = offset + length;
  const byteParts = [];
  const outputParts = [];
  let sectionOffset = 0;
  let found = 0;
  for (const section of sections) {
    const sectionEnd = sectionOffset + section.size;
    const overlapStart = Math.max(offset, sectionOffset);
    const overlapEnd = Math.min(end, sectionEnd);
    if (overlapStart < overlapEnd) {
      const localStart = overlapStart - sectionOffset;
      const localEnd = overlapEnd - sectionOffset;
      const bytes = section.bytes
        ? section.bytes.subarray(localStart, localEnd)
        : await readFileRange(section.file, localStart, localEnd);
      if (bytes.length !== localEnd - localStart) {
        throw createError('A selected file changed while it was being read.', 'create-input');
      }
      byteParts.push(bytes);
      outputParts.push(sliceSectionPiece(section, localStart, localEnd, bytes));
      found += bytes.length;
    }
    sectionOffset = sectionEnd;
    if (sectionOffset >= end) break;
  }
  if (found !== length) throw createError('A selected file could not be read completely.', 'create-input');
  if (byteParts.length === 1) return { bytes: byteParts[0], outputParts };
  const bytes = new Uint8Array(length);
  let written = 0;
  for (const part of byteParts) {
    bytes.set(part, written);
    written += part.length;
  }
  return { bytes, outputParts };
}

async function crc32FileStreaming(file, streamCodec, progress, isCancelled) {
  streamCodec.beginFileCrc();
  let offset = 0;
  const chunkSize = 4 * 1024 * 1024;
  while (offset < file.size) {
    checkCancelled(isCancelled);
    const end = Math.min(file.size, offset + chunkSize);
    const bytes = await readFileRange(file, offset, end);
    await streamCodec.updateFileCrc(bytes);
    offset = end;
    progress.done += bytes.length;
    notify(progress.callback, 'reading', progress.done, progress.total);
  }
  return streamCodec.fileCrcValue() >>> 0;
}

async function buildSolidManifestStreaming(plan, streamCodec, onProgress, isCancelled) {
  const progress = { done: 0, total: plan.totalBytes, callback: onProgress };
  const crcValues = [];
  for (const file of plan.files) {
    crcValues.push(await crc32FileStreaming(file, streamCodec, progress, isCancelled));
  }
  notify(onProgress, 'reading', plan.totalBytes, plan.totalBytes);
  let dataSize = 0;
  const fileEntries = plan.files.map((file, index) => {
    file.dataOffset = dataSize;
    dataSize += file.size;
    return {
      type: 1,
      path: file.archivePath,
      mode: file.mode,
      mtimeSec: file.mtimeSec,
      mtimeNsec: file.mtimeNsec,
      size: file.size,
      crc32: crcValues[index],
    };
  });
  const entries = [...plan.directories, ...fileEntries];
  return serializeSolidManifest(entries, dataSize).manifest;
}

function pushUvar(writer, value) {
  writer.uvar(value);
}

export function buildFastStreamHeader(rawSize, blocks) {
  const writer = new ByteWriter();
  writer.push(0x45);
  writer.push(0x5a);
  writer.push(4);
  writer.push(0);
  pushUvar(writer, rawSize);
  pushUvar(writer, blocks.length);
  for (const block of blocks) {
    if (blocks.length > 1) pushUvar(writer, block.rawLength);
    pushUvar(writer, block.compressedLength);
    writer.push(block.method);
  }
  return writer.finish();
}

function outputPartLength(part) {
  if (!part) return 0;
  if (Number.isSafeInteger(part.size)) return part.size;
  if (Number.isSafeInteger(part.byteLength)) return part.byteLength;
  if (Number.isSafeInteger(part.length)) return part.length;
  return 0;
}

async function archivePartBytes(part) {
  if (part instanceof Uint8Array || part instanceof ArrayBuffer || ArrayBuffer.isView(part)) {
    return asUint8Array(part, 'archive part');
  }
  if (typeof Blob === 'function' && part instanceof Blob && typeof part.arrayBuffer === 'function') {
    return new Uint8Array(await part.arrayBuffer());
  }
  throw createError('A compressed archive part could not be read.', 'create-failed');
}

export async function concatenateArchiveParts(parts, expectedSize, isCancelled) {
  if (!Array.isArray(parts) || !Number.isSafeInteger(expectedSize) || expectedSize < 0) {
    throw createError('Compressed archive parts are invalid.', 'create-failed');
  }
  const output = new Uint8Array(expectedSize);
  let offset = 0;
  for (let index = 0; index < parts.length; index += 1) {
    checkCancelled(isCancelled);
    const bytes = await archivePartBytes(parts[index]);
    if (bytes.length > expectedSize - offset) {
      throw createError('Compressed archive parts have inconsistent sizes.', 'create-failed');
    }
    output.set(bytes, offset);
    offset += bytes.length;
    parts[index] = null;
  }
  if (offset !== expectedSize) {
    throw createError('Compressed archive parts have inconsistent sizes.', 'create-failed');
  }
  return output;
}

function requireStreamingCodec(streamCodec) {
  const required = [
    'beginFileCrc',
    'updateFileCrc',
    'fileCrcValue',
    'beginStreamHashes',
    'finishStreamHashes',
    'compressFastBlock',
  ];
  if (!streamCodec || required.some((name) => typeof streamCodec[name] !== 'function')) {
    throw createError('The streaming browser compressor is unavailable.', 'encoder-unavailable');
  }
  return streamCodec;
}

function compressedBlockParts(compressed, length, range) {
  if (!compressed || !Number.isSafeInteger(compressed.method) || !Number.isSafeInteger(compressed.payloadLength) || compressed.payloadLength < 0) {
    throw createError('The streaming compressor returned an invalid block.', 'create-failed');
  }
  let parts;
  if (compressed.method === FAST_BLOCK_METHOD_STORE) {
    if (compressed.payloadLength !== length) {
      throw createError('The streaming compressor returned an invalid stored block.', 'create-failed');
    }
    parts = range.outputParts;
  } else {
    if (!(compressed.payload instanceof Uint8Array) || compressed.payload.length !== compressed.payloadLength) {
      throw createError('The streaming compressor returned invalid compressed data.', 'create-failed');
    }
    parts = [compressed.payload];
  }
  const partLength = parts.reduce((sum, part) => sum + outputPartLength(part), 0);
  if (partLength !== compressed.payloadLength) {
    throw createError('The streaming compressor returned inconsistent block data.', 'create-failed');
  }
  return parts;
}

function streamCompressionResult(rawSize, blocks, payloadParts, hashes) {
  const rawSha256 = asUint8Array(hashes && hashes.sha256, 'raw SHA-256 digest');
  if (rawSha256.length !== 32 || !Number.isSafeInteger(hashes.crc32)) {
    throw createError('Archive input hashing failed.', 'create-failed');
  }
  const header = buildFastStreamHeader(rawSize, blocks);
  const compressedSize = header.length + blocks.reduce((sum, block) => sum + block.compressedLength, 0);
  return {
    header,
    payloadParts,
    compressedSize,
    rawCrc32: hashes.crc32 >>> 0,
    rawSha256,
  };
}

function nativeSha256Plan(rawSize) {
  const subtle = globalThis.crypto && globalThis.crypto.subtle;
  if (!subtle || rawSize <= 0 || rawSize > 128 * 1024 * 1024) return null;
  return { subtle, bytes: new Uint8Array(rawSize) };
}

async function finishLogicalHashes(streamCodec, nativePlan) {
  const hashes = await streamCodec.finishStreamHashes();
  if (nativePlan) {
    hashes.sha256 = new Uint8Array(await nativePlan.subtle.digest('SHA-256', nativePlan.bytes));
  }
  return hashes;
}

function parallelBlockWorkerCount(blockCount) {
  if (blockCount <= 1) return 1;
  const hardware = Number.isSafeInteger(globalThis.navigator?.hardwareConcurrency)
    ? globalThis.navigator.hardwareConcurrency
    : 4;
  return Math.max(1, Math.min(4, hardware - 1, blockCount));
}

async function compressLogicalStreamParallel(sections, rawSize, streamCodec, onProgress, isCancelled, blockEncoderFactory, workerCount) {
  const blockCount = Math.max(1, Math.ceil(rawSize / CREATE_STREAM_BLOCK_SIZE));
  const blocks = new Array(blockCount);
  const blockParts = new Array(blockCount);
  const workers = [];
  let firstError = null;
  try {
    for (let index = 0; index < workerCount; index += 1) {
      workers.push(await blockEncoderFactory());
    }
    const slots = workers.map((worker) => ({ worker, promise: null }));
    streamCodec.beginStreamHashes();
    const nativePlan = typeof streamCodec.updateStreamCrc32 === 'function' ? nativeSha256Plan(rawSize) : null;
    let offset = 0;
    for (let index = 0; index < blockCount; index += 1) {
      checkCancelled(isCancelled);
      if (firstError) throw firstError;
      const length = Math.max(0, Math.min(CREATE_STREAM_BLOCK_SIZE, rawSize - offset));
      const range = await readLogicalRange(sections, offset, length);
      if (nativePlan) {
        nativePlan.bytes.set(range.bytes, offset);
        await streamCodec.updateStreamCrc32(range.bytes);
      } else {
        await streamCodec.updateStreamHashes(range.bytes);
      }
      let slot = null;
      while (!(slot = slots.find((candidate) => !candidate.promise))) {
        await Promise.race(slots.map((candidate) => candidate.promise).filter(Boolean));
        checkCancelled(isCancelled);
        if (firstError) throw firstError;
      }
      slot.promise = Promise.resolve()
        .then(() => slot.worker.encode(range.bytes, index))
        .then((compressed) => {
          const parts = compressedBlockParts(compressed, length, range);
          blocks[index] = {
            rawLength: length,
            compressedLength: compressed.payloadLength,
            method: compressed.method,
          };
          blockParts[index] = parts;
        })
        .catch((error) => {
          if (!firstError) firstError = error;
        })
        .finally(() => {
          slot.promise = null;
        });
      offset += length;
      notify(onProgress, 'compressing', offset, rawSize);
    }
    if (offset !== rawSize) throw createError('Archive input could not be read completely.', 'create-input');
    for (;;) {
      const active = slots.map((candidate) => candidate.promise).filter(Boolean);
      if (!active.length) break;
      await Promise.race(active);
      if (firstError) throw firstError;
    }
    if (firstError) throw firstError;
    if (blocks.some((block) => !block) || blockParts.some((parts) => !parts)) {
      throw createError('The streaming compressor did not finish every block.', 'create-failed');
    }
    const hashes = await finishLogicalHashes(streamCodec, nativePlan);
    return streamCompressionResult(rawSize, blocks, blockParts.flat(), hashes);
  } finally {
    await Promise.all(workers.map((worker) => Promise.resolve()
      .then(() => (typeof worker.terminate === 'function' ? worker.terminate() : undefined))
      .catch(() => {})));
  }
}

async function compressLogicalStream(sections, rawSize, streamCodec, onProgress, isCancelled, blockEncoderFactory) {
  requireStreamingCodec(streamCodec);
  const blockCount = Math.max(1, Math.ceil(rawSize / CREATE_STREAM_BLOCK_SIZE));
  const workerCount = typeof blockEncoderFactory === 'function' &&
    typeof streamCodec.updateStreamHashes === 'function'
    ? parallelBlockWorkerCount(blockCount)
    : 1;
  if (workerCount > 1) {
    try {
      return await compressLogicalStreamParallel(
        sections,
        rawSize,
        streamCodec,
        onProgress,
        isCancelled,
        blockEncoderFactory,
        workerCount,
      );
    } catch (error) {
      if (error && error.code === 'encoder-unavailable') {
        // Nested workers are not universal.  The existing serial encoder is the
        // compatibility fallback; parallel output is identical either way.
      } else {
        throw error;
      }
    }
  }

  const blocks = [];
  const payloadParts = [];
  let offset = 0;
  streamCodec.beginStreamHashes();
  const nativePlan = typeof streamCodec.updateStreamCrc32 === 'function' ? nativeSha256Plan(rawSize) : null;
  for (let index = 0; index < blockCount; index += 1) {
    checkCancelled(isCancelled);
    const length = Math.max(0, Math.min(CREATE_STREAM_BLOCK_SIZE, rawSize - offset));
    const range = await readLogicalRange(sections, offset, length);
    if (nativePlan) {
      nativePlan.bytes.set(range.bytes, offset);
      await streamCodec.updateStreamCrc32(range.bytes);
    } else {
      await streamCodec.updateStreamHashes(range.bytes);
    }
    const compressed = await streamCodec.compressFastBlock(range.bytes);
    const parts = compressedBlockParts(compressed, length, range);
    blocks.push({
      rawLength: length,
      compressedLength: compressed.payloadLength,
      method: compressed.method,
    });
    payloadParts.push(...parts);
    offset += length;
    notify(onProgress, 'compressing', offset, rawSize);
  }
  if (offset !== rawSize) throw createError('Archive input could not be read completely.', 'create-input');
  const hashes = await finishLogicalHashes(streamCodec, nativePlan);
  return streamCompressionResult(rawSize, blocks, payloadParts, hashes);
}

async function createPiprArchiveStreaming(plan, options) {
  const streamCodec = requireStreamingCodec(options.streamCodec);
  const isCancelled = options.isCancelled;
  let manifest = new Uint8Array(0);
  if (plan.solid) {
    notify(options.onProgress, 'reading', 0, plan.totalBytes);
    manifest = await buildSolidManifestStreaming(plan, streamCodec, options.onProgress, isCancelled);
  }
  checkCancelled(isCancelled);
  const sections = logicalSections(plan, manifest);
  const rawSize = sections.reduce((sum, section) => sum + section.size, 0);
  notify(options.onProgress, 'hashing', 0, 0);
  const compressed = await compressLogicalStream(
    sections,
    rawSize,
    streamCodec,
    options.onProgress,
    isCancelled,
    options.blockEncoderFactory,
  );
  checkCancelled(isCancelled);
  const ppr2Header = buildPpr2Header({
    solid: plan.solid,
    inputName: plan.inputName,
    rawSize,
    rawSha256: compressed.rawSha256,
    rawCrc32: compressed.rawCrc32,
    compressedSize: compressed.compressedSize,
  });
  const archiveParts = [ppr2Header, compressed.header, ...compressed.payloadParts];
  const archiveSize = archiveParts.reduce((sum, part) => sum + outputPartLength(part), 0);
  return {
    archiveParts,
    archiveSize,
    streamed: true,
    solid: plan.solid,
    encrypted: false,
    rawSize,
    inputSize: plan.totalBytes,
    plainSize: archiveSize,
    fileCount: plan.files.length,
    directoryCount: plan.directories.length,
    inputName: plan.inputName,
    suggestedName: suggestedArchiveName(plan),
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

export function buildPpr2Header(options) {
  const rawSize = options && options.rawSize;
  const compressedSize = options && options.compressedSize;
  if (!Number.isSafeInteger(rawSize) || rawSize < 0 || !Number.isSafeInteger(compressedSize) || compressedSize < 0) {
    throw createError('Archive sizes are invalid.', 'create-failed');
  }
  const rawSha256 = asUint8Array(options && options.rawSha256, 'raw SHA-256 digest');
  if (rawSha256.length !== 32) throw createError('Raw SHA-256 digest is invalid.', 'create-failed');
  const rawCrc32 = options.rawCrc32 >>> 0;
  const solid = Boolean(options.solid);
  const inputName = options.inputName ? validateStoredName(options.inputName) : '';

  const nameBytes = inputName ? textEncoder.encode(inputName) : new Uint8Array(0);
  const hasName = nameBytes.length !== 0;
  const headerSize = 78 + (hasName ? 1 + nameBytes.length : 0);
  const header = new Uint8Array(headerSize);
  const view = new DataView(header.buffer);
  header.set([0x50, 0x50, 0x52, 0x32], 0);
  header[4] = hasName ? 3 : 1;
  header[5] = (solid ? 1 : 0) | (hasName ? 0x40 : 0);
  writeHeaderU64(view, 6, rawSize);
  header.set(rawSha256, 14);
  view.setUint32(46, rawCrc32, true);
  writeHeaderU64(view, 50, rawSize);
  writeHeaderU64(view, 58, 0);
  writeHeaderU64(view, 66, compressedSize);

  const headerCrc = new Crc32();
  headerCrc.update(header.subarray(0, 74));
  if (hasName) {
    headerCrc.update(Uint8Array.of(nameBytes.length));
    headerCrc.update(nameBytes);
  }
  view.setUint32(74, headerCrc.value(), true);
  if (hasName) {
    header[78] = nameBytes.length;
    header.set(nameBytes, 79);
  }
  return header;
}

export async function buildPpr2Archive(raw, options) {
  const bytes = asUint8Array(raw, 'raw archive payload');
  const compressFast = options && options.compressFast;
  if (typeof compressFast !== 'function') {
    throw createError('The browser compressor is unavailable.', 'encoder-unavailable');
  }
  const rawCrc32 = options && Number.isSafeInteger(options.precomputedCrc32) ? options.precomputedCrc32 >>> 0 : crc32(bytes);
  const rawSha256 = await sha256Bytes(bytes);
  if (options && typeof options.onProgress === 'function') options.onProgress({ stage: 'compressing', done: 0, total: 0 });
  const compressed = asUint8Array(await compressFast(bytes), 'compressed payload');
  const header = buildPpr2Header({
    solid: options && options.solid,
    inputName: options && options.inputName,
    rawSize: bytes.length,
    rawSha256,
    rawCrc32,
    compressedSize: compressed.length,
  });
  const archive = new Uint8Array(header.length + compressed.length);
  archive.set(header, 0);
  archive.set(compressed, header.length);
  return archive;
}

async function importPprxEncryptionKey(password, salt, deriveKey, cryptoObject, usage) {
  const keyBytes = asUint8Array(await deriveKey(password, salt), 'derived key');
  if (keyBytes.length !== 32) {
    keyBytes.fill(0);
    throw createError('Password key derivation failed.', 'create-failed');
  }
  try {
    return await cryptoObject.subtle.importKey('raw', keyBytes, { name: 'AES-GCM' }, false, [usage]);
  } finally {
    keyBytes.fill(0);
  }
}


function nonemptyPasswordValue(password) {
  if (typeof password === 'string') return password.length !== 0;
  if (password instanceof ArrayBuffer) return password.byteLength !== 0;
  if (ArrayBuffer.isView(password)) return password.byteLength !== 0;
  return false;
}

function requireWebCrypto(cryptoObject) {
  if (!cryptoObject || !cryptoObject.subtle || typeof cryptoObject.getRandomValues !== 'function') {
    throw createError('Encrypted archives need WebCrypto support in a secure browser context.', 'unsupported-browser');
  }
}

async function sealPprxChunk(cryptoObject, key, header, plainChunk, chunkIndex, finalChunk) {
  const nonce = derivePprxChunkNonce(header.subarray(28, 40), chunkIndex);
  const aad = makePprxChunkAad(header, chunkIndex, plainChunk.length, finalChunk);
  return new Uint8Array(await cryptoObject.subtle.encrypt(
    { name: 'AES-GCM', iv: nonce, additionalData: aad, tagLength: 128 },
    key,
    plainChunk,
  ));
}

class ArchivePartReader {
  constructor(parts) {
    this.parts = parts;
    this.index = 0;
    this.current = null;
    this.currentOffset = 0;
  }

  async prepare() {
    while (!this.current || this.currentOffset >= this.current.length) {
      if (this.index >= this.parts.length) return false;
      const part = this.parts[this.index];
      const bytes = await archivePartBytes(part);
      this.parts[this.index] = null;
      this.index += 1;
      this.currentOffset = 0;
      if (bytes.length === 0) continue;
      this.current = bytes;
    }
    return true;
  }

  advance(length) {
    this.currentOffset += length;
    if (this.currentOffset >= this.current.length) {
      this.current = null;
      this.currentOffset = 0;
    }
  }

  async readChunk(length, scratch) {
    if (length === 0) return { bytes: new Uint8Array(0), scratch: false };
    if (!(await this.prepare())) throw createError('Compressed archive parts have inconsistent sizes.', 'create-failed');
    const available = this.current.length - this.currentOffset;
    if (available >= length) {
      const bytes = this.current.subarray(this.currentOffset, this.currentOffset + length);
      this.advance(length);
      return { bytes, scratch: false };
    }
    let written = 0;
    while (written < length) {
      if (!(await this.prepare())) throw createError('Compressed archive parts have inconsistent sizes.', 'create-failed');
      const take = Math.min(length - written, this.current.length - this.currentOffset);
      scratch.set(this.current.subarray(this.currentOffset, this.currentOffset + take), written);
      written += take;
      this.advance(take);
    }
    return { bytes: scratch.subarray(0, length), scratch: true };
  }

  async atEnd() {
    return !(await this.prepare());
  }
}

export async function encryptPprxArchiveParts(parts, plainSize, password, deriveKey, options = {}) {
  if (!Array.isArray(parts)) throw createError('Compressed archive parts are invalid.', 'create-failed');
  if (!nonemptyPasswordValue(password)) {
    throw createError('Enter a password or turn encryption off.', 'password-required');
  }
  if (typeof deriveKey !== 'function') {
    throw createError('The browser encryption helper is unavailable.', 'encoder-unavailable');
  }
  const cryptoObject = globalThis.crypto;
  requireWebCrypto(cryptoObject);
  const chunkCount = pprxChunkCount(plainSize);
  const header = makePprxV2Header(plainSize, cryptoObject);
  const key = await importPprxEncryptionKey(password, header.slice(12, 28), deriveKey, cryptoObject, 'encrypt');
  const outputParts = [header];
  const reader = new ArchivePartReader(parts);
  const scratch = new Uint8Array(Math.min(PPRX_CHUNK_SIZE, Math.max(1, plainSize)));
  let archiveSize = PPRX_HEADER_SIZE;
  let plainDone = 0;
  for (let index = 0; index < chunkCount; index += 1) {
    checkCancelled(options.isCancelled);
    const length = pprxChunkPlainSize(plainSize, index);
    const chunk = await reader.readChunk(length, scratch);
    const sealed = await sealPprxChunk(cryptoObject, key, header, chunk.bytes, index, index + 1 === chunkCount);
    if (sealed.length !== length + PPRX_TAG_SIZE) throw createError('AES-GCM encryption returned an invalid chunk.', 'create-failed');
    outputParts.push(typeof Blob === 'function' ? new Blob([sealed]) : sealed);
    archiveSize += sealed.length;
    plainDone += length;
    if (chunk.scratch) chunk.bytes.fill(0);
    notify(options.onProgress, 'encrypting', plainDone, plainSize);
  }
  scratch.fill(0);
  if (!(await reader.atEnd())) throw createError('Compressed archive parts have inconsistent sizes.', 'create-failed');
  return { archiveParts: outputParts, archiveSize };
}

export async function encryptPprxArchive(plainArchive, password, deriveKey) {
  const plain = asUint8Array(plainArchive, 'plaintext archive');
  if (!nonemptyPasswordValue(password)) {
    throw createError('Enter a password or turn encryption off.', 'password-required');
  }
  if (typeof deriveKey !== 'function') {
    throw createError('The browser encryption helper is unavailable.', 'encoder-unavailable');
  }
  const cryptoObject = globalThis.crypto;
  requireWebCrypto(cryptoObject);

  const header = makePprxV2Header(plain.length, cryptoObject);
  const key = await importPprxEncryptionKey(password, header.slice(12, 28), deriveKey, cryptoObject, 'encrypt');
  const chunkCount = pprxChunkCount(plain.length);
  const output = new Uint8Array(PPRX_HEADER_SIZE + plain.length + chunkCount * PPRX_TAG_SIZE);
  output.set(header, 0);
  let inputOffset = 0;
  let outputOffset = PPRX_HEADER_SIZE;
  for (let index = 0; index < chunkCount; index += 1) {
    const length = pprxChunkPlainSize(plain.length, index);
    const sealed = await sealPprxChunk(
      cryptoObject,
      key,
      header,
      plain.subarray(inputOffset, inputOffset + length),
      index,
      index + 1 === chunkCount,
    );
    output.set(sealed, outputOffset);
    inputOffset += length;
    outputOffset += sealed.length;
  }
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
  let note = 'I sent you a pipr file. Open https://alx8g.github.io/pipr/ and choose the file. It may be in your Downloads folder. The page opens it on your device. You do not need to install anything, and the file is not uploaded.';
  if (encrypted) note += ' It needs the password I sent separately.';
  return note;
}

export async function createPiprArchive(inputFiles, options = {}) {
  const plan = planCreateFiles(inputFiles);
  const isCancelled = options.isCancelled;
  const encrypted = nonemptyPasswordValue(options.password);
  if (encrypted && plan.totalBytes > CREATE_ENCRYPTED_MEMORY_CAP_BYTES) {
    throw createError(`Encrypted browser creation is limited to ${CREATE_ENCRYPTED_MEMORY_CAP_LABEL} of files.`, 'memory-cap');
  }
  const streamLarge = options.streamCodec && plan.totalBytes > CREATE_ENCRYPTED_STREAMING_THRESHOLD_BYTES;
  const useStreamingCreate = options.forceStream || plan.totalBytes > CREATE_ENCRYPTED_MEMORY_CAP_BYTES || streamLarge;
  if (useStreamingCreate) {
    const streamed = await createPiprArchiveStreaming(plan, options);
    checkCancelled(isCancelled);
    if (!encrypted) {
      notify(options.onProgress, 'finishing', 0, 0);
      return streamed;
    }

    notify(options.onProgress, 'encrypting', 0, streamed.plainSize);
    const encryptedStream = await encryptPprxArchiveParts(
      streamed.archiveParts,
      streamed.plainSize,
      options.password,
      options.deriveKey,
      { onProgress: options.onProgress, isCancelled },
    );
    streamed.archiveParts = null;
    checkCancelled(isCancelled);
    notify(options.onProgress, 'finishing', 0, 0);
    return {
      archiveParts: encryptedStream.archiveParts,
      archiveSize: encryptedStream.archiveSize,
      streamed: true,
      solid: streamed.solid,
      encrypted,
      rawSize: streamed.rawSize,
      inputSize: streamed.inputSize,
      plainSize: streamed.plainSize,
      fileCount: streamed.fileCount,
      directoryCount: streamed.directoryCount,
      inputName: streamed.inputName,
      suggestedName: streamed.suggestedName,
    };
  }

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
