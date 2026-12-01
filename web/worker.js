import { Crc32, createZip, createZipParts } from './zip_writer.js';
import { FAST_BLOCK_METHOD_STORE, asciiUppercase, createPiprArchive, validateArchivePath, validateStoredName } from './pipr_creator.js';
import {
  PPRX_HEADER_SIZE,
  PPRX_TAG_SIZE,
  PPRX_VERSION_1,
  PPRX_VERSION_2,
  derivePprxChunkNonce,
  isEncryptedContainer,
  makePprxChunkAad,
  parsePprxHeader,
  pprxChunkCipherOffset,
  pprxChunkPlainSize,
} from './pipr_crypto.js';

export {
  PPRX_HEADER_SIZE,
  PPRX_TAG_SIZE,
  isEncryptedContainer,
  parsePprxHeader,
} from './pipr_crypto.js';

const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder();
const utf8FatalDecoder = new TextDecoder('utf-8', { fatal: true });

export const BROWSER_DECODE_MEMORY_CAP_BYTES = 256 * 1024 * 1024;
export const BROWSER_DECODE_STREAM_DATA_CAP_BYTES = 1024 * 1024 * 1024;
export const BROWSER_DECODE_STREAM_RAW_CAP_BYTES = BROWSER_DECODE_STREAM_DATA_CAP_BYTES + 64 * 1024 * 1024;
export const BROWSER_DECODE_STREAM_ARCHIVE_CAP_BYTES = BROWSER_DECODE_STREAM_RAW_CAP_BYTES + 16 * 1024 * 1024;
export const BROWSER_DECODE_MAX_ENTRIES = 8192;
const FAST_STREAM_BLOCK_SIZE = 2 * 1024 * 1024;
const FAST_METHOD_RLE = 2;
const FAST_METHOD_LZ = 4;

function codedError(message, code) {
  const error = new Error(message);
  error.code = code;
  return error;
}

function asUint8Array(data, label) {
  if (data instanceof Uint8Array) return data;
  if (data instanceof ArrayBuffer) return new Uint8Array(data);
  if (ArrayBuffer.isView(data)) return new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  throw new TypeError(`${label} must be binary data`);
}

export function isPpr2Archive(data) {
  const bytes = asUint8Array(data, 'archive');
  return bytes.length >= 4 && bytes[0] === 0x50 && bytes[1] === 0x50 && bytes[2] === 0x52 && bytes[3] === 0x32;
}

function blobLike(value) {
  return value && typeof value === 'object' && Number.isSafeInteger(value.size) &&
    typeof value.slice === 'function';
}

function archiveInputSize(input) {
  if (blobLike(input)) return input.size;
  return asUint8Array(input, 'archive').length;
}

async function readArchiveRange(input, start, end) {
  if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start < 0 || end < start || end > archiveInputSize(input)) {
    throw codedError('archive input range is invalid', 'decode-failed');
  }
  if (blobLike(input)) return new Uint8Array(await input.slice(start, end).arrayBuffer());
  return asUint8Array(input, 'archive').subarray(start, end);
}

function post(message, transfer) {
  const scope = globalThis.self;
  if (scope && typeof scope.postMessage === 'function') {
    if (transfer) scope.postMessage(message, transfer);
    else scope.postMessage(message);
  }
}

function progress(jobId, stage) {
  post({ type: 'progress', jobId, stage });
}

function errorInfo(error) {
  return {
    code: error && typeof error.code === 'string' ? error.code : 'decode-failed',
    message: error instanceof Error ? error.message : String(error),
  };
}

let decoderPromise = null;

async function loadDecoder() {
  let imported;
  try {
    imported = await import('./pipr_decoder.js');
  } catch {
    throw codedError('the pipr decoder module could not be loaded', 'decoder-unavailable');
  }
  const createPiprDecoder = imported.default;
  if (typeof createPiprDecoder !== 'function') {
    throw codedError('the pipr decoder module has no default factory export', 'decoder-unavailable');
  }
  let module;
  try {
    module = await createPiprDecoder();
  } catch {
    throw codedError('the pipr decoder module could not be initialized', 'decoder-unavailable');
  }
  const required = [
    '_malloc',
    '_free',
    '_pipr_wasm_scrypt',
    '_pipr_wasm_compress_fast',
    '_pipr_wasm_compress_fast_block',
    '_pipr_wasm_decompress_fast_block',
    '_pipr_wasm_crc32_begin',
    '_pipr_wasm_crc32_update',
    '_pipr_wasm_crc32_value',
    '_pipr_wasm_sha256_begin',
    '_pipr_wasm_sha256_update',
    '_pipr_wasm_sha256_final',
    '_pipr_wasm_decode',
    '_pipr_wasm_result_ptr',
    '_pipr_wasm_result_len',
    '_pipr_wasm_result_meta_ptr',
    '_pipr_wasm_result_meta_len',
    '_pipr_wasm_last_error_ptr',
    '_pipr_wasm_free_result',
  ];
  if (!module || required.some((name) => typeof module[name] !== 'function') || !(module.HEAPU8 instanceof Uint8Array)) {
    throw codedError('the pipr decoder module is incomplete', 'decoder-unavailable');
  }
  return module;
}

async function getDecoder() {
  if (!decoderPromise) decoderPromise = loadDecoder();
  try {
    return await decoderPromise;
  } catch (error) {
    decoderPromise = null;
    throw error;
  }
}

function heap(module) {
  if (!(module.HEAPU8 instanceof Uint8Array)) {
    throw codedError('the pipr decoder memory view is unavailable', 'decoder-unavailable');
  }
  return module.HEAPU8;
}

function checkRange(module, ptr, length, label) {
  if (!Number.isSafeInteger(ptr) || !Number.isSafeInteger(length) || ptr < 0 || length < 0) {
    throw codedError(`invalid ${label} pointer`, 'decoder-error');
  }
  const memory = heap(module);
  if (length !== 0 && (ptr >= memory.length || ptr + length > memory.length)) {
    throw codedError(`out of range ${label} pointer`, 'decoder-error');
  }
  return memory;
}

function writeModuleBytes(module, ptr, bytes, label) {
  if (bytes.length === 0) return;
  checkRange(module, ptr, bytes.length, label).set(bytes, ptr);
}

function copyModuleBytes(module, ptr, length, label) {
  if (length === 0) return new Uint8Array(0);
  return checkRange(module, ptr, length, label).slice(ptr, ptr + length);
}

function wipeModuleBytes(module, ptr, length) {
  try {
    if (length !== 0) checkRange(module, ptr, length, 'wipe').fill(0, ptr, ptr + length);
  } catch {
  }
}

function readCString(module, ptr) {
  if (!Number.isSafeInteger(ptr) || ptr <= 0) return '';
  const memory = heap(module);
  if (ptr >= memory.length) return '';
  const limit = Math.min(memory.length, ptr + 4096);
  let end = ptr;
  while (end < limit && memory[end] !== 0) end += 1;
  return textDecoder.decode(memory.subarray(ptr, end));
}

function passwordBytesFromValue(password) {
  if (typeof password === 'string') return textEncoder.encode(password);
  if (password instanceof ArrayBuffer) return new Uint8Array(password);
  if (ArrayBuffer.isView(password)) return new Uint8Array(password.buffer, password.byteOffset, password.byteLength);
  return new Uint8Array(0);
}

async function deriveKeyBytes(module, password, container) {
  const passwordBytes = passwordBytesFromValue(password);
  if (passwordBytes.length === 0) {
    throw codedError('encrypted archive requires a password', 'password-required');
  }
  let passwordPtr = 0;
  let saltPtr = 0;
  let keyPtr = 0;
  try {
    passwordPtr = module._malloc(passwordBytes.length);
    saltPtr = module._malloc(container.salt.length);
    keyPtr = module._malloc(32);
    if (!passwordPtr || !saltPtr || !keyPtr) throw codedError('decoder memory allocation failed', 'decoder-error');
    writeModuleBytes(module, passwordPtr, passwordBytes, 'password');
    writeModuleBytes(module, saltPtr, container.salt, 'salt');
    const ok = module._pipr_wasm_scrypt(
      passwordPtr,
      passwordBytes.length,
      saltPtr,
      container.salt.length,
      container.logN,
      container.r,
      container.p,
      keyPtr,
    );
    if (ok !== 1) throw codedError('password key derivation failed', 'decoder-error');
    return copyModuleBytes(module, keyPtr, 32, 'key');
  } finally {
    passwordBytes.fill(0);
    if (passwordPtr) {
      wipeModuleBytes(module, passwordPtr, passwordBytes.length);
      module._free(passwordPtr);
    }
    if (saltPtr) module._free(saltPtr);
    if (keyPtr) {
      wipeModuleBytes(module, keyPtr, 32);
      module._free(keyPtr);
    }
  }
}

async function importPprxKey(module, password, container) {
  if (passwordBytesFromValue(password).length === 0) {
    throw codedError('encrypted archive requires a password', 'password-required');
  }
  if (!globalThis.crypto || !globalThis.crypto.subtle) {
    throw codedError('encrypted archives need WebCrypto support in a secure browser context', 'unsupported-browser');
  }
  const keyBytes = await deriveKeyBytes(module, password, container);
  try {
    return await globalThis.crypto.subtle.importKey('raw', keyBytes, { name: 'AES-GCM' }, false, ['decrypt']);
  } finally {
    keyBytes.fill(0);
  }
}

async function decryptPprxChunk(key, container, chunkIndex, sealed) {
  const length = pprxChunkPlainSize(container.plainSize, chunkIndex);
  const nonce = derivePprxChunkNonce(container.nonce, chunkIndex);
  const aad = makePprxChunkAad(container.header, chunkIndex, length, chunkIndex + 1 === container.chunkCount);
  try {
    return new Uint8Array(await globalThis.crypto.subtle.decrypt(
      { name: 'AES-GCM', iv: nonce, additionalData: aad, tagLength: 128 },
      key,
      sealed,
    ));
  } catch {
    throw codedError('wrong password or encrypted archive is corrupt', 'wrong-password');
  }
}

export async function decryptPprx(module, bytes, password, jobId) {
  const input = asUint8Array(bytes, 'encrypted archive');
  const container = parsePprxHeader(input);
  const key = await importPprxKey(module, password, container);
  progress(jobId, 'decrypting');
  if (container.version === PPRX_VERSION_1) {
    try {
      const plain = await globalThis.crypto.subtle.decrypt(
        {
          name: 'AES-GCM',
          iv: container.nonce,
          additionalData: container.header,
          tagLength: 128,
        },
        key,
        input.subarray(PPRX_HEADER_SIZE),
      );
      return new Uint8Array(plain);
    } catch {
      throw codedError('wrong password or encrypted archive is corrupt', 'wrong-password');
    }
  }

  const plain = new Uint8Array(container.plainSize);
  let plainOffset = 0;
  for (let index = 0; index < container.chunkCount; index += 1) {
    const length = pprxChunkPlainSize(container.plainSize, index);
    const sealedOffset = pprxChunkCipherOffset(index);
    const decrypted = await decryptPprxChunk(
      key,
      container,
      index,
      input.subarray(sealedOffset, sealedOffset + length + PPRX_TAG_SIZE),
    );
    if (decrypted.length !== length) throw codedError('wrong password or encrypted archive is corrupt', 'wrong-password');
    plain.set(decrypted, plainOffset);
    decrypted.fill(0);
    plainOffset += length;
  }
  return plain;
}

function requireInteger(value, label) {
  if (!Number.isSafeInteger(value) || value < 0) throw codedError(`invalid ${label} in decoder metadata`, 'decoder-error');
  return value;
}

function metadataPath(path, storedName = false) {
  try {
    return storedName ? validateStoredName(path) : validateArchivePath(path);
  } catch {
    throw codedError('decoder metadata has an unsafe path', 'decoder-error');
  }
}

export function validateMetadata(value, dataLength) {
  if (!value || typeof value !== 'object') throw codedError('decoder metadata is not an object', 'decoder-error');
  if (typeof value.solid !== 'boolean') throw codedError('decoder metadata has an invalid solid flag', 'decoder-error');
  const rawSize = requireInteger(value.rawSize, 'raw size');
  const backend = typeof value.backend === 'string' && value.backend.length !== 0 ? value.backend : 'unknown';
  if (!value.solid) {
    if (typeof value.filename !== 'string' || value.filename.length === 0) {
      throw codedError('decoder metadata has no filename', 'decoder-error');
    }
    return { solid: false, filename: metadataPath(value.filename, true), rawSize, backend };
  }
  if (!Array.isArray(value.entries)) throw codedError('decoder metadata has no entry list', 'decoder-error');
  const entries = value.entries.map((entry, index) => {
    if (!entry || typeof entry !== 'object' || typeof entry.path !== 'string' || entry.path.length === 0) {
      throw codedError(`decoder metadata entry ${index + 1} has no path`, 'decoder-error');
    }
    const offset = requireInteger(entry.offset, 'entry offset');
    const size = requireInteger(entry.size, 'entry size');
    const isDir = Boolean(entry.isDir);
    if (!isDir && (offset > dataLength || size > dataLength - offset)) {
      throw codedError(`decoder metadata entry is outside the payload: ${entry.path}`, 'decoder-error');
    }
    const mode = Number.isSafeInteger(entry.mode) && entry.mode >= 0 ? entry.mode : undefined;
    const crc32 = Number.isSafeInteger(entry.crc32) && entry.crc32 >= 0 ? entry.crc32 >>> 0 : undefined;
    return { path: metadataPath(entry.path), offset, size, isDir, mode, crc32 };
  });
  const exactPaths = new Set();
  const foldedPaths = new Set();
  const filePaths = new Set();
  for (const entry of entries) {
    const foldedPath = asciiUppercase(entry.path);
    if (exactPaths.has(entry.path) || foldedPaths.has(foldedPath)) {
      throw codedError('decoder metadata entries have duplicate paths or names that differ only by letter case', 'decoder-error');
    }
    exactPaths.add(entry.path);
    foldedPaths.add(foldedPath);
    if (!entry.isDir) filePaths.add(foldedPath);
  }
  for (const entry of entries) {
    let slash = entry.path.indexOf('/');
    while (slash !== -1) {
      if (filePaths.has(asciiUppercase(entry.path.slice(0, slash)))) {
        throw codedError('decoder metadata has a file path blocking a descendant path', 'decoder-error');
      }
      slash = entry.path.indexOf('/', slash + 1);
    }
  }
  const intervals = entries
    .filter((entry) => !entry.isDir && entry.size !== 0)
    .slice()
    .sort((a, b) => a.offset - b.offset);
  let end = 0;
  for (const entry of intervals) {
    if (entry.offset < end) throw codedError('decoder metadata entries overlap', 'decoder-error');
    end = entry.offset + entry.size;
  }
  entries.sort((a, b) => (a.path < b.path ? -1 : a.path > b.path ? 1 : 0));
  return { solid: true, rawSize, backend, entries };
}

export function solidZipEntries(meta, data) {
  const blobPayload = blobLike(data);
  const bytes = blobPayload ? null : asUint8Array(data, 'decoded payload');
  return meta.entries.map((entry) => {
    let crc32 = Number.isSafeInteger(entry.crc32) ? entry.crc32 >>> 0 : undefined;
    let entryData = new Uint8Array(0);
    if (!entry.isDir) {
      entryData = blobPayload ? data.slice(entry.offset, entry.offset + entry.size) : bytes.subarray(entry.offset, entry.offset + entry.size);
      if (crc32 === undefined) {
        if (blobPayload) throw codedError(`decoder metadata entry lacks a CRC-32: ${entry.path}`, 'decoder-error');
        const crc = new Crc32();
        crc.update(entryData);
        crc32 = crc.value();
      }
    }
    return {
      name: entry.path,
      isDir: entry.isDir,
      mode: entry.mode,
      crc32,
      data: entryData,
    };
  });
}

async function decodeArchiveAtModulePtr(module, inputPtr, inputLength, jobId) {
  progress(jobId, 'decoding');
  let freeResult = false;
  try {
    const ok = module._pipr_wasm_decode(inputPtr, inputLength);
    if (ok !== 1) {
      const detail = readCString(module, module._pipr_wasm_last_error_ptr());
      throw codedError(detail || 'archive decoding failed', 'decode-failed');
    }
    freeResult = true;
    const resultPtr = Number(module._pipr_wasm_result_ptr());
    const resultLength = Number(module._pipr_wasm_result_len());
    const metaPtr = Number(module._pipr_wasm_result_meta_ptr());
    const metaLength = Number(module._pipr_wasm_result_meta_len());
    const result = copyModuleBytes(module, resultPtr, resultLength, 'result');
    const metaBytes = copyModuleBytes(module, metaPtr, metaLength, 'metadata');
    module._pipr_wasm_free_result();
    freeResult = false;
    let rawMeta;
    try {
      rawMeta = JSON.parse(textDecoder.decode(metaBytes));
    } catch {
      throw codedError('decoder metadata is not valid JSON', 'decoder-error');
    }
    const meta = validateMetadata(rawMeta, result.length);
    return { data: result, meta };
  } finally {
    if (freeResult) {
      try {
        module._pipr_wasm_free_result();
      } catch {
      }
    }
  }
}

export async function decodePlainArchive(module, bytes, jobId, wipeAfterCopy) {
  const input = asUint8Array(bytes, 'archive');
  let inputPtr = 0;
  try {
    inputPtr = module._malloc(Math.max(1, input.length));
    if (!inputPtr) throw codedError('decoder memory allocation failed', 'decoder-error');
    writeModuleBytes(module, inputPtr, input, 'archive');
    if (wipeAfterCopy) input.fill(0);
    return await decodeArchiveAtModulePtr(module, inputPtr, input.length, jobId);
  } finally {
    if (inputPtr) module._free(inputPtr);
  }
}

async function copyInputToModule(module, input, ptr, length) {
  if (!blobLike(input)) {
    writeModuleBytes(module, ptr, asUint8Array(input, 'archive'), 'archive');
    return;
  }
  const copyChunk = 4 * 1024 * 1024;
  let offset = 0;
  while (offset < length) {
    const end = Math.min(length, offset + copyChunk);
    writeModuleBytes(module, ptr + offset, await readArchiveRange(input, offset, end), 'archive');
    offset = end;
  }
}

async function decryptV2InputToModule(module, input, ptr, container, key) {
  for (let index = 0; index < container.chunkCount; index += 1) {
    const length = pprxChunkPlainSize(container.plainSize, index);
    const sealedOffset = pprxChunkCipherOffset(index);
    const sealed = await readArchiveRange(input, sealedOffset, sealedOffset + length + PPRX_TAG_SIZE);
    const decrypted = await decryptPprxChunk(key, container, index, sealed);
    if (decrypted.length !== length) throw codedError('wrong password or encrypted archive is corrupt', 'wrong-password');
    writeModuleBytes(module, ptr + index * container.chunkSize, decrypted, 'plaintext archive');
    decrypted.fill(0);
  }
}

function browserMemoryCapError() {
  return codedError('archive exceeds the browser decoder memory limit of 256 MiB; use a streamed fast archive or the native app', 'memory-cap');
}

function browserStreamCapError() {
  return codedError('archive exceeds the browser streaming decoder limit of 1 GiB of file data', 'memory-cap');
}

function readLe64(bytes, offset) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const value = view.getBigUint64(offset, true);
  if (value > BigInt(Number.MAX_SAFE_INTEGER)) return null;
  return Number(value);
}

function readLe32(bytes, offset) {
  return new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getUint32(offset, true);
}

class PlaintextArchiveReader {
  constructor(input, plainSize, container = null, key = null) {
    this.input = input;
    this.plainSize = plainSize;
    this.container = container;
    this.key = key;
    this.position = 0;
    this.chunkIndex = -1;
    this.chunk = null;
  }

  wipeCurrentChunk() {
    if (this.chunk) this.chunk.fill(0);
    this.chunk = null;
    this.chunkIndex = -1;
  }

  async encryptedChunk(index) {
    if (this.chunkIndex === index && this.chunk) return this.chunk;
    this.wipeCurrentChunk();
    const length = pprxChunkPlainSize(this.container.plainSize, index);
    const sealedOffset = pprxChunkCipherOffset(index);
    const sealed = await readArchiveRange(this.input, sealedOffset, sealedOffset + length + PPRX_TAG_SIZE);
    const decrypted = await decryptPprxChunk(this.key, this.container, index, sealed);
    if (blobLike(this.input) && sealed !== decrypted) sealed.fill(0);
    if (decrypted.length !== length) throw codedError('wrong password or encrypted archive is corrupt', 'wrong-password');
    this.chunk = decrypted;
    this.chunkIndex = index;
    return decrypted;
  }

  async readExact(length) {
    if (!Number.isSafeInteger(length) || length < 0 || length > this.plainSize - this.position) {
      throw codedError('archive stream is truncated', 'decode-failed');
    }
    if (!this.container) {
      const out = await readArchiveRange(this.input, this.position, this.position + length);
      this.position += length;
      return out.length === length ? out : (() => { throw codedError('archive stream is truncated', 'decode-failed'); })();
    }
    const out = new Uint8Array(length);
    let written = 0;
    while (written < length) {
      const plainOffset = this.position + written;
      const index = Math.floor(plainOffset / this.container.chunkSize);
      const within = plainOffset - index * this.container.chunkSize;
      const chunk = await this.encryptedChunk(index);
      const take = Math.min(length - written, chunk.length - within);
      out.set(chunk.subarray(within, within + take), written);
      written += take;
      if (within + take >= chunk.length) this.wipeCurrentChunk();
    }
    this.position += length;
    return out;
  }

  destroy() {
    this.wipeCurrentChunk();
  }
}

function streamUnsupported() {
  return codedError('archive is not a bounded browser fast stream', 'stream-unsupported');
}

async function readStreamingUvar(reader, unsupported) {
  let value = 0n;
  let shift = 0n;
  for (let index = 0; index < 10; index += 1) {
    const byte = (await reader.readExact(1))[0];
    if (index === 9 && byte > 1) throw unsupported();
    value |= BigInt(byte & 0x7f) << shift;
    if ((byte & 0x80) === 0) {
      if (value > BigInt(Number.MAX_SAFE_INTEGER)) throw unsupported();
      return Number(value);
    }
    shift += 7n;
  }
  throw unsupported();
}

async function probeFastStreamArchive(reader, plainSize) {
  const unsupported = streamUnsupported;
  try {
    if (plainSize < 78 + 8) throw unsupported();
    const fixed = await reader.readExact(78);
    if (!isPpr2Archive(fixed)) throw unsupported();
    const version = fixed[4];
    if (![1, 2, 3].includes(version)) throw unsupported();
    const flags = fixed[5];
    const backend = ((flags >> 2) & 3) | ((flags & 0x20) ? 4 : 0);
    const solid = (flags & 1) !== 0;
    const hasFilters = (flags & 2) !== 0;
    const storeLane = (flags & 0x10) !== 0;
    const hasName = (flags & 0x40) !== 0;
    if ((flags & 0x80) !== 0 || backend !== 0 || hasFilters || storeLane || (hasName && version !== 3)) throw unsupported();
    let variable = new Uint8Array(0);
    let inputName = '';
    if (hasName) {
      const nameLength = (await reader.readExact(1))[0];
      if (!nameLength) throw unsupported();
      variable = new Uint8Array(1 + nameLength);
      variable[0] = nameLength;
      variable.set(await reader.readExact(nameLength), 1);
      try {
        inputName = validateStoredName(utf8FatalDecoder.decode(variable.subarray(1)));
      } catch {
        throw unsupported();
      }
    }
    const crc = new Crc32();
    crc.update(fixed.subarray(0, 74));
    crc.update(variable);
    if ((crc.value() >>> 0) !== readLe32(fixed, 74)) throw unsupported();
    const rawSize = readLe64(fixed, 6);
    const filteredSize = readLe64(fixed, 50);
    const filterMetaSize = readLe64(fixed, 58);
    const backendSize = readLe64(fixed, 66);
    if (rawSize === null || filteredSize === null || filterMetaSize === null || backendSize === null) throw unsupported();
    if (rawSize !== filteredSize || filterMetaSize !== 0) throw unsupported();
    if (rawSize > BROWSER_DECODE_STREAM_RAW_CAP_BYTES || backendSize > BROWSER_DECODE_STREAM_ARCHIVE_CAP_BYTES) throw browserStreamCapError();
    if (reader.position + backendSize !== plainSize) throw unsupported();
    const rawSha256 = fixed.slice(14, 46);
    const rawCrc32 = readLe32(fixed, 46);

    const streamStart = reader.position;
    const magic = await reader.readExact(4);
    if (magic[0] !== 0x45 || magic[1] !== 0x5a || magic[2] !== 4 || magic[3] !== 0) throw unsupported();
    const streamRawSize = await readStreamingUvar(reader, unsupported);
    const blockCount = await readStreamingUvar(reader, unsupported);
    if (streamRawSize !== rawSize) throw unsupported();
    const expectedBlocks = rawSize === 0 ? 1 : Math.ceil(rawSize / FAST_STREAM_BLOCK_SIZE);
    if (blockCount !== expectedBlocks) throw unsupported();
    const blocks = [];
    let compressedTotal = 0;
    let rawOffset = 0;
    for (let index = 0; index < blockCount; index += 1) {
      const expectedLength = Math.max(0, Math.min(FAST_STREAM_BLOCK_SIZE, rawSize - rawOffset));
      const rawLength = blockCount > 1 ? await readStreamingUvar(reader, unsupported) : expectedLength;
      const compressedLength = await readStreamingUvar(reader, unsupported);
      const method = (await reader.readExact(1))[0];
      if (rawLength !== expectedLength || compressedLength > FAST_STREAM_BLOCK_SIZE * 2 ||
          ![FAST_BLOCK_METHOD_STORE, FAST_METHOD_RLE, FAST_METHOD_LZ].includes(method)) throw unsupported();
      blocks.push({ rawLength, compressedLength, method });
      compressedTotal += compressedLength;
      rawOffset += rawLength;
    }
    if (rawOffset !== rawSize || reader.position + compressedTotal !== plainSize) throw unsupported();
    if (reader.position - streamStart + compressedTotal !== backendSize) throw unsupported();
    return { solid, inputName, rawSize, rawSha256, rawCrc32, blocks };
  } catch (error) {
    if (error && (error.code === 'stream-unsupported' || error.code === 'decode-failed')) return null;
    throw error;
  }
}

async function decompressFastStreamBlock(module, compressed, block) {
  let inputPtr = 0;
  let freeResult = false;
  try {
    inputPtr = module._malloc(Math.max(1, compressed.length));
    if (!inputPtr) throw codedError('decoder memory allocation failed', 'decoder-error');
    writeModuleBytes(module, inputPtr, compressed, 'compressed stream block');
    compressed.fill(0);
    const ok = module._pipr_wasm_decompress_fast_block(inputPtr, compressed.length, block.method, block.rawLength, 1);
    if (ok !== 1) {
      const detail = readCString(module, module._pipr_wasm_last_error_ptr());
      throw codedError(detail || 'fast stream block decompression failed', 'decode-failed');
    }
    freeResult = true;
    const resultPtr = Number(module._pipr_wasm_result_ptr());
    const resultLength = Number(module._pipr_wasm_result_len());
    if (resultLength !== block.rawLength) throw codedError('fast stream block length mismatch', 'decode-failed');
    const result = copyModuleBytes(module, resultPtr, resultLength, 'stream block');
    module._pipr_wasm_free_result();
    freeResult = false;
    return result;
  } finally {
    if (freeResult) {
      try { module._pipr_wasm_free_result(); } catch {}
    }
    if (inputPtr) module._free(inputPtr);
  }
}

async function* iterateFastStreamBlocks(module, reader, blocks) {
  for (const block of blocks) {
    const compressed = await reader.readExact(block.compressedLength);
    yield await decompressFastStreamBlock(module, compressed, block);
  }
}

class AsyncBlockByteReader {
  constructor(iterator) {
    this.iterator = iterator;
    this.current = null;
    this.offset = 0;
    this.position = 0;
    this.done = false;
  }

  async fill() {
    while (!this.current || this.offset >= this.current.length) {
      if (this.done) return false;
      const next = await this.iterator.next();
      if (next.done) {
        this.done = true;
        return false;
      }
      this.current = next.value;
      this.offset = 0;
    }
    return true;
  }

  async readPieces(length) {
    if (!Number.isSafeInteger(length) || length < 0) throw codedError('invalid stream read length', 'decoder-error');
    const pieces = [];
    let remaining = length;
    while (remaining) {
      if (!(await this.fill())) throw codedError('decompressed stream is truncated', 'decode-failed');
      const take = Math.min(remaining, this.current.length - this.offset);
      pieces.push(this.current.subarray(this.offset, this.offset + take));
      this.offset += take;
      this.position += take;
      remaining -= take;
    }
    return pieces;
  }

  async readExact(length) {
    const pieces = await this.readPieces(length);
    if (pieces.length === 1 && pieces[0].byteOffset === 0 && pieces[0].byteLength === pieces[0].buffer.byteLength) return pieces[0];
    const out = new Uint8Array(length);
    let offset = 0;
    for (const piece of pieces) {
      out.set(piece, offset);
      offset += piece.length;
    }
    return out;
  }

  async finish() {
    if (await this.fill()) throw codedError('decompressed stream has trailing bytes', 'decode-failed');
  }
}

async function readManifestUvar(reader) {
  return readStreamingUvar(reader, () => codedError('corrupt solid archive number', 'decode-failed'));
}

function validStreamingPath(path) {
  try {
    validateArchivePath(path);
    return true;
  } catch {
    return false;
  }
}

async function parseStreamingSolidManifest(reader, rawSize) {
  const start = reader.position;
  const head = await reader.readExact(8);
  if (head[0] !== 0x50 || head[1] !== 0x53 || head[2] !== 0x4c || head[3] !== 0x44 ||
      head[4] !== 1 || head[5] !== 0 || head[6] !== 0 || head[7] !== 0) return null;
  const count = await readManifestUvar(reader);
  const dataSize = await readManifestUvar(reader);
  if (count > BROWSER_DECODE_MAX_ENTRIES || dataSize > BROWSER_DECODE_STREAM_DATA_CAP_BYTES) throw browserStreamCapError();
  const entries = [];
  let dataOffset = 0;
  const paths = new Set();
  const foldedPaths = new Set();
  const filePaths = new Set();
  for (let index = 0; index < count; index += 1) {
    const type = (await reader.readExact(1))[0];
    if (type !== 1 && type !== 2) return null;
    const pathLength = await readManifestUvar(reader);
    const mode = await readManifestUvar(reader);
    await readManifestUvar(reader);
    const nsec = await readManifestUvar(reader);
    const size = await readManifestUvar(reader);
    if (!pathLength || pathLength > 4096 || mode > 0o777 || nsec > 999999999) return null;
    const crcBytes = await reader.readExact(4);
    const crc32 = readLe32(crcBytes, 0);
    let path;
    try {
      path = utf8FatalDecoder.decode(await reader.readExact(pathLength));
    } catch {
      return null;
    }
    const foldedPath = asciiUppercase(path);
    if (!validStreamingPath(path) || paths.has(path) || foldedPaths.has(foldedPath)) return null;
    paths.add(path);
    foldedPaths.add(foldedPath);
    const isDir = type === 2;
    if (isDir) {
      if (size !== 0 || crc32 !== 0) return null;
      entries.push({ path, offset: 0, size: 0, isDir: true, mode, crc32: 0 });
    } else {
      entries.push({ path, offset: dataOffset, size, isDir: false, mode, crc32 });
      filePaths.add(asciiUppercase(path));
      dataOffset += size;
    }
  }
  if (dataOffset !== dataSize || reader.position - start + dataSize !== rawSize) return null;
  for (const path of paths) {
    let slash = path.indexOf('/');
    while (slash !== -1) {
      if (filePaths.has(asciiUppercase(path.slice(0, slash)))) return null;
      slash = path.indexOf('/', slash + 1);
    }
  }
  entries.sort((a, b) => (a.path < b.path ? -1 : a.path > b.path ? 1 : 0));
  return { entries, dataSize };
}

async function collectStreamingPayload(reader, entries, dataSize) {
  const files = entries.filter((entry) => !entry.isDir).sort((a, b) => a.offset - b.offset);
  let expectedOffset = 0;
  for (const file of files) {
    if (file.offset !== expectedOffset) throw codedError('solid stream file offsets are not contiguous', 'decode-failed');
    expectedOffset += file.size;
  }
  if (expectedOffset !== dataSize) throw codedError('solid stream payload size mismatch', 'decode-failed');
  const parts = [];
  let fileIndex = 0;
  let fileRemaining = files.length && files[0].size;
  let fileCrc = new Crc32();
  const advanceEmptyFiles = () => {
    while (fileIndex < files.length && files[fileIndex].size === 0) {
      if ((fileCrc.value() >>> 0) !== files[fileIndex].crc32) {
        throw codedError(`CRC-32 mismatch for ${files[fileIndex].path}`, 'decode-failed');
      }
      fileIndex += 1;
      fileCrc = new Crc32();
      fileRemaining = fileIndex < files.length ? files[fileIndex].size : 0;
    }
  };
  advanceEmptyFiles();
  let remaining = dataSize;
  while (remaining) {
    const pieces = await reader.readPieces(Math.min(4 * 1024 * 1024, remaining));
    for (const piece of pieces) {
      parts.push(piece);
      let pieceOffset = 0;
      while (pieceOffset < piece.length) {
        if (fileIndex >= files.length) throw codedError('solid stream payload extends beyond manifest', 'decode-failed');
        const take = Math.min(piece.length - pieceOffset, fileRemaining);
        fileCrc.update(piece.subarray(pieceOffset, pieceOffset + take));
        pieceOffset += take;
        fileRemaining -= take;
        if (fileRemaining === 0) {
          if ((fileCrc.value() >>> 0) !== files[fileIndex].crc32) {
            throw codedError(`CRC-32 mismatch for ${files[fileIndex].path}`, 'decode-failed');
          }
          fileIndex += 1;
          fileCrc = new Crc32();
          fileRemaining = fileIndex < files.length ? files[fileIndex].size : 0;
          advanceEmptyFiles();
        }
      }
      remaining -= piece.length;
    }
  }
  if (fileIndex !== files.length) throw codedError('solid stream payload is truncated', 'decode-failed');
  return parts;
}

function finishModuleStreamHashes(module) {
  let digestPtr = 0;
  try {
    digestPtr = module._malloc(32);
    if (!digestPtr) throw codedError('decoder memory allocation failed', 'decoder-error');
    if (module._pipr_wasm_sha256_final(digestPtr) !== 1) throw codedError('archive SHA-256 finalization failed', 'decoder-error');
    return {
      crc32: module._pipr_wasm_crc32_value() >>> 0,
      sha256: copyModuleBytes(module, digestPtr, 32, 'SHA-256 digest'),
    };
  } finally {
    if (digestPtr) module._free(digestPtr);
  }
}

async function collectSingleStreamPayload(reader, rawSize) {
  const parts = [];
  let remaining = rawSize;
  while (remaining) {
    const pieces = await reader.readPieces(Math.min(4 * 1024 * 1024, remaining));
    parts.push(...pieces);
    remaining -= pieces.reduce((sum, piece) => sum + piece.length, 0);
  }
  return parts;
}

async function decodeFastStreamArchive(module, reader, stream, jobId) {
  progress(jobId, 'decoding');
  module._pipr_wasm_crc32_begin();
  module._pipr_wasm_sha256_begin();
  const iterator = iterateFastStreamBlocks(module, reader, stream.blocks);
  const bytes = new AsyncBlockByteReader(iterator);
  let parts;
  let rawMeta;
  if (stream.solid) {
    const manifest = await parseStreamingSolidManifest(bytes, stream.rawSize);
    if (!manifest) throw codedError('solid archive uses features outside the bounded browser streaming path', 'decode-failed');
    parts = await collectStreamingPayload(bytes, manifest.entries, manifest.dataSize);
    rawMeta = { solid: true, rawSize: manifest.dataSize, backend: 'fast', entries: manifest.entries };
  } else {
    parts = await collectSingleStreamPayload(bytes, stream.rawSize);
    rawMeta = { solid: false, filename: stream.inputName || 'output.bin', rawSize: stream.rawSize, backend: 'fast' };
  }
  await bytes.finish();
  const hashes = finishModuleStreamHashes(module);
  if ((hashes.crc32 >>> 0) !== (stream.rawCrc32 >>> 0)) throw codedError('CRC-32 mismatch: archive integrity check failed', 'decode-failed');
  if (!hashes.sha256.every((byte, index) => byte === stream.rawSha256[index])) {
    throw codedError('SHA-256 mismatch: archive integrity check failed', 'decode-failed');
  }
  if (typeof Blob !== 'function') throw codedError('this browser cannot assemble streamed output', 'unsupported-browser');
  const data = new Blob(parts, { type: 'application/octet-stream' });
  const meta = validateMetadata(rawMeta, data.size);
  return { data, meta, streamed: true };
}

export async function decodeArchiveInput(module, input, password, jobId) {
  const inputSize = archiveInputSize(input);
  if (inputSize < 4) throw codedError('invalid archive magic (not a PPR2 archive)', 'decode-failed');
  if (inputSize > BROWSER_DECODE_STREAM_ARCHIVE_CAP_BYTES) throw browserStreamCapError();
  const first = await readArchiveRange(input, 0, Math.min(inputSize, PPRX_HEADER_SIZE));
  let inputPtr = 0;
  let plainLength = inputSize;
  let encrypted = false;
  try {
    if (isEncryptedContainer(first)) {
      encrypted = true;
      progress(jobId, 'deriving-key');
      const container = parsePprxHeader(first, inputSize);
      plainLength = container.plainSize;
      if (plainLength > BROWSER_DECODE_STREAM_ARCHIVE_CAP_BYTES) throw browserStreamCapError();
      const key = await importPprxKey(module, password, container);
      progress(jobId, 'decrypting');
      if (container.version === PPRX_VERSION_2) {
        const reader = new PlaintextArchiveReader(input, plainLength, container, key);
        try {
          const stream = await probeFastStreamArchive(reader, plainLength);
          if (stream) return await decodeFastStreamArchive(module, reader, stream, jobId);
        } finally {
          reader.destroy();
        }
      }
      if (plainLength > BROWSER_DECODE_MEMORY_CAP_BYTES || inputSize > BROWSER_DECODE_STREAM_ARCHIVE_CAP_BYTES) throw browserMemoryCapError();
      inputPtr = module._malloc(Math.max(1, plainLength));
      if (!inputPtr) throw codedError('decoder memory allocation failed', 'decoder-error');
      if (container.version === PPRX_VERSION_1) {
        try {
          const legacyPlain = new Uint8Array(await globalThis.crypto.subtle.decrypt(
            {
              name: 'AES-GCM',
              iv: container.nonce,
              additionalData: container.header,
              tagLength: 128,
            },
            key,
            await readArchiveRange(input, PPRX_HEADER_SIZE, inputSize),
          ));
          writeModuleBytes(module, inputPtr, legacyPlain, 'plaintext archive');
          legacyPlain.fill(0);
        } catch (error) {
          if (error && error.code) throw error;
          throw codedError('wrong password or encrypted archive is corrupt', 'wrong-password');
        }
      } else if (container.version === PPRX_VERSION_2) {
        await decryptV2InputToModule(module, input, inputPtr, container, key);
      } else {
        throw codedError('unsupported encrypted pipr container parameters', 'unsupported-container');
      }
    } else {
      if (!isPpr2Archive(first)) throw codedError('invalid archive magic (not a PPR2 archive)', 'decode-failed');
      const reader = new PlaintextArchiveReader(input, inputSize);
      const stream = await probeFastStreamArchive(reader, inputSize);
      if (stream) return await decodeFastStreamArchive(module, reader, stream, jobId);
      if (inputSize > BROWSER_DECODE_MEMORY_CAP_BYTES) throw browserMemoryCapError();
      inputPtr = module._malloc(Math.max(1, inputSize));
      if (!inputPtr) throw codedError('decoder memory allocation failed', 'decoder-error');
      await copyInputToModule(module, input, inputPtr, inputSize);
    }
    const decoded = await decodeArchiveAtModulePtr(module, inputPtr, plainLength, jobId);
    if (encrypted) wipeModuleBytes(module, inputPtr, plainLength);
    return decoded;
  } finally {
    if (inputPtr) {
      if (encrypted) wipeModuleBytes(module, inputPtr, plainLength);
      module._free(inputPtr);
    }
  }
}

export async function compressFastBytes(module, bytes) {
  const input = asUint8Array(bytes, 'compression input');
  let inputPtr = 0;
  let freeResult = false;
  try {
    inputPtr = module._malloc(Math.max(1, input.length));
    if (!inputPtr) throw codedError('encoder memory allocation failed', 'encoder-error');
    writeModuleBytes(module, inputPtr, input, 'compression input');
    const ok = module._pipr_wasm_compress_fast(inputPtr, input.length);
    if (ok !== 1) {
      const detail = readCString(module, module._pipr_wasm_last_error_ptr());
      throw codedError(detail || 'fast compression failed', 'create-failed');
    }
    freeResult = true;
    const resultPtr = Number(module._pipr_wasm_result_ptr());
    const resultLength = Number(module._pipr_wasm_result_len());
    const result = copyModuleBytes(module, resultPtr, resultLength, 'compressed result');
    module._pipr_wasm_free_result();
    freeResult = false;
    return result;
  } finally {
    if (freeResult) {
      try {
        module._pipr_wasm_free_result();
      } catch {
      }
    }
    if (inputPtr) module._free(inputPtr);
  }
}

function withModuleInput(module, bytes, label, fn) {
  const input = asUint8Array(bytes, label);
  let inputPtr = 0;
  try {
    inputPtr = module._malloc(Math.max(1, input.length));
    if (!inputPtr) throw codedError('encoder memory allocation failed', 'encoder-error');
    writeModuleBytes(module, inputPtr, input, label);
    return fn(inputPtr, input.length);
  } finally {
    if (inputPtr) module._free(inputPtr);
  }
}

function updateCrc32Bytes(module, bytes) {
  withModuleInput(module, bytes, 'CRC-32 input', (ptr, length) => {
    if (module._pipr_wasm_crc32_update(ptr, length) !== 1) {
      throw codedError('CRC-32 input hashing failed', 'create-failed');
    }
  });
}

function copyFastBlockResult(module, inputLength) {
  const resultPtr = Number(module._pipr_wasm_result_ptr());
  const resultLength = Number(module._pipr_wasm_result_len());
  if (resultLength < 1) throw codedError('fast backend returned an empty block', 'create-failed');
  const memory = checkRange(module, resultPtr, resultLength, 'compressed block');
  const method = memory[resultPtr];
  const payloadLength = resultLength - 1;
  let payload = null;
  if (!(method === FAST_BLOCK_METHOD_STORE && payloadLength === inputLength)) {
    payload = copyModuleBytes(module, resultPtr + 1, payloadLength, 'compressed block payload');
  }
  return { method, payload, payloadLength };
}

function compressFastBlockPayload(module, input) {
  let inputPtr = 0;
  let freeResult = false;
  try {
    inputPtr = module._malloc(Math.max(1, input.length));
    if (!inputPtr) throw codedError('encoder memory allocation failed', 'encoder-error');
    writeModuleBytes(module, inputPtr, input, 'compression input');
    const ok = module._pipr_wasm_compress_fast_block(inputPtr, input.length);
    if (ok !== 1) {
      const detail = readCString(module, module._pipr_wasm_last_error_ptr());
      throw codedError(detail || 'fast block compression failed', 'create-failed');
    }
    freeResult = true;
    const result = copyFastBlockResult(module, input.length);
    module._pipr_wasm_free_result();
    freeResult = false;
    return result;
  } finally {
    if (freeResult) {
      try {
        module._pipr_wasm_free_result();
      } catch {
      }
    }
    if (inputPtr) module._free(inputPtr);
  }
}

class NestedBlockEncoder {
  constructor() {
    if (typeof Worker !== 'function') {
      throw codedError('nested compression workers are unavailable', 'encoder-unavailable');
    }
    try {
      this.worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
    } catch {
      throw codedError('nested compression workers are unavailable', 'encoder-unavailable');
    }
    this.nextJobId = 1;
    this.pending = new Map();
    this.worker.addEventListener('message', (event) => {
      const message = event.data;
      if (!message || typeof message !== 'object') return;
      if (message.type !== 'blockResult' && message.type !== 'blockError') return;
      const pending = this.pending.get(message.jobId);
      if (!pending) return;
      this.pending.delete(message.jobId);
      if (message.type === 'blockError') {
        pending.reject(codedError(message.message || 'fast block compression failed', message.code || 'create-failed'));
      } else {
        pending.resolve({
          method: message.method,
          payloadLength: message.payloadLength,
          payload: message.payload ? new Uint8Array(message.payload) : null,
        });
      }
    });
    this.worker.addEventListener('error', () => {
      const error = codedError('nested compression worker failed', 'encoder-unavailable');
      for (const pending of this.pending.values()) pending.reject(error);
      this.pending.clear();
    });
  }

  encode(bytes, blockIndex) {
    const input = asUint8Array(bytes, 'compression input');
    const copy = input.length ? new Uint8Array(input) : new Uint8Array(0);
    const jobId = this.nextJobId;
    this.nextJobId += 1;
    return new Promise((resolve, reject) => {
      this.pending.set(jobId, { resolve, reject });
      this.worker.postMessage({
        type: 'encodeBlock',
        jobId,
        blockIndex,
        buffer: copy.buffer,
      }, [copy.buffer]);
    });
  }

  terminate() {
    for (const pending of this.pending.values()) {
      pending.reject(codedError('nested compression worker was terminated', 'create-cancelled'));
    }
    this.pending.clear();
    this.worker.terminate();
  }
}

export function createStreamingCodec(module) {
  return {
    beginFileCrc() {
      module._pipr_wasm_crc32_begin();
    },
    updateFileCrc(bytes) {
      updateCrc32Bytes(module, bytes);
    },
    fileCrcValue() {
      return module._pipr_wasm_crc32_value() >>> 0;
    },
    beginStreamHashes() {
      module._pipr_wasm_crc32_begin();
      module._pipr_wasm_sha256_begin();
    },
    updateStreamHashes(bytes) {
      const input = asUint8Array(bytes, 'hash input');
      if (input.length === 0) return;
      withModuleInput(module, input, 'hash input', (ptr, length) => {
        if (module._pipr_wasm_crc32_update(ptr, length) !== 1 ||
            module._pipr_wasm_sha256_update(ptr, length) !== 1) {
          throw codedError('archive input hashing failed', 'create-failed');
        }
      });
    },
    updateStreamCrc32(bytes) {
      const input = asUint8Array(bytes, 'CRC-32 input');
      if (input.length === 0) return;
      withModuleInput(module, input, 'CRC-32 input', (ptr, length) => {
        if (module._pipr_wasm_crc32_update(ptr, length) !== 1) {
          throw codedError('archive CRC-32 hashing failed', 'create-failed');
        }
      });
    },
    compressFastBlock(bytes) {
      return compressFastBlockPayload(module, asUint8Array(bytes, 'compression input'));
    },
    finishStreamHashes() {
      let digestPtr = 0;
      try {
        digestPtr = module._malloc(32);
        if (!digestPtr) throw codedError('encoder memory allocation failed', 'encoder-error');
        if (module._pipr_wasm_sha256_final(digestPtr) !== 1) {
          throw codedError('archive SHA-256 finalization failed', 'create-failed');
        }
        return {
          crc32: module._pipr_wasm_crc32_value() >>> 0,
          sha256: copyModuleBytes(module, digestPtr, 32, 'SHA-256 digest'),
        };
      } finally {
        if (digestPtr) module._free(digestPtr);
      }
    },
  };
}

async function processEncodeBlock(message) {
  const jobId = message.jobId;
  try {
    if (!(message.buffer instanceof ArrayBuffer)) {
      throw codedError('worker received no block input', 'create-input');
    }
    const module = await getDecoder();
    const compressed = compressFastBlockPayload(module, new Uint8Array(message.buffer));
    let payloadBuffer = null;
    const transfer = [];
    if (compressed.payload) {
      payloadBuffer = compressed.payload.byteOffset === 0 && compressed.payload.byteLength === compressed.payload.buffer.byteLength
        ? compressed.payload.buffer
        : compressed.payload.slice().buffer;
      transfer.push(payloadBuffer);
    }
    post({
      type: 'blockResult',
      jobId,
      blockIndex: message.blockIndex,
      method: compressed.method,
      payloadLength: compressed.payloadLength,
      payload: payloadBuffer,
    }, transfer);
  } catch (error) {
    post({ type: 'blockError', jobId, blockIndex: message.blockIndex, ...errorInfo(error) });
  }
}

async function processDecode(message) {
  const jobId = message.jobId;
  try {
    const input = message.input || (message.buffer instanceof ArrayBuffer ? message.buffer : null);
    if (!input) throw codedError('worker received no archive data', 'decode-failed');
    progress(jobId, 'loading-decoder');
    const module = await getDecoder();
    const decoded = await decodeArchiveInput(module, input, message.password, jobId);
    progress(jobId, 'finishing');
    if (blobLike(decoded.data)) {
      post({ type: 'result', jobId, meta: decoded.meta, data: decoded.data, streamed: true });
    } else {
      post(
        { type: 'result', jobId, meta: decoded.meta, data: decoded.data.buffer },
        [decoded.data.buffer],
      );
    }
  } catch (error) {
    post({ type: 'error', jobId, ...errorInfo(error) });
  }
}

export function createResultMeta(created, archiveSize) {
  return {
    solid: created.solid,
    encrypted: created.encrypted,
    rawSize: created.rawSize,
    inputSize: created.inputSize,
    plainSize: created.plainSize,
    archiveSize,
    fileCount: created.fileCount,
    directoryCount: created.directoryCount,
    inputName: created.inputName,
    suggestedName: created.suggestedName,
  };
}

async function processCreate(message) {
  const jobId = message.jobId;
  const report = (update) => post({
    type: 'createProgress',
    jobId,
    stage: update.stage,
    done: update.done,
    total: update.total,
  });
  try {
    if (!Array.isArray(message.files)) throw codedError('worker received no files to archive', 'create-input');
    report({ stage: 'loading-encoder', done: 0, total: 0 });
    const module = await getDecoder();
    const created = await createPiprArchive(message.files, {
      password: message.password || '',
      compressFast: (bytes) => compressFastBytes(module, bytes),
      streamCodec: createStreamingCodec(module),
      blockEncoderFactory: typeof Worker === 'function' ? () => new NestedBlockEncoder() : undefined,
      deriveKey: (password, salt) => deriveKeyBytes(module, password, {
        salt,
        logN: 17,
        r: 8,
        p: 1,
      }),
      onProgress: report,
    });
    if (Array.isArray(created.archiveParts)) {
      const archiveSize = Number.isSafeInteger(created.archiveSize)
        ? created.archiveSize
        : created.archiveParts.reduce((sum, part) => sum + (part?.size ?? part?.byteLength ?? part?.length ?? 0), 0);
      post({
        type: 'createResult',
        jobId,
        archiveParts: created.archiveParts,
        meta: createResultMeta(created, archiveSize),
      });
    } else {
      const archiveBytes = asUint8Array(created.archive, 'created archive');
      const archiveBuffer = archiveBytes.byteOffset === 0 && archiveBytes.byteLength === archiveBytes.buffer.byteLength
        ? archiveBytes.buffer
        : archiveBytes.slice().buffer;
      post(
        {
          type: 'createResult',
          jobId,
          archive: archiveBuffer,
          meta: createResultMeta(created, archiveBytes.byteLength),
        },
        [archiveBuffer],
      );
    }
  } catch (error) {
    const info = errorInfo(error);
    if (info.code === 'decode-failed') info.code = 'create-failed';
    post({ type: 'createError', jobId, ...info });
  }
}

async function processBuildZip(message) {
  const jobId = message.jobId;
  const resultBuffer = message.resultBuffer;
  try {
    const isBuffer = resultBuffer instanceof ArrayBuffer;
    if (!isBuffer && !blobLike(resultBuffer)) throw codedError('worker received no decoded payload', 'zip-failed');
    progress(jobId, 'building-zip');
    const payload = isBuffer ? new Uint8Array(resultBuffer) : resultBuffer;
    const meta = validateMetadata(message.meta, isBuffer ? payload.length : payload.size);
    if (!meta.solid) throw codedError('only solid archives can be packaged as ZIP', 'zip-failed');
    const entries = solidZipEntries(meta, payload);
    let zip;
    if (typeof Blob === 'function') {
      const streamed = createZipParts(entries);
      zip = new Blob(streamed.parts, { type: 'application/zip' });
      if (zip.size !== streamed.size) throw codedError('ZIP streaming size mismatch', 'zip-failed');
    } else {
      if (!isBuffer) throw codedError('this browser cannot package streamed ZIP output', 'unsupported-browser');
      zip = createZip(entries);
    }
    const transfer = isBuffer ? [resultBuffer] : undefined;
    post({ type: 'zipResult', jobId, zip, result: resultBuffer }, transfer);
  } catch (error) {
    const info = errorInfo(error);
    if (info.code === 'decode-failed') info.code = 'zip-failed';
    const transfer = resultBuffer instanceof ArrayBuffer ? [resultBuffer] : undefined;
    post({ type: 'zipError', jobId, result: resultBuffer, ...info }, transfer);
  }
}

async function processMessage(message) {
  if (!message || typeof message !== 'object') return;
  if (message.type === 'decode') await processDecode(message);
  else if (message.type === 'encodeBlock') await processEncodeBlock(message);
  else if (message.type === 'createArchive') await processCreate(message);
  else if (message.type === 'buildZip') await processBuildZip(message);
  else if (message.type === 'warmup') await getDecoder().catch(() => {});
}

const workerScope = globalThis.self;
if (workerScope && typeof workerScope.addEventListener === 'function' && typeof workerScope.postMessage === 'function') {
  let queue = Promise.resolve();
  workerScope.addEventListener('message', (event) => {
    const run = queue.then(() => processMessage(event.data));
    queue = run.catch(() => {});
  });
  post({ type: 'ready' });
}
