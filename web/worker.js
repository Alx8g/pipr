import { createZip } from './zip_writer.js';
import { FAST_BLOCK_METHOD_STORE, createPiprArchive } from './pipr_creator.js';

export const PPRX_HEADER_SIZE = 48;
export const PPRX_TAG_SIZE = 16;

const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder();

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

export function isEncryptedContainer(data) {
  const bytes = asUint8Array(data, 'archive');
  return bytes.length >= 4 && bytes[0] === 0x50 && bytes[1] === 0x50 && bytes[2] === 0x52 && bytes[3] === 0x58;
}

export function isPpr2Archive(data) {
  const bytes = asUint8Array(data, 'archive');
  return bytes.length >= 4 && bytes[0] === 0x50 && bytes[1] === 0x50 && bytes[2] === 0x52 && bytes[3] === 0x32;
}

function readBe64(bytes, offset) {
  let value = 0n;
  for (let i = 0; i < 8; i += 1) value = (value << 8n) | BigInt(bytes[offset + i]);
  return value;
}

export function parsePprxHeader(data) {
  const bytes = asUint8Array(data, 'encrypted archive');
  if (!isEncryptedContainer(bytes)) {
    throw codedError('not an encrypted pipr container', 'invalid-container');
  }
  if (bytes.length < PPRX_HEADER_SIZE + PPRX_TAG_SIZE) {
    throw codedError('truncated encrypted pipr container', 'invalid-container');
  }
  if (bytes[4] !== 1 || bytes[5] !== 1 || bytes[6] !== 1 || bytes[7] !== 0 ||
      bytes[8] !== 17 || bytes[9] !== 8 || bytes[10] !== 1 || bytes[11] !== 0) {
    throw codedError('unsupported encrypted pipr container parameters', 'unsupported-container');
  }
  const plainSizeBig = readBe64(bytes, 40);
  const ciphertextSize = BigInt(bytes.length - PPRX_HEADER_SIZE - PPRX_TAG_SIZE);
  if (plainSizeBig !== ciphertextSize) {
    throw codedError('encrypted pipr container size is inconsistent', 'invalid-container');
  }
  return {
    header: bytes.slice(0, PPRX_HEADER_SIZE),
    salt: bytes.slice(12, 28),
    nonce: bytes.slice(28, 40),
    logN: bytes[8],
    r: bytes[9],
    p: bytes[10],
    plainSize: Number(plainSizeBig),
  };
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

async function deriveKeyBytes(module, password, container) {
  const passwordBytes = textEncoder.encode(password);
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

export async function decryptPprx(module, bytes, password, jobId) {
  const container = parsePprxHeader(bytes);
  if (typeof password !== 'string' || password.length === 0) {
    throw codedError('encrypted archive requires a password', 'password-required');
  }
  if (!globalThis.crypto || !globalThis.crypto.subtle) {
    throw codedError('encrypted archives need WebCrypto support in a secure browser context', 'unsupported-browser');
  }
  const keyBytes = await deriveKeyBytes(module, password, container);
  let key;
  try {
    key = await globalThis.crypto.subtle.importKey('raw', keyBytes, { name: 'AES-GCM' }, false, ['decrypt']);
  } finally {
    keyBytes.fill(0);
  }
  progress(jobId, 'decrypting');
  try {
    const plain = await globalThis.crypto.subtle.decrypt(
      {
        name: 'AES-GCM',
        iv: container.nonce,
        additionalData: container.header,
        tagLength: 128,
      },
      key,
      bytes.subarray(PPRX_HEADER_SIZE),
    );
    return new Uint8Array(plain);
  } catch {
    throw codedError('wrong password or encrypted archive is corrupt', 'wrong-password');
  }
}

function requireInteger(value, label) {
  if (!Number.isSafeInteger(value) || value < 0) throw codedError(`invalid ${label} in decoder metadata`, 'decoder-error');
  return value;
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
    return { solid: false, filename: value.filename, rawSize, backend };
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
    return { path: entry.path, offset, size, isDir, mode };
  });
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
  const bytes = asUint8Array(data, 'decoded payload');
  return meta.entries.map((entry) => ({
    name: entry.path,
    isDir: entry.isDir,
    mode: entry.mode,
    data: entry.isDir ? new Uint8Array(0) : bytes.subarray(entry.offset, entry.offset + entry.size),
  }));
}

export async function decodePlainArchive(module, bytes, jobId, wipeAfterCopy) {
  progress(jobId, 'decoding');
  let inputPtr = 0;
  let freeResult = false;
  try {
    inputPtr = module._malloc(Math.max(1, bytes.length));
    if (!inputPtr) throw codedError('decoder memory allocation failed', 'decoder-error');
    writeModuleBytes(module, inputPtr, bytes, 'archive');
    if (wipeAfterCopy) bytes.fill(0);
    const ok = module._pipr_wasm_decode(inputPtr, bytes.length);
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
    if (inputPtr) module._free(inputPtr);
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
    compressFastBlock(bytes) {
      const input = asUint8Array(bytes, 'compression input');
      let inputPtr = 0;
      let freeResult = false;
      try {
        inputPtr = module._malloc(Math.max(1, input.length));
        if (!inputPtr) throw codedError('encoder memory allocation failed', 'encoder-error');
        writeModuleBytes(module, inputPtr, input, 'compression input');
        if (module._pipr_wasm_crc32_update(inputPtr, input.length) !== 1 ||
            module._pipr_wasm_sha256_update(inputPtr, input.length) !== 1) {
          throw codedError('archive input hashing failed', 'create-failed');
        }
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

async function processDecode(message) {
  const jobId = message.jobId;
  try {
    if (!(message.buffer instanceof ArrayBuffer)) throw codedError('worker received no archive data', 'decode-failed');
    progress(jobId, 'loading-decoder');
    const module = await getDecoder();
    const input = new Uint8Array(message.buffer);
    let plain = input;
    let encrypted = false;
    if (isEncryptedContainer(input)) {
      encrypted = true;
      progress(jobId, 'deriving-key');
      plain = await decryptPprx(module, input, message.password, jobId);
    } else if (!isPpr2Archive(input)) {
      throw codedError('invalid archive magic (not a PPR2 archive)', 'decode-failed');
    }
    let decoded;
    try {
      decoded = await decodePlainArchive(module, plain, jobId, encrypted);
    } finally {
      if (encrypted) plain.fill(0);
    }
    progress(jobId, 'finishing');
    post(
      { type: 'result', jobId, meta: decoded.meta, data: decoded.data.buffer },
      [decoded.data.buffer],
    );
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
      password: typeof message.password === 'string' ? message.password : '',
      compressFast: (bytes) => compressFastBytes(module, bytes),
      streamCodec: createStreamingCodec(module),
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
    if (!(resultBuffer instanceof ArrayBuffer)) throw codedError('worker received no decoded payload', 'zip-failed');
    progress(jobId, 'building-zip');
    const bytes = new Uint8Array(resultBuffer);
    const meta = validateMetadata(message.meta, bytes.length);
    if (!meta.solid) throw codedError('only solid archives can be packaged as ZIP', 'zip-failed');
    const zip = createZip(solidZipEntries(meta, bytes));
    post(
      { type: 'zipResult', jobId, zip: zip.buffer, result: resultBuffer },
      [zip.buffer, resultBuffer],
    );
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
