export const PPRX_HEADER_SIZE = 48;
export const PPRX_TAG_SIZE = 16;
export const PPRX_VERSION_1 = 1;
export const PPRX_VERSION_2 = 2;
export const PPRX_CHUNK_SIZE_LOG2 = 21;
export const PPRX_CHUNK_SIZE = 1 << PPRX_CHUNK_SIZE_LOG2;
export const PPRX_CHUNK_AAD_SIZE = 80;

export function pprxError(message, code) {
  const error = new Error(message);
  error.code = code;
  return error;
}

export function asBinary(data, label) {
  if (data instanceof Uint8Array) return data;
  if (data instanceof ArrayBuffer) return new Uint8Array(data);
  if (ArrayBuffer.isView(data)) return new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  throw pprxError(`${label} must be binary data`, 'invalid-container');
}

export function readBe64(bytes, offset) {
  let value = 0n;
  for (let i = 0; i < 8; i += 1) value = (value << 8n) | BigInt(bytes[offset + i]);
  return value;
}

export function writeBe64(bytes, offset, value) {
  let remaining = BigInt(value);
  for (let i = 7; i >= 0; i -= 1) {
    bytes[offset + i] = Number(remaining & 0xffn);
    remaining >>= 8n;
  }
}

export function writeBe32(bytes, offset, value) {
  bytes[offset] = (value >>> 24) & 0xff;
  bytes[offset + 1] = (value >>> 16) & 0xff;
  bytes[offset + 2] = (value >>> 8) & 0xff;
  bytes[offset + 3] = value & 0xff;
}

export function isEncryptedContainer(data) {
  const bytes = asBinary(data, 'archive');
  return bytes.length >= 4 && bytes[0] === 0x50 && bytes[1] === 0x50 && bytes[2] === 0x52 && bytes[3] === 0x58;
}

export function pprxChunkCount(plainSize) {
  if (!Number.isSafeInteger(plainSize) || plainSize < 0) throw pprxError('invalid PPRX plaintext size', 'invalid-container');
  return plainSize === 0 ? 1 : Math.floor((plainSize - 1) / PPRX_CHUNK_SIZE) + 1;
}

export function pprxChunkPlainSize(plainSize, chunkIndex) {
  if (plainSize === 0) return 0;
  const remaining = plainSize - chunkIndex * PPRX_CHUNK_SIZE;
  return Math.min(PPRX_CHUNK_SIZE, remaining);
}

export function pprxChunkCipherOffset(chunkIndex) {
  return PPRX_HEADER_SIZE + chunkIndex * (PPRX_CHUNK_SIZE + PPRX_TAG_SIZE);
}

export function pprxContainerSizeV2(plainSize) {
  const chunks = pprxChunkCount(plainSize);
  const size = PPRX_HEADER_SIZE + plainSize + chunks * PPRX_TAG_SIZE;
  if (!Number.isSafeInteger(size)) throw pprxError('encrypted pipr container is too large', 'invalid-container');
  return size;
}

export function derivePprxChunkNonce(baseNonce, chunkIndex) {
  const nonce = asBinary(baseNonce, 'base nonce').slice();
  if (nonce.length !== 12) throw pprxError('invalid PPRX base nonce', 'invalid-container');
  const mixed = readBe64(nonce, 4) ^ BigInt(chunkIndex);
  writeBe64(nonce, 4, mixed);
  return nonce;
}

export function makePprxChunkAad(header, chunkIndex, chunkPlainLength, finalChunk) {
  const headerBytes = asBinary(header, 'PPRX header');
  if (headerBytes.length !== PPRX_HEADER_SIZE) throw pprxError('invalid PPRX header', 'invalid-container');
  const aad = new Uint8Array(PPRX_CHUNK_AAD_SIZE);
  aad.set(headerBytes, 0);
  aad.set([0x50, 0x50, 0x52, 0x58, 0x32, 0x43, 0x48, 0x4b], PPRX_HEADER_SIZE); // PPRX2CHK
  writeBe64(aad, 56, chunkIndex);
  writeBe64(aad, 64, chunkPlainLength);
  writeBe32(aad, 72, finalChunk ? 1 : 0);
  return aad;
}

export function parsePprxHeader(data, outerSize) {
  const bytes = asBinary(data, 'encrypted archive');
  const totalSize = outerSize === undefined ? bytes.length : outerSize;
  if (!isEncryptedContainer(bytes)) throw pprxError('not an encrypted pipr container', 'invalid-container');
  if (bytes.length < PPRX_HEADER_SIZE || !Number.isSafeInteger(totalSize) || totalSize < PPRX_HEADER_SIZE + PPRX_TAG_SIZE) {
    throw pprxError('truncated encrypted pipr container', 'invalid-container');
  }
  const version = bytes[4];
  if ((version !== PPRX_VERSION_1 && version !== PPRX_VERSION_2) ||
      bytes[5] !== 1 || bytes[6] !== 1 || bytes[8] !== 17 || bytes[9] !== 8 || bytes[10] !== 1 || bytes[11] !== 0 ||
      (version === PPRX_VERSION_1 && bytes[7] !== 0) ||
      (version === PPRX_VERSION_2 && bytes[7] !== PPRX_CHUNK_SIZE_LOG2)) {
    throw pprxError('unsupported encrypted pipr container parameters', 'unsupported-container');
  }
  const plainSizeBig = readBe64(bytes, 40);
  let expectedBig;
  let chunkCount = 1;
  if (version === PPRX_VERSION_1) {
    expectedBig = BigInt(PPRX_HEADER_SIZE + PPRX_TAG_SIZE) + plainSizeBig;
  } else {
    if (plainSizeBig > BigInt(Number.MAX_SAFE_INTEGER)) {
      throw pprxError('encrypted pipr container does not fit in memory', 'invalid-container');
    }
    const plainSize = Number(plainSizeBig);
    chunkCount = pprxChunkCount(plainSize);
    expectedBig = BigInt(PPRX_HEADER_SIZE) + plainSizeBig + BigInt(chunkCount * PPRX_TAG_SIZE);
  }
  if (expectedBig !== BigInt(totalSize)) {
    throw pprxError('encrypted pipr container size is inconsistent', 'invalid-container');
  }
  if (plainSizeBig > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw pprxError('encrypted pipr container does not fit in memory', 'invalid-container');
  }
  const plainSize = Number(plainSizeBig);
  return {
    version,
    header: bytes.slice(0, PPRX_HEADER_SIZE),
    salt: bytes.slice(12, 28),
    nonce: bytes.slice(28, 40),
    logN: bytes[8],
    r: bytes[9],
    p: bytes[10],
    plainSize,
    chunkCount,
    chunkSize: version === PPRX_VERSION_2 ? PPRX_CHUNK_SIZE : plainSize,
    containerSize: totalSize,
  };
}

export function makePprxV2Header(plainSize, cryptoObject) {
  if (!Number.isSafeInteger(plainSize) || plainSize < 0) throw pprxError('invalid plaintext archive size', 'create-failed');
  const header = new Uint8Array(PPRX_HEADER_SIZE);
  header.set([0x50, 0x50, 0x52, 0x58, PPRX_VERSION_2, 1, 1, PPRX_CHUNK_SIZE_LOG2, 17, 8, 1, 0], 0);
  cryptoObject.getRandomValues(header.subarray(12, 28));
  cryptoObject.getRandomValues(header.subarray(28, 40));
  writeBe64(header, 40, plainSize);
  return header;
}
