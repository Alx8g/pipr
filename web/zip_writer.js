const encoder = new TextEncoder();

const crcTable = new Uint32Array(256);
for (let i = 0; i < 256; i += 1) {
  let value = i;
  for (let bit = 0; bit < 8; bit += 1) {
    value = (value & 1) ? (0xedb88320 ^ (value >>> 1)) : (value >>> 1);
  }
  crcTable[i] = value >>> 0;
}

export class Crc32 {
  constructor() {
    this.crc = 0xffffffff;
  }

  update(data) {
    let crc = this.crc;
    for (let i = 0; i < data.length; i += 1) {
      crc = crcTable[(crc ^ data[i]) & 0xff] ^ (crc >>> 8);
    }
    this.crc = crc;
  }

  value() {
    return (this.crc ^ 0xffffffff) >>> 0;
  }
}

export function crc32(data) {
  const crc = new Crc32();
  crc.update(data);
  return crc.value();
}

function asBytes(data, label) {
  if (data instanceof Uint8Array) return data;
  if (data instanceof ArrayBuffer) return new Uint8Array(data);
  if (ArrayBuffer.isView(data)) return new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  throw new TypeError(`${label} must be binary data`);
}

function normalizeName(input, isDir) {
  if (typeof input !== 'string') throw new TypeError('ZIP entry name must be a string');
  let name = input;
  if (isDir) name = name.replace(/\/+$/, '');
  if (name.length === 0) throw new Error('ZIP entry name is empty');
  if (name.includes('\\')) throw new Error(`ZIP entry name contains a backslash: ${input}`);
  if (/[\x00-\x1f\x7f]/.test(name)) throw new Error(`ZIP entry name contains a control character: ${input}`);
  if (name.startsWith('/')) throw new Error(`ZIP entry name is absolute: ${input}`);
  if (!isDir && name.endsWith('/')) throw new Error(`ZIP file entry ends with a slash: ${input}`);
  const parts = name.split('/');
  for (const part of parts) {
    if (part.length === 0 || part === '.' || part === '..') {
      throw new Error(`ZIP entry name has an unsafe path component: ${input}`);
    }
    if (/^[A-Za-z]:/.test(part)) {
      throw new Error(`ZIP entry name has a drive path component: ${input}`);
    }
  }
  return name;
}

function dosDateTime(value) {
  let date;
  if (value instanceof Date) {
    date = value;
  } else if (Number.isFinite(value)) {
    date = new Date(value);
  } else {
    date = new Date();
  }
  if (Number.isNaN(date.getTime())) date = new Date();
  const year = Math.min(2107, Math.max(1980, date.getFullYear()));
  const month = date.getMonth() + 1;
  const day = date.getDate();
  const time = ((date.getHours() & 31) << 11) | ((date.getMinutes() & 63) << 5) | ((date.getSeconds() >> 1) & 31);
  const dosDate = (((year - 1980) & 127) << 9) | ((month & 15) << 5) | (day & 31);
  return { time, date: dosDate };
}

function unixMode(mode, isDir) {
  const fallback = isDir ? 0o40755 : 0o100644;
  let value = Number.isInteger(mode) ? (mode >>> 0) : fallback;
  if ((value & 0o170000) === 0) {
    value = (isDir ? 0o40000 : 0o100000) | (value & 0o7777);
  }
  return value & 0xffff;
}

function prepareEntry(entry, index) {
  if (!entry || typeof entry !== 'object') throw new TypeError(`ZIP entry ${index + 1} is not an object`);
  const isDir = Boolean(entry.isDir);
  const cleanName = normalizeName(entry.name ?? entry.path, isDir);
  const zipName = isDir ? `${cleanName}/` : cleanName;
  const nameBytes = encoder.encode(zipName);
  if (nameBytes.length > 65535) throw new Error(`ZIP entry name is too long: ${cleanName}`);
  const data = isDir ? new Uint8Array(0) : asBytes(entry.data, `ZIP entry ${cleanName}`);
  if (data.length >= 0xffffffff) throw new Error(`ZIP entry is too large for ZIP32: ${cleanName}`);
  const stamp = dosDateTime(entry.mtime);
  const mode = unixMode(entry.mode, isDir);
  return {
    cleanName,
    zipName,
    nameBytes,
    data,
    isDir,
    mode,
    time: stamp.time,
    date: stamp.date,
    crc: crc32(data),
    offset: 0,
  };
}

export function createZip(entries) {
  if (!Array.isArray(entries) && !(entries && typeof entries[Symbol.iterator] === 'function')) {
    throw new TypeError('createZip expects an array of entries');
  }
  const prepared = Array.from(entries, prepareEntry);
  if (prepared.length > 65534) throw new Error('ZIP32 supports at most 65534 entries');
  const seen = new Set();
  for (const entry of prepared) {
    if (seen.has(entry.cleanName)) throw new Error(`duplicate ZIP entry path: ${entry.cleanName}`);
    seen.add(entry.cleanName);
  }

  let totalBytes = 22;
  for (const entry of prepared) {
    totalBytes += 30 + entry.nameBytes.length + entry.data.length + 46 + entry.nameBytes.length;
    if (totalBytes >= 0xffffffff) throw new Error('ZIP output is too large for ZIP32');
  }

  const output = new Uint8Array(totalBytes);
  const view = new DataView(output.buffer);
  let offset = 0;

  for (const entry of prepared) {
    entry.offset = offset;
    if (entry.offset >= 0xffffffff) throw new Error('ZIP output offset is too large for ZIP32');
    view.setUint32(offset, 0x04034b50, true);
    view.setUint16(offset + 4, 10, true);
    view.setUint16(offset + 6, 0x0800, true);
    view.setUint16(offset + 8, 0, true);
    view.setUint16(offset + 10, entry.time, true);
    view.setUint16(offset + 12, entry.date, true);
    view.setUint32(offset + 14, entry.crc, true);
    view.setUint32(offset + 18, entry.data.length, true);
    view.setUint32(offset + 22, entry.data.length, true);
    view.setUint16(offset + 26, entry.nameBytes.length, true);
    view.setUint16(offset + 28, 0, true);
    offset += 30;
    output.set(entry.nameBytes, offset);
    offset += entry.nameBytes.length;
    output.set(entry.data, offset);
    offset += entry.data.length;
  }

  const centralOffset = offset;
  for (const entry of prepared) {
    view.setUint32(offset, 0x02014b50, true);
    view.setUint16(offset + 4, (3 << 8) | 10, true);
    view.setUint16(offset + 6, 10, true);
    view.setUint16(offset + 8, 0x0800, true);
    view.setUint16(offset + 10, 0, true);
    view.setUint16(offset + 12, entry.time, true);
    view.setUint16(offset + 14, entry.date, true);
    view.setUint32(offset + 16, entry.crc, true);
    view.setUint32(offset + 20, entry.data.length, true);
    view.setUint32(offset + 24, entry.data.length, true);
    view.setUint16(offset + 28, entry.nameBytes.length, true);
    view.setUint16(offset + 30, 0, true);
    view.setUint16(offset + 32, 0, true);
    view.setUint16(offset + 34, 0, true);
    view.setUint16(offset + 36, 0, true);
    const dosDirectoryBit = entry.isDir ? 0x10 : 0;
    view.setUint32(offset + 38, (entry.mode * 65536 + dosDirectoryBit) >>> 0, true);
    view.setUint32(offset + 42, entry.offset, true);
    offset += 46;
    output.set(entry.nameBytes, offset);
    offset += entry.nameBytes.length;
  }
  const centralSize = offset - centralOffset;

  view.setUint32(offset, 0x06054b50, true);
  view.setUint16(offset + 4, 0, true);
  view.setUint16(offset + 6, 0, true);
  view.setUint16(offset + 8, prepared.length, true);
  view.setUint16(offset + 10, prepared.length, true);
  view.setUint32(offset + 12, centralSize, true);
  view.setUint32(offset + 16, centralOffset, true);
  view.setUint16(offset + 20, 0, true);
  offset += 22;

  if (offset !== output.length) throw new Error('internal ZIP size calculation mismatch');
  return output;
}
