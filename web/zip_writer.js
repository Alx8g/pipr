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

function asciiUppercase(value) {
  return value.replace(/[a-z]/g, (letter) => letter.toUpperCase());
}

function validUnicodeText(value) {
  for (let index = 0; index < value.length; index += 1) {
    const code = value.charCodeAt(index);
    if (code >= 0xd800 && code <= 0xdbff) {
      const next = index + 1 < value.length ? value.charCodeAt(index + 1) : 0;
      if (next >= 0xdc00 && next <= 0xdfff) {
        index += 1;
        continue;
      }
      return false;
    }
    if (code >= 0xdc00 && code <= 0xdfff) return false;
  }
  return true;
}

function normalizeName(input, isDir) {
  if (typeof input !== 'string') throw new TypeError('ZIP entry name must be a string');
  let name = input;
  if (isDir) name = name.replace(/\/+$/, '');
  if (name.length === 0) throw new Error('ZIP entry name is empty');
  if (!validUnicodeText(name)) throw new Error(`ZIP entry name is not valid Unicode: ${input}`);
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
    if (/[<>:"|?*]/.test(part)) {
      throw new Error(`ZIP entry name contains Windows punctuation: ${input}`);
    }
    const deviceBase = asciiUppercase(part.split('.')[0]);
    if (/^(CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])$/.test(deviceBase)) {
      throw new Error(`ZIP entry name uses a Windows device name: ${input}`);
    }
    if (part.endsWith('.') || part.endsWith(' ')) {
      throw new Error(`ZIP entry name has a trailing dot or space: ${input}`);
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
    const foldedName = asciiUppercase(entry.cleanName);
    if (seen.has(foldedName)) throw new Error(`ZIP entry paths cannot be duplicates or differ only by letter case: ${entry.cleanName}`);
    seen.add(foldedName);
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

function zipDataLength(data) {
  if (data instanceof Uint8Array || data instanceof ArrayBuffer || ArrayBuffer.isView(data)) return asBytes(data, 'ZIP entry data').length;
  if (typeof Blob === 'function' && data instanceof Blob) return data.size;
  throw new TypeError('ZIP streaming entry data must be binary data or a Blob');
}

function prepareStreamingEntry(entry, index) {
  if (!entry || typeof entry !== 'object') throw new TypeError(`ZIP entry ${index + 1} is not an object`);
  const isDir = Boolean(entry.isDir);
  const cleanName = normalizeName(entry.name ?? entry.path, isDir);
  const zipName = isDir ? `${cleanName}/` : cleanName;
  const nameBytes = encoder.encode(zipName);
  if (nameBytes.length > 65535) throw new Error(`ZIP entry name is too long: ${cleanName}`);
  const data = isDir ? new Uint8Array(0) : entry.data;
  const length = isDir ? 0 : zipDataLength(data);
  if (length >= 0xffffffff) throw new Error(`ZIP entry is too large for ZIP32: ${cleanName}`);
  if (!isDir && (!Number.isSafeInteger(entry.crc32) || entry.crc32 < 0 || entry.crc32 > 0xffffffff)) {
    throw new Error(`ZIP streaming entry lacks a verified CRC-32: ${cleanName}`);
  }
  const stamp = dosDateTime(entry.mtime);
  return {
    cleanName,
    nameBytes,
    data,
    length,
    isDir,
    mode: unixMode(entry.mode, isDir),
    time: stamp.time,
    date: stamp.date,
    crc: isDir ? 0 : entry.crc32 >>> 0,
    offset: 0,
  };
}

function writeLocalZipHeader(output, entry) {
  const view = new DataView(output.buffer);
  view.setUint32(0, 0x04034b50, true);
  view.setUint16(4, 10, true);
  view.setUint16(6, 0x0800, true);
  view.setUint16(8, 0, true);
  view.setUint16(10, entry.time, true);
  view.setUint16(12, entry.date, true);
  view.setUint32(14, entry.crc, true);
  view.setUint32(18, entry.length, true);
  view.setUint32(22, entry.length, true);
  view.setUint16(26, entry.nameBytes.length, true);
  view.setUint16(28, 0, true);
}

function writeCentralZipHeader(output, entry) {
  const view = new DataView(output.buffer);
  view.setUint32(0, 0x02014b50, true);
  view.setUint16(4, (3 << 8) | 10, true);
  view.setUint16(6, 10, true);
  view.setUint16(8, 0x0800, true);
  view.setUint16(10, 0, true);
  view.setUint16(12, entry.time, true);
  view.setUint16(14, entry.date, true);
  view.setUint32(16, entry.crc, true);
  view.setUint32(20, entry.length, true);
  view.setUint32(24, entry.length, true);
  view.setUint16(28, entry.nameBytes.length, true);
  view.setUint16(30, 0, true);
  view.setUint16(32, 0, true);
  view.setUint16(34, 0, true);
  view.setUint16(36, 0, true);
  const dosDirectoryBit = entry.isDir ? 0x10 : 0;
  view.setUint32(38, (entry.mode * 65536 + dosDirectoryBit) >>> 0, true);
  view.setUint32(42, entry.offset, true);
}

export function createZipParts(entries) {
  if (!Array.isArray(entries) && !(entries && typeof entries[Symbol.iterator] === 'function')) {
    throw new TypeError('createZipParts expects an array of entries');
  }
  const prepared = Array.from(entries, prepareStreamingEntry);
  if (prepared.length > 65534) throw new Error('ZIP32 supports at most 65534 entries');
  const seen = new Set();
  for (const entry of prepared) {
    const foldedName = asciiUppercase(entry.cleanName);
    if (seen.has(foldedName)) throw new Error(`ZIP entry paths cannot be duplicates or differ only by letter case: ${entry.cleanName}`);
    seen.add(foldedName);
  }

  const parts = [];
  let offset = 0;
  for (const entry of prepared) {
    if (offset >= 0xffffffff) throw new Error('ZIP output offset is too large for ZIP32');
    entry.offset = offset;
    const local = new Uint8Array(30);
    writeLocalZipHeader(local, entry);
    parts.push(local, entry.nameBytes);
    offset += 30 + entry.nameBytes.length;
    if (entry.length !== 0) {
      parts.push(entry.data);
      offset += entry.length;
    }
  }

  const centralOffset = offset;
  let centralSize = 0;
  for (const entry of prepared) {
    const central = new Uint8Array(46);
    writeCentralZipHeader(central, entry);
    parts.push(central, entry.nameBytes);
    centralSize += 46 + entry.nameBytes.length;
  }
  offset += centralSize;
  if (offset >= 0xffffffff) throw new Error('ZIP output is too large for ZIP32');

  const end = new Uint8Array(22);
  const endView = new DataView(end.buffer);
  endView.setUint32(0, 0x06054b50, true);
  endView.setUint16(8, prepared.length, true);
  endView.setUint16(10, prepared.length, true);
  endView.setUint32(12, centralSize, true);
  endView.setUint32(16, centralOffset, true);
  parts.push(end);
  return { parts, size: offset + 22 };
}
