import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

import { createZip, crc32 } from './zip_writer.js';
import { BROWSER_DECODE_STREAM_ARCHIVE_CAP_BYTES, createResultMeta, decodeArchiveInput, decryptPprx, parsePprxHeader, validateMetadata } from './worker.js';
import { CREATE_ENCRYPTED_MEMORY_CAP_BYTES, CREATE_MEMORY_CAP_BYTES, concatenateArchiveParts, createFileArchivePath, createPiprArchive, mergeCreateFiles, planCreateFiles, recipientNote, suggestedArchiveName, validateArchivePath, validateStoredName } from './pipr_creator.js';
import { compressionLine, formatBytes } from './format.js';

const encoder = new TextEncoder();

function writeBe64(bytes, offset, value) {
  let remaining = BigInt(value);
  for (let i = 7; i >= 0; i -= 1) {
    bytes[offset + i] = Number(remaining & 0xffn);
    remaining >>= 8n;
  }
}

function makePprx({ declaredPlainSize = 5, actualPlainSize = 5, mutate } = {}) {
  const bytes = new Uint8Array(48 + actualPlainSize + 16);
  bytes.set([0x50, 0x50, 0x52, 0x58, 1, 1, 1, 0, 17, 8, 1, 0], 0);
  for (let i = 0; i < 16; i += 1) bytes[12 + i] = i + 1;
  for (let i = 0; i < 12; i += 1) bytes[28 + i] = 0xa0 + i;
  writeBe64(bytes, 40, declaredPlainSize);
  for (let i = 0; i < actualPlainSize + 16; i += 1) bytes[48 + i] = i & 0xff;
  if (mutate) mutate(bytes);
  return bytes;
}

function throwsCode(fn, code) {
  assert.throws(fn, (error) => error && error.code === code);
}

assert.equal(crc32(new Uint8Array(0)), 0);
assert.equal(crc32(encoder.encode('123456789')), 0xcbf43926);
assert.equal(crc32(encoder.encode('hello world')), 0x0d4a1185);

const tempRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'pipr-web-test-'));
try {
  const textBytes = encoder.encode('hello from pipr\n');
  const binaryBytes = new Uint8Array(256);
  for (let i = 0; i < 256; i += 1) binaryBytes[i] = i;
  const zip = createZip([
    { name: 'folder/hello.txt', data: textBytes, mode: 0o644, mtime: new Date('2024-01-02T03:04:05Z') },
    { name: 'folder', isDir: true, mode: 0o755 },
    { name: 'folder/unicode-é.bin', data: binaryBytes, mode: 0o600 },
    { name: 'empty.txt', data: new Uint8Array(0) },
  ]);

  const zipBuffer = Buffer.from(zip.buffer, zip.byteOffset, zip.byteLength);
  assert.equal(zipBuffer.readUInt32LE(0), 0x04034b50);
  assert.equal(zipBuffer.readUInt16LE(6) & 0x0800, 0x0800);
  assert.equal(zipBuffer.readUInt16LE(8), 0);
  assert.equal(zipBuffer.readUInt32LE(14), crc32(textBytes));
  const eocdOffset = zipBuffer.length - 22;
  assert.equal(zipBuffer.readUInt32LE(eocdOffset), 0x06054b50);
  assert.equal(zipBuffer.readUInt16LE(eocdOffset + 8), 4);
  const centralOffset = zipBuffer.readUInt32LE(eocdOffset + 16);
  const centralSize = zipBuffer.readUInt32LE(eocdOffset + 12);
  assert.equal(zipBuffer.readUInt32LE(centralOffset), 0x02014b50);
  assert.equal(centralOffset + centralSize, eocdOffset);
  assert.equal(zipBuffer.readUInt16LE(centralOffset + 8) & 0x0800, 0x0800);
  assert.equal(zipBuffer.readUInt16LE(centralOffset + 10), 0);

  const zipPath = path.join(tempRoot, 'test.zip');
  const extractPath = path.join(tempRoot, 'extracted');
  fs.writeFileSync(zipPath, zipBuffer);
  execFileSync('unzip', ['-t', zipPath], { stdio: 'pipe' });
  fs.mkdirSync(extractPath);
  execFileSync('unzip', ['-qq', zipPath, '-d', extractPath], { stdio: 'pipe' });
  assert.deepEqual(fs.readFileSync(path.join(extractPath, 'folder/hello.txt')), Buffer.from(textBytes));
  assert.deepEqual(fs.readFileSync(path.join(extractPath, 'folder/unicode-é.bin')), Buffer.from(binaryBytes));
  assert.equal(fs.readFileSync(path.join(extractPath, 'empty.txt')).length, 0);
  assert.equal(fs.statSync(path.join(extractPath, 'folder')).isDirectory(), true);

  assert.throws(() => createZip([{ name: '../evil.txt', data: textBytes }]), /unsafe path component/);
  assert.throws(() => createZip([{ name: '/absolute.txt', data: textBytes }]), /absolute/);
  assert.throws(() => createZip([
    { name: 'same.txt', data: textBytes },
    { name: 'same.txt', data: textBytes },
  ]), /cannot be duplicates/);
  assert.throws(() => createZip([
    { name: 'Foo.txt', data: textBytes },
    { name: 'foo.txt', data: textBytes },
  ]), /differ only by letter case/);
  for (const hostileZipName of ['C:', 'C:x', '\\\\server\\share', 'x/a<b', 'x/a>b', 'x/a"b', 'x/a:b', 'x/a?b', 'x/a*b', 'x/a|b', 'PRN', 'x/AUX.txt', 'x/COM1', 'x/lpt9.txt', 'bad\uD800name']) {
    assert.throws(() => createZip([{ name: hostileZipName, data: textBytes }]), /backslash|drive|punctuation|device|Unicode/, `hostile ZIP path accepted: ${hostileZipName}`);
  }
} finally {
  fs.rmSync(tempRoot, { recursive: true, force: true });
}

const valid = makePprx();
const parsed = parsePprxHeader(valid);
assert.equal(parsed.plainSize, 5);
assert.equal(parsed.logN, 17);
assert.equal(parsed.r, 8);
assert.equal(parsed.p, 1);
assert.deepEqual(Array.from(parsed.salt), Array.from({ length: 16 }, (_, i) => i + 1));
assert.deepEqual(Array.from(parsed.nonce), Array.from({ length: 12 }, (_, i) => 0xa0 + i));
assert.equal(parsed.header.length, 48);
valid[12] = 99;
assert.equal(parsed.salt[0], 1);

throwsCode(() => parsePprxHeader(new Uint8Array(64)), 'invalid-container');
throwsCode(() => parsePprxHeader(makePprx({ mutate: (bytes) => { bytes[8] = 16; } })), 'unsupported-container');
throwsCode(() => parsePprxHeader(makePprx({ declaredPlainSize: 6, actualPlainSize: 5 })), 'invalid-container');
throwsCode(() => parsePprxHeader(makePprx().slice(0, 50)), 'invalid-container');

{
  const plain = encoder.encode('encrypted payload');
  const keyBytes = new Uint8Array(32);
  for (let i = 0; i < 32; i += 1) keyBytes[i] = 255 - i;
  const container = makePprx({ declaredPlainSize: plain.length, actualPlainSize: plain.length });
  const key = await crypto.subtle.importKey('raw', keyBytes, { name: 'AES-GCM' }, false, ['encrypt']);
  const encrypted = new Uint8Array(await crypto.subtle.encrypt(
    { name: 'AES-GCM', iv: container.slice(28, 40), additionalData: container.slice(0, 48), tagLength: 128 },
    key,
    plain,
  ));
  container.set(encrypted, 48);

  let nextPtr = 1024;
  const memory = new Uint8Array(65536);
  const fakeModule = {
    HEAPU8: memory,
    _malloc(size) {
      const ptr = nextPtr;
      nextPtr = (nextPtr + size + 7) & ~7;
      return ptr;
    },
    _free() {},
    _pipr_wasm_scrypt(passwordPtr, passwordLength, saltPtr, saltLength, logN, r, p, outPtr) {
      assert.equal(new TextDecoder().decode(memory.slice(passwordPtr, passwordPtr + passwordLength)), 'correct password');
      assert.deepEqual(Array.from(memory.slice(saltPtr, saltPtr + saltLength)), Array.from({ length: 16 }, (_, i) => i + 1));
      assert.equal(logN, 17);
      assert.equal(r, 8);
      assert.equal(p, 1);
      memory.set(keyBytes, outPtr);
      return 1;
    },
  };
  const decrypted = await decryptPprx(fakeModule, container, 'correct password', 0);
  assert.deepEqual(Array.from(decrypted), Array.from(plain));
}

{
  // This vector is also compiled into native/test_aesgcm.cpp, so WebCrypto and
  // the native implementations are pinned to the same bytes.
  const hex = (value) => Uint8Array.from(value.match(/../g) || [], (byte) => parseInt(byte, 16));
  const keyBytes = hex('92e11dcdaa866f5ce790fd24501f92509aacf4cb8b1339d50c9c1240935dd08b');
  const nonce = hex('ac93a1a6145299bde902f21a');
  const plaintext = hex('2d71bcfa914e4ac045b2aa60955fad24');
  const aad = hex('1e0889016f67601c8ebea4943bc23ad6');
  const expected = hex('8995ae2e6df3dbf96fac7b7137bae67feca5aa77d51d4a0a14d9c51e1da474ab');
  const key = await crypto.subtle.importKey('raw', keyBytes, { name: 'AES-GCM' }, false, ['encrypt', 'decrypt']);
  const sealed = new Uint8Array(await crypto.subtle.encrypt({ name: 'AES-GCM', iv: nonce, additionalData: aad, tagLength: 128 }, key, plaintext));
  assert.deepEqual(Array.from(sealed), Array.from(expected), 'cross-platform AES-GCM encryption vector mismatch');
  const opened = new Uint8Array(await crypto.subtle.decrypt({ name: 'AES-GCM', iv: nonce, additionalData: aad, tagLength: 128 }, key, sealed));
  assert.deepEqual(Array.from(opened), Array.from(plaintext), 'cross-platform AES-GCM decryption vector mismatch');
}

const singleMeta = validateMetadata({ solid: false, filename: 'example.txt', rawSize: 4, backend: 'balanced' }, 4);
assert.equal(singleMeta.filename, 'example.txt');
const solidMeta = validateMetadata({
  solid: true,
  rawSize: 6,
  backend: 'balanced',
  entries: [
    { path: 'b.txt', offset: 3, size: 3, isDir: false, mode: 420 },
    { path: 'a.txt', offset: 0, size: 3, isDir: false, mode: 420 },
  ],
}, 6);
assert.deepEqual(solidMeta.entries.map((entry) => entry.path), ['a.txt', 'b.txt']);
throwsCode(() => validateMetadata({
  solid: true,
  rawSize: 6,
  backend: 'balanced',
  entries: [
    { path: 'a.txt', offset: 0, size: 4, isDir: false },
    { path: 'b.txt', offset: 2, size: 4, isDir: false },
  ],
}, 6), 'decoder-error');
throwsCode(() => validateMetadata({
  solid: true,
  rawSize: 0,
  backend: 'balanced',
  entries: [
    { path: 'same.txt', offset: 0, size: 0, isDir: false },
    { path: 'same.txt', offset: 0, size: 0, isDir: false },
  ],
}, 0), 'decoder-error');
throwsCode(() => validateMetadata({
  solid: true,
  rawSize: 0,
  backend: 'balanced',
  entries: [
    { path: 'Foo.txt', offset: 0, size: 0, isDir: false },
    { path: 'foo.txt', offset: 0, size: 0, isDir: false },
  ],
}, 0), 'decoder-error');
throwsCode(() => validateMetadata({
  solid: true,
  rawSize: 0,
  backend: 'balanced',
  entries: [
    { path: 'a', offset: 0, size: 0, isDir: false },
    { path: 'a/b', offset: 0, size: 0, isDir: false },
  ],
}, 0), 'decoder-error');
throwsCode(() => validateMetadata({
  solid: true,
  rawSize: 0,
  backend: 'balanced',
  entries: [
    { path: 'Foo', offset: 0, size: 0, isDir: false },
    { path: 'foo/bar', offset: 0, size: 0, isDir: false },
  ],
}, 0), 'decoder-error');


{
  const one = planCreateFiles([{ name: 'note.txt', size: 4 }]);
  assert.equal(one.solid, false);
  assert.equal(one.inputName, 'note.txt');
  assert.equal(suggestedArchiveName(one), 'note.txt.pipr');

  const many = planCreateFiles([
    { path: 'folder/b.txt', size: 2 },
    { path: 'folder/sub/a.txt', size: 3 },
  ]);
  assert.equal(many.solid, true);
  assert.equal(suggestedArchiveName(many), 'folder.pipr');
  assert.deepEqual(many.files.map((file) => file.archivePath), ['folder/sub/a.txt', 'folder/b.txt']);
  assert.deepEqual(many.directories.map((entry) => entry.path), ['folder', 'folder/sub']);

  assert.throws(
    () => planCreateFiles([{ path: '../outside.txt', size: 1 }]),
    /archived safely/i,
  );
  assert.throws(
    () => planCreateFiles([{ path: 'a.txt', size: CREATE_MEMORY_CAP_BYTES + 1 }]),
    /limited to 1 GB/i,
  );
  assert.equal(CREATE_ENCRYPTED_MEMORY_CAP_BYTES, CREATE_MEMORY_CAP_BYTES, 'encrypted and unencrypted browser caps match');
  assert.throws(
    () => planCreateFiles([
      { path: 'folder', size: 1 },
      { path: 'folder/a.txt', size: 1 },
    ]),
    /file and folder use the same archive path/i,
  );
  assert.equal(
    planCreateFiles([{ path: `folder/${'é'.repeat(200)}`, size: 1 }]).files.length,
    1,
    'valid Unicode names over 255 UTF-8 bytes remain archivable',
  );
  assert.ok(recipientNote(false).includes('not uploaded'));
  assert.ok(recipientNote(false).includes('do not need to install'));
  assert.ok(recipientNote(true).includes('password I sent separately'));
  assert.throws(
    () => planCreateFiles([{ path: 'Foo.txt', size: 1 }, { path: 'foo.txt', size: 1 }]),
    /letter case/,
  );
  assert.throws(
    () => planCreateFiles([{ path: 'Folder/a.txt', size: 1 }, { path: 'folder/b.txt', size: 1 }]),
    /letter case/,
  );
  assert.throws(
    () => planCreateFiles([{ path: 'Folder', size: 1 }, { path: 'folder/a.txt', size: 1 }]),
    /same archive path ignoring letter case/,
  );
  const hostilePaths = [
    'a\\\\b', '\\\\server\\share', 'C:', 'C:x', 'C:/x', 'x/C:y',
    'x/a<b', 'x/a>b', 'x/a"b', 'x/a:b', 'x/a?b', 'x/a*b', 'x/a|b',
    'CON', 'PRN', 'x/AUX.txt', 'x/nul.txt', 'x/COM1', 'x/lpt9.txt', 'x/COM¹', 'x/LPT³.txt',
    'name.', 'name ', 'bad\u0001name', 'bad\u007fname', 'bad\uD800name',
  ];
  for (const hostile of hostilePaths) {
    assert.throws(() => planCreateFiles([{ path: hostile, size: 1 }]), /cannot be archived|unsafe|dot or space|control|drive|backslashes|punctuation|device|unicode/i, `hostile creator path accepted: ${hostile}`);
    assert.throws(() => validateArchivePath(hostile), `hostile worker path accepted: ${hostile}`);
    assert.throws(() => validateStoredName(hostile), `hostile stored name accepted: ${hostile}`);
  }
  assert.throws(() => validateMetadata({ solid: false, filename: 'C:x', rawSize: 1 }), /unsafe path/i);
  assert.throws(() => validateMetadata({ solid: true, entries: [{ path: 'x/C:y', offset: 0, size: 1, isDir: false, mode: 0, crc32: 0 }], rawSize: 1 }, 1), /unsafe path/i);
}

{
  const memoryFile = (name, text, lastModified = 1700000000000) => {
    const source = new Blob([text]);
    return { source, name, size: source.size, lastModified };
  };
  const first = memoryFile('note.txt', 'same contents');
  const same = memoryFile('note.txt', 'same contents');
  const distinct = memoryFile('note.txt', 'different contents');
  const deduped = await mergeCreateFiles([first], [same]);
  assert.equal(deduped.length, 1, 'identical file contents should not be added twice');
  const merged = await mergeCreateFiles([first], [distinct]);
  assert.equal(merged.length, 2, 'distinct files with matching metadata must both stay in the draft');
  assert.deepEqual(merged.map(createFileArchivePath), ['note.txt', 'note 2.txt']);
  const planned = planCreateFiles(merged);
  assert.equal(planned.files.length, 2);

  const folderFile = {
    source: new Blob(['folder contents']),
    path: 'folder/a.txt',
    name: 'a.txt',
    size: 15,
    lastModified: 1700000000000,
  };
  const firstFolderNamed = memoryFile('folder', 'first root file');
  const secondFolderNamed = memoryFile('folder', 'second root file');
  const folderMerged = await mergeCreateFiles([folderFile], [firstFolderNamed, secondFolderNamed]);
  assert.equal(folderMerged.length, 3);
  assert.deepEqual(folderMerged.map(createFileArchivePath), ['folder/a.txt', 'folder 2', 'folder 3']);
  assert.equal(planCreateFiles(folderMerged).files.length, 3);

  const repeated = [];
  for (let index = 0; index < 200; index += 1) {
    repeated.push(memoryFile('repeat.txt', `distinct ${index}`));
  }
  const repeatedMerged = await mergeCreateFiles([], repeated);
  assert.equal(repeatedMerged.length, 200);
  assert.equal(new Set(repeatedMerged.map(createFileArchivePath)).size, 200);

  const longName = `${'a'.repeat(251)}.txt`;
  const longMerged = await mergeCreateFiles([], [
    memoryFile(longName, 'first'),
    memoryFile(longName, 'secnd'),
  ]);
  assert.equal(longMerged.length, 2);
  for (const entry of longMerged) {
    const archivePath = createFileArchivePath(entry);
    assert.ok(Buffer.byteLength(archivePath, 'utf8') <= 255, archivePath);
  }
  assert.equal(planCreateFiles(longMerged).files.length, 2);
}


{
  const hugeInput = {
    size: BROWSER_DECODE_STREAM_ARCHIVE_CAP_BYTES + 1,
    slice() {
      throw new Error('oversized input should be rejected before ranged reads');
    },
  };
  await assert.rejects(
    () => decodeArchiveInput(null, hugeInput, '', 0),
    (error) => error && error.code === 'memory-cap' && /streaming decoder limit/i.test(error.message),
  );
}

{
  const swSource = fs.readFileSync(new URL('./sw.js', import.meta.url), 'utf8');
  assert.ok(swSource.includes("'./pipr_creator.js'"), 'service worker must cache pipr_creator.js');
  assert.ok(swSource.includes("'./format.js'"), 'service worker must cache format.js');
  assert.ok(swSource.includes("'./sw.js'"), 'service worker asset list must cover the full deployment set');
  assert.ok(!swSource.includes('ignoreSearch'), 'service worker must not use query-insensitive executable matching');
  const pagesWorkflow = fs.readFileSync(new URL('../.github/workflows/pages.yml', import.meta.url), 'utf8');
  assert.ok(pagesWorkflow.includes('web/pipr_creator.js'), 'Pages artifact must include pipr_creator.js');
  assert.ok(pagesWorkflow.includes('web/pipr_crypto.js'), 'Pages artifact must include pipr_crypto.js');
  assert.ok(pagesWorkflow.includes('web/format.js'), 'Pages artifact must include format.js');
}

{
  const meta = createResultMeta({
    solid: true,
    encrypted: false,
    rawSize: 219,
    inputSize: 52,
    plainSize: 100,
    fileCount: 2,
    directoryCount: 1,
    inputName: '',
    suggestedName: 'folder.pipr',
  }, 90);
  assert.equal(meta.inputSize, 52);
  assert.equal(meta.rawSize, 219);
  assert.equal(meta.archiveSize, 90);
}

{
  assert.equal(compressionLine(100, 80), '100 B original, 80 B archive, 20% smaller');
  assert.equal(compressionLine(79, 288), '');
  assert.equal(compressionLine(100, 100), '');
  assert.equal(compressionLine(0, 0), '');
  assert.ok(compressionLine(100000, 99999).endsWith('<0.1% smaller'));
  assert.equal(compressionLine(135266304, 8098), '129 MB original, 7.9 KB archive, 16,704x smaller');
  assert.equal(compressionLine(32768, 155), '32 KB original, 155 B archive, 211x smaller');
  assert.equal(formatBytes(1536), '1.5 KB');
}

{
  const appSource = fs.readFileSync(new URL('./app.js', import.meta.url), 'utf8');
  assert.ok(appSource.includes('openStandaloneCreator(sendFiles)'), 'ordinary dropped files must enter browser creation');
  assert.ok(appSource.includes("type: 'warmup'"), 'decoder and creator workers must warm up');
  assert.ok(appSource.includes('item.meta?.solid && !item.zipBuffer && !item.zipBuilding'), 'solid archives may prepare ZIP output in the background');
  assert.ok(appSource.includes('queueCreatorFileMerge(item, files)'), 'Choose more files must merge into an unfinished draft');
  assert.ok(appSource.includes('Pack more files'), 'standalone creation must offer a fresh draft after completion');
  assert.ok(!appSource.includes('autoDownloaded: true'), 'single file output must not download automatically');
  assert.ok(!appSource.includes('if (!item.encrypted) downloadZip(item)'), 'ZIP output must wait for an explicit save action');
  assert.ok(appSource.includes('webkitGetAsEntry'), 'folder drops must use directory entries when available');
  assert.ok(appSource.includes('item.getAsEntry'), 'folder drops must use the unprefixed entry API when available');
  assert.ok(appSource.includes('getAsFileSystemHandle'), 'folder drops must fall back to file system handles');
  assert.ok(appSource.includes('webkitRelativePath'), 'folder drop fallback must preserve browser supplied nested paths');
  assert.ok(appSource.includes('readEntries(resolve, reject)'), 'folder drop traversal must read every directory batch');
  assert.ok(appSource.includes('unreadableDirectory'), 'folder drop traversal failure must be reported safely');
  assert.ok(appSource.includes('file.fromDirectory'), 'nested folder payload files must not open as archives');
  assert.ok(appSource.includes('file-summary'), 'draft files must be inspectable');
  assert.ok(appSource.includes('removeCreatorFile(item, index)'), 'draft files must be individually removable');
  const indexSource = fs.readFileSync(new URL('./index.html', import.meta.url), 'utf8');
  assert.ok(indexSource.includes('id="dragOverlay"'), 'landing page must expose whole page drag feedback');
  assert.ok(!indexSource.includes('id="createButton"'), 'landing page must not expose a duplicate creation route');
  assert.ok(indexSource.includes('Nothing is sent to pipr'), 'landing page must explain local processing plainly');
  const selfHosting = fs.readFileSync(new URL('../docs/self-hosting.md', import.meta.url), 'utf8');
  assert.ok(selfHosting.includes('format.js'), 'self hosting deployment list must include format.js');
  assert.ok(selfHosting.includes('pipr_crypto.js'), 'self hosting deployment list must include pipr_crypto.js');
  assert.ok(selfHosting.includes('pipr-extractor-v8'), 'self hosting cache version must match sw.js');
}

{
  const parts = [new Uint8Array([1, 2]), new Blob([new Uint8Array([3, 4])]), new Uint8Array([5])];
  const joined = await concatenateArchiveParts(parts, 5);
  assert.deepEqual(Array.from(joined), [1, 2, 3, 4, 5]);
  assert.equal(parts[0], null, 'concatenation should release archive part references');
  await assert.rejects(
    () => concatenateArchiveParts([new Uint8Array([1, 2])], 3),
    /inconsistent sizes/i,
  );
}

console.log('web tests passed');
