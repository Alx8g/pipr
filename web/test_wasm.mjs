#!/usr/bin/env node
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import createPiprDecoder from './pipr_decoder.js';
import { compressFastBytes, createStreamingCodec, decodeArchiveInput, decryptPprx as decryptPprxWorker } from './worker.js';
import { createPiprArchive, recipientNote } from './pipr_creator.js';
import { crc32 } from './zip_writer.js';

const repo = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const pipr = path.join(repo, 'pipr');
assert.ok(fs.existsSync(pipr), 'pipr binary not found');

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'pipr-wasm-test-'));
const modulePromise = createPiprDecoder();
let passed = 0;

function note(message) {
  console.log(`ok ${++passed} - ${message}`);
}

function writeFileRel(root, rel, data) {
  const file = path.join(root, rel);
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, data);
}

function makeDeterministicText(length, seed) {
  const charset = 'etaoin shrdlu\nabcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 _=:$()#.\t';
  let state = seed >>> 0;
  const out = Buffer.alloc(length);
  for (let i = 0; i < length; ++i) {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    const r = (state >>> 24) & 255;
    out[i] = (i % 41 === 40) ? 10 : charset.charCodeAt(r % charset.length);
  }
  return out;
}

function pinTreeTimes(root, time = new Date('2024-01-02T03:04:05.500Z')) {
  fs.utimesSync(root, time, time);
  for (const name of fs.readdirSync(root)) {
    const full = path.join(root, name);
    if (fs.statSync(full).isDirectory()) pinTreeTimes(full, time);
    else fs.utimesSync(full, time, time);
  }
}

function runPipr(args, input) {
  return execFileSync(pipr, args, {
    input,
    stdio: ['pipe', 'pipe', 'pipe'],
    maxBuffer: 32 * 1024 * 1024,
  });
}

function compress(inputPath, outputPath, mode, extra = [], stdin) {
  runPipr(['c', '-q', '-f', '--mode', mode, ...extra, inputPath, outputPath], stdin);
  assert.ok(fs.existsSync(outputPath), `archive was not created: ${outputPath}`);
}

function readCString(mod, ptr) {
  if (!ptr) return '';
  const bytes = [];
  for (let p = ptr; mod.HEAPU8[p] !== 0; ++p) bytes.push(mod.HEAPU8[p]);
  return Buffer.from(bytes).toString('utf8');
}

async function decodePlain(mod, archive, label) {
  const ptr = mod._malloc(Math.max(1, archive.length));
  assert.notEqual(ptr, 0, `${label}: malloc failed`);
  mod.HEAPU8.set(archive, ptr);
  let ok;
  try {
    ok = mod._pipr_wasm_decode(ptr, archive.length);
  } finally {
    mod._free(ptr);
  }
  const error = readCString(mod, mod._pipr_wasm_last_error_ptr());
  const resultLen = mod._pipr_wasm_result_len();
  const resultPtr = mod._pipr_wasm_result_ptr();
  const data = resultLen ? Buffer.from(mod.HEAPU8.slice(resultPtr, resultPtr + resultLen)) : Buffer.alloc(0);
  const metaLen = mod._pipr_wasm_result_meta_len();
  const metaPtr = mod._pipr_wasm_result_meta_ptr();
  const metaText = metaLen ? Buffer.from(mod.HEAPU8.slice(metaPtr, metaPtr + metaLen)).toString('utf8') : '';
  let meta = null;
  if (metaText) meta = JSON.parse(metaText);
  mod._pipr_wasm_free_result();
  return { ok, error, data, meta, metaText };
}

async function expectSingle(mod, archive, original, expectedName, label) {
  const r = await decodePlain(mod, archive, label);
  assert.equal(r.ok, 1, `${label}: decode failed: ${r.error}`);
  assert.equal(r.error, '', `${label}: unexpected error string`);
  assert.ok(r.meta, `${label}: missing metadata`);
  assert.equal(r.meta.solid, false, `${label}: archive should not be solid`);
  assert.equal(r.meta.filename, expectedName, `${label}: filename metadata mismatch`);
  assert.equal(r.meta.rawSize, original.length, `${label}: raw size mismatch`);
  assert.equal(typeof r.meta.backend, 'string', `${label}: backend metadata missing`);
  assert.ok(r.data.equals(original), `${label}: decoded bytes differ`);
  note(`${label} single file bit exact (${r.meta.backend})`);
}

function collectFiles(root, base = root, out = new Map()) {
  for (const name of fs.readdirSync(base).sort()) {
    const full = path.join(base, name);
    const st = fs.lstatSync(full);
    const rel = path.relative(root, full).split(path.sep).join('/');
    if (st.isDirectory()) collectFiles(root, full, out);
    else if (st.isFile()) out.set(rel, fs.readFileSync(full));
  }
  return out;
}

async function expectSolid(mod, archive, folder, label) {
  const r = await decodePlain(mod, archive, label);
  assert.equal(r.ok, 1, `${label}: decode failed: ${r.error}`);
  assert.equal(r.error, '', `${label}: unexpected error string`);
  assert.ok(r.meta, `${label}: missing metadata`);
  assert.equal(r.meta.solid, true, `${label}: archive should be solid`);
  assert.equal(typeof r.meta.backend, 'string', `${label}: backend metadata missing`);
  assert.ok(Array.isArray(r.meta.entries), `${label}: entries missing`);

  const expected = collectFiles(folder);
  const files = r.meta.entries.filter((e) => !e.isDir);
  const dirs = r.meta.entries.filter((e) => e.isDir);
  assert.ok(dirs.length >= 1, `${label}: directory entries missing`);
  assert.equal(files.length, expected.size, `${label}: file entry count mismatch`);

  const seen = new Set();
  for (const entry of files) {
    assert.ok(!path.isAbsolute(entry.path), `${label}: absolute output path rejected`);
    assert.ok(!entry.path.split('/').includes('..'), `${label}: traversal output path rejected`);
    assert.ok(Number.isInteger(entry.offset) && Number.isInteger(entry.size), `${label}: invalid entry geometry`);
    assert.ok(entry.offset >= 0 && entry.size >= 0 && entry.offset + entry.size <= r.data.length,
      `${label}: entry outside concatenated payload`);
    assert.ok(expected.has(entry.path), `${label}: unexpected entry ${entry.path}`);
    assert.ok(!seen.has(entry.path), `${label}: duplicate entry ${entry.path}`);
    seen.add(entry.path);
    const actual = r.data.subarray(entry.offset, entry.offset + entry.size);
    assert.ok(actual.equals(expected.get(entry.path)), `${label}: bytes differ for ${entry.path}`);
  }
  assert.equal(seen.size, expected.size, `${label}: missing file entries`);
  note(`${label} solid archive bit exact (${files.length} files, ${r.meta.backend})`);
  return r;
}

async function expectStreamedSolidDecode(mod, archive, folder, label, password = '') {
  const decoded = await decodeArchiveInput(mod, new Blob([archive]), password, 0);
  assert.equal(decoded.streamed, true, `${label}: bounded streaming decode was not used`);
  assert.ok(decoded.data instanceof Blob, `${label}: streamed output is not a Blob`);
  assert.equal(decoded.meta.solid, true, `${label}: streamed metadata should be solid`);
  const expected = collectFiles(folder);
  const files = decoded.meta.entries.filter((entry) => !entry.isDir);
  assert.equal(files.length, expected.size, `${label}: streamed file count mismatch`);
  for (const entry of files) {
    const bytes = Buffer.from(await decoded.data.slice(entry.offset, entry.offset + entry.size).arrayBuffer());
    assert.ok(expected.has(entry.path), `${label}: unexpected streamed entry ${entry.path}`);
    assert.ok(bytes.equals(expected.get(entry.path)), `${label}: streamed bytes differ for ${entry.path}`);
  }
  note(`${label} bounded streaming decode bit exact`);
}

function parsePprx(archive) {
  assert.ok(archive.length >= 64, 'PPRX archive too short');
  assert.equal(archive.subarray(0, 4).toString('latin1'), 'PPRX', 'PPRX magic mismatch');
  assert.equal(archive[4], 1, 'unsupported PPRX version');
  assert.equal(archive[5], 1, 'unsupported PPRX KDF');
  assert.equal(archive[6], 1, 'unsupported PPRX cipher');
  return {
    header: archive.subarray(0, 48),
    logN: archive[8],
    r: archive[9],
    p: archive[10],
    salt: archive.subarray(12, 28),
    nonce: archive.subarray(28, 40),
    plaintextLength: Number(archive.readBigUInt64BE(40)),
    ciphertextAndTag: archive.subarray(48),
  };
}

function deriveKey(mod, password, pprx) {
  const passwordBytes = Buffer.from(password, 'utf8');
  const passPtr = mod._malloc(Math.max(1, passwordBytes.length));
  const saltPtr = mod._malloc(pprx.salt.length);
  const keyPtr = mod._malloc(32);
  assert.ok(passPtr && saltPtr && keyPtr, 'scrypt allocation failed');
  mod.HEAPU8.set(passwordBytes, passPtr);
  mod.HEAPU8.set(pprx.salt, saltPtr);
  const ok = mod._pipr_wasm_scrypt(passPtr, passwordBytes.length, saltPtr, pprx.salt.length,
    pprx.logN, pprx.r, pprx.p, keyPtr);
  const key = Buffer.from(mod.HEAPU8.slice(keyPtr, keyPtr + 32));
  mod._free(passPtr);
  mod._free(saltPtr);
  mod._free(keyPtr);
  assert.equal(ok, 1, 'WASM scrypt failed');
  return key;
}

async function decryptPprx(mod, archive, password) {
  const plain = await decryptPprxWorker(mod, archive, password);
  assert.equal(Buffer.from(plain.subarray(0, 4)).toString('latin1'), 'PPR2', 'decrypted payload is not PPR2');
  return Buffer.from(plain);
}

async function encryptPprxV1Legacy(mod, plainArchive, password) {
  const plain = Buffer.from(plainArchive);
  const header = Buffer.alloc(48);
  header.write('PPRX', 0, 'latin1');
  header[4] = 1;
  header[5] = 1;
  header[6] = 1;
  header[8] = 17;
  header[9] = 8;
  header[10] = 1;
  crypto.randomFillSync(header.subarray(12, 28));
  crypto.randomFillSync(header.subarray(28, 40));
  header.writeBigUInt64BE(BigInt(plain.length), 40);
  const keyBytes = deriveKey(mod, password, {
    logN: 17,
    r: 8,
    p: 1,
    salt: header.subarray(12, 28),
  });
  const key = await crypto.subtle.importKey('raw', keyBytes, 'AES-GCM', false, ['encrypt']);
  const sealed = Buffer.from(await crypto.subtle.encrypt(
    { name: 'AES-GCM', iv: header.subarray(28, 40), additionalData: header, tagLength: 128 },
    key,
    plain,
  ));
  return Buffer.concat([header, sealed]);
}

async function main() {
  console.log(`using pipr: ${pipr}`);
  console.log(`test dir: ${tmp}`);
  const mod = await modulePromise;
  assert.equal(typeof mod._pipr_wasm_decode, 'function', 'decode export missing');
  assert.equal(typeof mod._pipr_wasm_scrypt, 'function', 'scrypt export missing');
  assert.ok(mod.HEAPU8 instanceof Uint8Array, 'HEAPU8 runtime export missing');

  const text = Buffer.from('abc'.repeat(1667), 'utf8');
  const binary = Buffer.alloc(8192);
  for (let i = 0; i < binary.length; ++i) binary[i] = (i * 31 + (i >> 3) * 17) & 255;

  const fastInput = path.join(tmp, 'fast-input.txt');
  fs.writeFileSync(fastInput, text);
  const fastArchive = path.join(tmp, 'fast.pipr');
  compress(fastInput, fastArchive, 'fast');
  await expectSingle(mod, fs.readFileSync(fastArchive), text, 'fast-input.txt', 'fast mode');

  const autoInput = path.join(tmp, 'auto-input.js');
  writeFileRel(tmp, 'auto-input.js', text);
  const autoArchive = path.join(tmp, 'auto.pipr');
  compress(autoInput, autoArchive, 'auto');
  await expectSingle(mod, fs.readFileSync(autoArchive), text, 'auto-input.js', 'auto mode');

  const smallestInput = path.join(tmp, 'smallest-input.txt');
  fs.writeFileSync(smallestInput, text);
  const smallestArchive = path.join(tmp, 'smallest.pipr');
  compress(smallestInput, smallestArchive, 'smallest');
  await expectSingle(mod, fs.readFileSync(smallestArchive), text, 'smallest-input.txt', 'smallest mode');

  for (const [mode, payload] of [
    ['balanced', text], ['cmx', text],
    ['turbo', binary], ['pcm', binary], ['swift', binary], ['hutter', binary],
  ]) {
    const input = path.join(tmp, `${mode}-input.bin`);
    fs.writeFileSync(input, payload);
    const archive = path.join(tmp, `${mode}.pipr`);
    compress(input, archive, mode);
    await expectSingle(mod, fs.readFileSync(archive), payload, `${mode}-input.bin`, `${mode} mode`);
  }

  const filteredInput = path.join(tmp, 'filtered.b64');
  fs.writeFileSync(filteredInput, Buffer.alloc(900).map((_, i) => (i * 37 + 11) & 255).toString('base64'));
  const filteredArchive = path.join(tmp, 'filtered.pipr');
  compress(filteredInput, filteredArchive, 'auto');
  await expectSingle(mod, fs.readFileSync(filteredArchive), fs.readFileSync(filteredInput), 'filtered.b64', 'reversible filter');
  const filteredHeader = fs.readFileSync(filteredArchive);
  assert.notEqual(filteredHeader[5] & 2, 0, 'test input did not exercise reversible filters');

  const folder = path.join(tmp, 'folder');
  writeFileRel(folder, 'a.txt', Buffer.from('alpha alpha alpha\n'.repeat(120)));
  writeFileRel(folder, 'sub/nested/b.txt', Buffer.from('beta beta beta\n'.repeat(110)));
  writeFileRel(folder, 'sub/copy-of-a.txt', Buffer.from('alpha alpha alpha\n'.repeat(120)));
  writeFileRel(folder, 'empty.bin', Buffer.alloc(0));
  writeFileRel(folder, 'assets/photo.jpg', Buffer.concat([Buffer.from([0xff, 0xd8, 0xff, 0xe0]), binary]));
  const solidArchive = path.join(tmp, 'folder.pipr');
  compress(folder, solidArchive, 'fast');
  await expectSolid(mod, fs.readFileSync(solidArchive), folder, 'multi file');

  const defaultFolder = path.join(tmp, 'default-folder');
  writeFileRel(defaultFolder, 'a.txt', Buffer.from('default archives use fast\n'.repeat(80)));
  writeFileRel(defaultFolder, 'sub/b.txt', Buffer.from('browser safe output\n'.repeat(70)));
  const defaultArchive = path.join(tmp, 'default-folder.pipr');
  runPipr(['c', '-q', '-f', defaultFolder, defaultArchive]);
  const defaultResult = await expectSolid(mod, fs.readFileSync(defaultArchive), defaultFolder, 'default mode');
  assert.equal(defaultResult.meta.backend, 'fast', 'default compression must stay on the browser safe fast backend');
  note('default compression uses browser safe fast backend');

  const rasterFolder = path.join(tmp, 'auto-raster-folder');
  fs.mkdirSync(path.join(rasterFolder, 'sub'), { recursive: true });
  // This fixed corpus crosses the floating point contraction boundary that
  // previously made native turbo archives undecodable in the browser.
  fs.writeFileSync(path.join(rasterFolder, 'a.md'), makeDeterministicText(6060, 1194532961));
  fs.writeFileSync(path.join(rasterFolder, 'sub/Makefile'), makeDeterministicText(12727, 1885721918));
  fs.writeFileSync(path.join(rasterFolder, 'sub/x.txt'), Buffer.alloc(10000, 'x'));
  pinTreeTimes(rasterFolder);
  const rasterArchive = path.join(tmp, 'auto-raster.pipr');
  compress(rasterFolder, rasterArchive, 'auto');
  const rasterResult = await expectSolid(mod, fs.readFileSync(rasterArchive), rasterFolder, 'auto raster regression');
  assert.equal(rasterResult.meta.backend, 'turbo', 'regression input no longer exercises the turbo raster decoder');
  note('auto turbo raster solid archive decodes in WASM');

  const swiftInput = path.join(tmp, 'swift-corpus.txt');
  const swiftSeed = fs.readFileSync(path.join(repo, 'README.md'));
  const swiftParts = [];
  for (let i = 0; i < 420; ++i) swiftParts.push(swiftSeed, Buffer.from(`\n// corpus lane ${i}\n`));
  fs.writeFileSync(swiftInput, Buffer.concat(swiftParts));
  const swiftArchive = path.join(tmp, 'auto-swift.pipr');
  compress(swiftInput, swiftArchive, 'auto', ['-T', '1']);
  const swiftInfo = runPipr(['info', swiftArchive]).toString('utf8');
  assert.match(swiftInfo, /backend=swift/, 'regression input no longer exercises the swift decoder');
  const swiftBytes = fs.readFileSync(swiftInput);
  const swiftArchiveBytes = fs.readFileSync(swiftArchive);
  const swiftDecode = await decodePlain(mod, swiftArchiveBytes, 'auto swift regression');
  if (swiftDecode.ok === 1) {
    assert.ok(swiftDecode.data.equals(swiftBytes), 'auto swift regression decoded bytes differ');
    note(`auto swift corpus bit exact (${swiftDecode.meta.backend})`);
  } else {
    assert.match(swiftDecode.error, /bad_alloc|memory/i, `auto swift regression failed unexpectedly: ${swiftDecode.error}`);
    note(`auto swift corpus failed cleanly within browser memory (${swiftDecode.error})`);
  }

  const fastLargeArchive = path.join(tmp, 'fast-large-corpus.pipr');
  compress(swiftInput, fastLargeArchive, 'fast', ['-T', '1']);
  const fastLargeDecode = await decodePlain(mod, fs.readFileSync(fastLargeArchive), 'fast large corpus regression');
  assert.equal(fastLargeDecode.ok, 1, `fast large corpus decode failed: ${fastLargeDecode.error}`);
  assert.ok(fastLargeDecode.data.equals(swiftBytes), 'fast large corpus decoded bytes differ');
  note(`fast large corpus bit exact (${fastLargeDecode.meta.backend})`);

  const hutterInput = path.join(tmp, 'fast-hutter-corpus.txt');
  const hutterUnits = [];
  for (let i = 0; i < 256; i += 1) {
    hutterUnits.push(Buffer.from(
      `function worker${i}(input){const state={index:${i},cache:Map};return input.replace(/token/g,"value-${i}");}\n` +
      `{"module":"feature-${i}","flags":[true,false,true],"bytes":"0123456789abcdef"}\n`,
      'utf8',
    ));
  }
  const hutterParts = [];
  let hutterLength = 0;
  for (let i = 0; hutterLength < 17 * 1024 * 1024 + 123; i += 1) {
    const chunk = Buffer.concat([
      hutterUnits[i % hutterUnits.length],
      Buffer.from(`// deterministic browser payload chunk ${i} with repeated source structure and json data\n`, 'utf8'),
    ]);
    hutterParts.push(chunk);
    hutterLength += chunk.length;
  }
  const hutterBytes = Buffer.concat(hutterParts).subarray(0, 17 * 1024 * 1024 + 123);
  fs.writeFileSync(hutterInput, hutterBytes);
  const hutterArchive = path.join(tmp, 'fast-hutter-corpus.pipr');
  compress(hutterInput, hutterArchive, 'fast', ['-T', '1']);
  const hutterInfo = runPipr(['info', hutterArchive]).toString('utf8');
  assert.match(hutterInfo, /backend=hutter/, 'large text fast archive no longer exercises the hutter decoder');
  const hutterDecode = await decodePlain(mod, fs.readFileSync(hutterArchive), 'fast hutter corpus regression');
  assert.equal(hutterDecode.ok, 1, `fast hutter corpus decode failed: ${hutterDecode.error}`);
  assert.ok(hutterDecode.data.equals(hutterBytes), 'fast hutter corpus decoded bytes differ');
  note('large fast text archive bit exact (hutter)');

  const password = 'correct horse battery staple';
  const passwordInput = `${password}\n`;
  const encryptedInput = path.join(tmp, 'secret.txt');
  fs.writeFileSync(encryptedInput, text);
  const encryptedArchive = path.join(tmp, 'secret.pipr');
  compress(encryptedInput, encryptedArchive, 'fast', ['--encrypt', '--password-stdin'], passwordInput);
  const decryptedSingle = await decryptPprx(mod, fs.readFileSync(encryptedArchive), password);
  await expectSingle(mod, decryptedSingle, text, 'secret.txt', 'encrypted');
  note('encrypted archive scrypt and AES-GCM unwrap');

  const encryptedSolidArchive = path.join(tmp, 'folder-encrypted.pipr');
  compress(folder, encryptedSolidArchive, 'fast', ['--encrypt', '--password-stdin'], passwordInput);
  const decryptedSolid = await decryptPprx(mod, fs.readFileSync(encryptedSolidArchive), password);
  await expectSolid(mod, decryptedSolid, folder, 'encrypted multi file');
  note('encrypted solid archive scrypt and AES-GCM unwrap');

  await testBrowserCreatedArchives(mod);


function collectComparableFiles(root) {
  return collectFiles(root);
}

function expectNativeFile(archivePath, original, label, password = '') {
  const output = path.join(tmp, `${label}-native-output`);
  const args = ['d', '-q', '-f'];
  if (password) args.push('--password-stdin');
  args.push(archivePath, output);
  runPipr(args, password ? `${password}\n` : undefined);
  assert.ok(fs.statSync(output).isFile(), `${label}: native output is not a file`);
  assert.ok(fs.readFileSync(output).equals(original), `${label}: native decoded bytes differ`);
  note(`${label} browser created single file decoded natively`);
}

function expectNativeTree(archivePath, sourceRoot, label, password = '') {
  const output = path.join(tmp, `${label}-native-tree`);
  const args = ['d', '-q', '-f'];
  if (password) args.push('--password-stdin');
  args.push(archivePath, output);
  runPipr(args, password ? `${password}\n` : undefined);
  const expected = collectComparableFiles(sourceRoot);
  const actual = collectComparableFiles(output);
  assert.equal(actual.size, expected.size, `${label}: native extracted file count mismatch`);
  for (const [rel, bytes] of expected) {
    assert.ok(actual.has(rel), `${label}: native extraction missing ${rel}`);
    assert.ok(actual.get(rel).equals(bytes), `${label}: native extracted bytes differ for ${rel}`);
  }
  note(`${label} browser created solid archive decoded natively`);
}

async function createInBrowser(mod, entries, password = '', extra = {}) {
  return createPiprArchive(entries, {
    password,
    compressFast: (bytes) => compressFastBytes(mod, bytes),
    streamCodec: createStreamingCodec(mod),
    deriveKey: (passwordValue, salt) => deriveKey(mod, passwordValue, {
      salt,
      logN: 17,
      r: 8,
      p: 1,
    }),
    ...extra,
  });
}

function archiveWithStoredName(archive, nameBytes) {
  const original = Buffer.from(archive);
  assert.equal((original[5] & 0x40) !== 0, true, 'fixture archive needs v3 stored-name metadata');
  const oldLength = original[78];
  const payload = original.subarray(79 + oldLength);
  const out = Buffer.concat([
    original.subarray(0, 78),
    Buffer.from([nameBytes.length]),
    Buffer.from(nameBytes),
    payload,
  ]);
  const crcInput = Buffer.concat([out.subarray(0, 74), Buffer.from([nameBytes.length]), Buffer.from(nameBytes)]);
  out.writeUInt32LE(crc32(crcInput), 74);
  return out;
}

function uvarBytes(value) {
  let remaining = BigInt(value);
  const out = [];
  do {
    let byte = Number(remaining & 0x7fn);
    remaining >>= 7n;
    if (remaining !== 0n) byte |= 0x80;
    out.push(byte);
  } while (remaining !== 0n);
  return Buffer.from(out);
}

function ezStoredFrame(raw) {
  return Buffer.concat([
    Buffer.from([0x45, 0x5a, 4, 0]),
    uvarBytes(raw.length),
    uvarBytes(1),
    uvarBytes(raw.length),
    Buffer.from([1]),
    raw,
  ]);
}

function buildPsld(entries) {
  const payload = Buffer.concat(entries.map((entry) => entry.data));
  const parts = [Buffer.from([0x50, 0x53, 0x4c, 0x44, 1, 0, 0, 0]), uvarBytes(entries.length), uvarBytes(payload.length)];
  for (const entry of entries) {
    const pathBytes = Buffer.from(entry.path, 'utf8');
    const crc = Buffer.alloc(4);
    crc.writeUInt32LE(crc32(entry.data), 0);
    parts.push(
      Buffer.from([1]),
      uvarBytes(pathBytes.length),
      uvarBytes(0o644),
      uvarBytes(0),
      uvarBytes(0),
      uvarBytes(entry.data.length),
      crc,
      pathBytes,
    );
  }
  parts.push(payload);
  return Buffer.concat(parts);
}

function wrapV3EzStored(raw, name, solid) {
  const ez = ezStoredFrame(raw);
  const fixed = Buffer.alloc(74);
  fixed.write('PPR2', 0, 'latin1');
  fixed[4] = 3;
  fixed[5] = 0x40 | (solid ? 1 : 0);
  fixed.writeBigUInt64LE(BigInt(raw.length), 6);
  crypto.createHash('sha256').update(raw).digest().copy(fixed, 14);
  fixed.writeUInt32LE(crc32(raw), 46);
  fixed.writeBigUInt64LE(BigInt(raw.length), 50);
  fixed.writeBigUInt64LE(0n, 58);
  fixed.writeBigUInt64LE(BigInt(ez.length), 66);
  const nameBytes = Buffer.from(name, 'utf8');
  const crcInput = Buffer.concat([fixed, Buffer.from([nameBytes.length]), nameBytes]);
  const headerCrc = Buffer.alloc(4);
  headerCrc.writeUInt32LE(crc32(crcInput), 0);
  return Buffer.concat([fixed, headerCrc, Buffer.from([nameBytes.length]), nameBytes, ez]);
}

async function archivePartBytes(parts) {
  return Buffer.from(await new Blob(parts).arrayBuffer());
}

async function testBrowserCreatedArchives(mod) {
  const singleText = Buffer.from('browser created archive\n'.repeat(90), 'utf8');
  const single = await createInBrowser(mod, [
    { name: 'browser-note.txt', data: singleText, lastModified: 1700000000000 },
  ]);
  assert.equal(single.solid, false, 'browser single archive should not be solid');
  assert.equal(single.encrypted, false, 'browser single archive should be unencrypted');
  assert.equal(Buffer.from(single.archive.subarray(0, 4)).toString('latin1'), 'PPR2', 'browser single archive magic mismatch');
  await expectSingle(mod, single.archive, singleText, 'browser-note.txt', 'browser created');
  const singleArchivePath = path.join(tmp, 'browser-created-single.pipr');
  fs.writeFileSync(singleArchivePath, single.archive);
  expectNativeFile(singleArchivePath, singleText, 'browser-created-single');

  const inputRoot = path.join(tmp, 'browser-input');
  const folderFiles = [
    ['browser-folder/notes.txt', Buffer.from('alpha browser reply\n'.repeat(80), 'utf8')],
    ['browser-folder/sub/details.json', Buffer.from('{"answer":42,"repeat":[1,1,1,1]}\n'.repeat(30), 'utf8')],
    ['browser-folder/sub/copy.txt', Buffer.from('alpha browser reply\n'.repeat(80), 'utf8')],
  ];
  for (const [rel, bytes] of folderFiles) writeFileRel(inputRoot, rel, bytes);
  const solidCreated = await createInBrowser(mod, folderFiles.map(([rel, bytes], index) => ({
    path: rel,
    data: bytes,
    lastModified: 1700000000000 + index * 1000,
  })));
  assert.equal(solidCreated.solid, true, 'browser folder archive should be solid');
  assert.equal(solidCreated.suggestedName, 'browser-folder.pipr', 'browser folder archive name mismatch');
  assert.equal(solidCreated.inputSize, folderFiles.reduce((sum, [, bytes]) => sum + bytes.length, 0), 'browser folder input size mismatch');
  await expectSolid(mod, solidCreated.archive, inputRoot, 'browser created multi file');
  const solidArchivePath = path.join(tmp, 'browser-created-solid.pipr');
  fs.writeFileSync(solidArchivePath, solidCreated.archive);
  expectNativeTree(solidArchivePath, inputRoot, 'browser-created-solid');

  const encryptedPassword = 'browser reply password';
  const encryptedCreated = await createInBrowser(mod, folderFiles.map(([rel, bytes], index) => ({
    path: rel,
    data: bytes,
    lastModified: 1700000000000 + index * 1000,
  })), encryptedPassword);
  assert.equal(encryptedCreated.encrypted, true, 'browser encrypted archive flag mismatch');
  assert.equal(Buffer.from(encryptedCreated.archive.subarray(0, 4)).toString('latin1'), 'PPRX', 'browser encrypted archive magic mismatch');
  const decryptedBrowserCreated = await decryptPprx(mod, Buffer.from(encryptedCreated.archive), encryptedPassword);
  await expectSolid(mod, decryptedBrowserCreated, inputRoot, 'browser created encrypted multi file');
  const encryptedArchivePath = path.join(tmp, 'browser-created-encrypted.pipr');
  fs.writeFileSync(encryptedArchivePath, encryptedCreated.archive);
  expectNativeTree(encryptedArchivePath, inputRoot, 'browser-created-encrypted', encryptedPassword);

  const largeTargetBytes = 1592864;
  const largeFirst = Buffer.alloc(Math.floor(largeTargetBytes / 2));
  const largeSecond = Buffer.alloc(largeTargetBytes - largeFirst.length);
  for (let i = 0; i < largeFirst.length; i += 1) largeFirst[i] = 97 + ((i + Math.floor(i / 53)) % 26);
  for (let i = 0; i < largeSecond.length; i += 1) largeSecond[i] = 65 + ((i * 3 + Math.floor(i / 29)) % 26);
  assert.equal(largeFirst.length + largeSecond.length, largeTargetBytes, 'large regression input size mismatch');
  const largeRoot = path.join(tmp, 'browser-large-input');
  const largeFiles = [
    ['large-reply/first.txt', largeFirst],
    ['large-reply/second.txt', largeSecond],
  ];
  for (const [rel, bytes] of largeFiles) writeFileRel(largeRoot, rel, bytes);
  const largeMod = await createPiprDecoder();
  let compressionHeapBytes = 0;
  const largePassword = 'large browser reply password';
  const largeStreamCodec = createStreamingCodec(largeMod);
  const measuredStreamCodec = {
    ...largeStreamCodec,
    async compressFastBlock(bytes) {
      const compressed = await largeStreamCodec.compressFastBlock(bytes);
      compressionHeapBytes = Math.max(compressionHeapBytes, largeMod.HEAPU8.byteLength);
      return compressed;
    },
  };
  const largeCreated = await createPiprArchive(largeFiles.map(([rel, bytes], index) => ({
    path: rel,
    data: bytes,
    lastModified: 1700000000000 + index * 1000,
  })), {
    password: largePassword,
    forceStream: true,
    compressFast: (bytes) => compressFastBytes(largeMod, bytes),
    streamCodec: measuredStreamCodec,
    deriveKey: (passwordValue, salt) => deriveKey(largeMod, passwordValue, {
      salt,
      logN: 17,
      r: 8,
      p: 1,
    }),
  });
  assert.equal(largeCreated.streamed, true, 'encrypted browser archive should use streaming compression');
  assert.ok(compressionHeapBytes <= 40 * 1024 * 1024, `browser compression heap grew to ${compressionHeapBytes}`);
  const largeCreatedArchive = await archivePartBytes(largeCreated.archiveParts);
  assert.equal(largeCreatedArchive.length, largeCreated.archiveSize, 'large encrypted archive size metadata mismatch');
  const decryptedLarge = await decryptPprx(largeMod, largeCreatedArchive, largePassword);
  await expectSolid(mod, decryptedLarge, largeRoot, 'browser created large encrypted multi file');
  const largeArchivePath = path.join(tmp, 'browser-created-large-encrypted.pipr');
  fs.writeFileSync(largeArchivePath, largeCreatedArchive);
  expectNativeTree(largeArchivePath, largeRoot, 'browser-created-large-encrypted', largePassword);
  await expectStreamedSolidDecode(mod, largeCreatedArchive, largeRoot, 'browser large encrypted archive', largePassword);
  const legacyV1 = await encryptPprxV1Legacy(mod, solidCreated.archive, encryptedPassword);
  const legacyV1Path = path.join(tmp, 'browser-created-legacy-v1.pipr');
  fs.writeFileSync(legacyV1Path, legacyV1);
  expectNativeTree(legacyV1Path, inputRoot, 'legacy-v1-browser-fixture', encryptedPassword);
  const legacyV1Plain = await decryptPprx(mod, legacyV1, encryptedPassword);
  await expectSolid(mod, legacyV1Plain, inputRoot, 'legacy v1 decrypt');
  note('legacy PPRX v1 remains cross compatible');

  note('large encrypted browser created archive stays in low memory');

  const alternating = Buffer.alloc(1500000);
  for (let i = 0; i < alternating.length; i += 1) alternating[i] = i & 1;
  const alternatingCreated = await createInBrowser(mod, [
    { name: 'alternating.bin', data: alternating, lastModified: 1700000000000 },
  ]);
  await expectSingle(mod, alternatingCreated.archive, alternating, 'alternating.bin', 'browser created alternating');
  const alternatingArchivePath = path.join(tmp, 'browser-created-alternating.pipr');
  fs.writeFileSync(alternatingArchivePath, alternatingCreated.archive);
  expectNativeFile(alternatingArchivePath, alternating, 'browser-created-alternating');

  const repetitiveUnit = Buffer.from('large repeatable browser send payload\n', 'utf8');
  const repetitive = Buffer.alloc(5 * 1024 * 1024);
  for (let offset = 0; offset < repetitive.length; offset += repetitiveUnit.length) {
    repetitiveUnit.copy(repetitive, offset, 0, Math.min(repetitiveUnit.length, repetitive.length - offset));
  }
  const repetitiveCreated = await createInBrowser(mod, [
    { name: 'repetitive.bin', data: repetitive, lastModified: 1700000000000 },
  ]);
  assert.ok(repetitiveCreated.archive.length < 100 * 1024, `large repetitive browser archive expanded to ${repetitiveCreated.archive.length}`);
  await expectSingle(mod, repetitiveCreated.archive, repetitive, 'repetitive.bin', 'browser created large repetitive');
  const repetitiveArchivePath = path.join(tmp, 'browser-created-repetitive.pipr');
  fs.writeFileSync(repetitiveArchivePath, repetitiveCreated.archive);
  expectNativeFile(repetitiveArchivePath, repetitive, 'browser-created-repetitive');

  const uniform = Buffer.alloc(24 * 1024 * 1024);
  const uniformCreated = await createInBrowser(mod, [
    { name: 'uniform.bin', data: uniform, lastModified: 1700000000000 },
  ]);
  assert.ok(uniformCreated.archive.length < 64 * 1024, `large uniform browser archive expanded to ${uniformCreated.archive.length}`);
  await expectSingle(mod, uniformCreated.archive, uniform, 'uniform.bin', 'browser created large uniform');
  const uniformArchivePath = path.join(tmp, 'browser-created-uniform.pipr');
  fs.writeFileSync(uniformArchivePath, uniformCreated.archive);
  expectNativeFile(uniformArchivePath, uniform, 'browser-created-uniform');

  const storedStreamInput = crypto.randomBytes(3 * 1024 * 1024 + 123);
  const storedStreamCreated = await createInBrowser(mod, [
    { name: 'stored-stream.bin', data: storedStreamInput, lastModified: 1700000000000 },
  ], '', { forceStream: true });
  assert.equal(storedStreamCreated.streamed, true, 'forced browser archive did not use streaming creation');
  const storedStreamArchive = await archivePartBytes(storedStreamCreated.archiveParts);
  assert.equal(storedStreamArchive.length, storedStreamCreated.archiveSize, 'streaming archive size metadata mismatch');
  await expectSingle(mod, storedStreamArchive, storedStreamInput, 'stored-stream.bin', 'browser streamed stored blocks');
  const storedStreamPath = path.join(tmp, 'browser-streamed-stored.pipr');
  fs.writeFileSync(storedStreamPath, storedStreamArchive);
  expectNativeFile(storedStreamPath, storedStreamInput, 'browser-streamed-stored');

  const parallelStreamCreated = await createInBrowser(mod, [
    { name: 'stored-stream.bin', data: storedStreamInput, lastModified: 1700000000000 },
  ], '', {
    forceStream: true,
    blockEncoderFactory: async () => {
      const workerMod = await createPiprDecoder();
      const workerCodec = createStreamingCodec(workerMod);
      return {
        encode: (bytes) => workerCodec.compressFastBlock(bytes),
        terminate: () => {},
      };
    },
  });
  const parallelStreamArchive = await archivePartBytes(parallelStreamCreated.archiveParts);
  assert.ok(parallelStreamArchive.equals(storedStreamArchive), 'parallel block scheduling changed streaming archive bytes');
  note('parallel streaming block scheduling preserves exact archive bytes');

  const streamSolidInput = path.join(tmp, 'browser-stream-solid-input');
  const streamSolidFiles = [
    ['stream-solid/a.bin', Buffer.alloc(1500000, 'a')],
    ['stream-solid/sub/b.bin', Buffer.alloc(1700000, 'b')],
    ['stream-solid/c.bin', Buffer.alloc(900000, 'c')],
  ];
  for (const [rel, bytes] of streamSolidFiles) writeFileRel(streamSolidInput, rel, bytes);
  const streamSolidCreated = await createInBrowser(mod, streamSolidFiles.map(([rel, bytes], index) => ({
    path: rel,
    data: bytes,
    lastModified: 1700000000000 + index * 1000,
  })), '', { forceStream: true });
  assert.equal(streamSolidCreated.streamed, true, 'forced solid browser archive did not use streaming creation');
  const streamSolidArchive = await archivePartBytes(streamSolidCreated.archiveParts);
  assert.equal(streamSolidArchive.length, streamSolidCreated.archiveSize, 'solid streaming archive size metadata mismatch');
  await expectSolid(mod, streamSolidArchive, streamSolidInput, 'browser streamed multi file');
  const streamSolidPath = path.join(tmp, 'browser-streamed-solid.pipr');
  fs.writeFileSync(streamSolidPath, streamSolidArchive);
  expectNativeTree(streamSolidPath, streamSolidInput, 'browser-streamed-solid');
  await expectStreamedSolidDecode(mod, streamSolidArchive, streamSolidInput, 'browser streamed solid archive');
  note('streaming browser creation crosses block and file boundaries');

  const tamperPassword = 'stream tamper password';
  const tamperCreated = await createInBrowser(mod, [
    { name: 'tamper-stream.bin', data: storedStreamInput, lastModified: 1700000000000 },
  ], tamperPassword, { forceStream: true });
  const tamperArchive = await archivePartBytes(tamperCreated.archiveParts);
  const chunkStride = 2 * 1024 * 1024 + 16;
  assert.ok(tamperArchive.length > 48 + chunkStride + 16, 'tamper fixture must have two encrypted chunks');
  const firstChunk = tamperArchive.subarray(48, 48 + chunkStride);
  const secondChunk = tamperArchive.subarray(48 + chunkStride);
  const reordered = Buffer.concat([tamperArchive.subarray(0, 48), secondChunk, firstChunk]);
  const duplicated = Buffer.concat([tamperArchive.subarray(0, 48), firstChunk, firstChunk.subarray(0, secondChunk.length)]);
  const flippedAad = Buffer.from(tamperArchive);
  flippedAad[28] ^= 1;
  const truncated = tamperArchive.subarray(0, tamperArchive.length - 1);
  const rejectsDecode = async (bytes, password, code, labelText) => {
    await assert.rejects(
      () => decodeArchiveInput(mod, new Blob([bytes]), password, 0),
      (error) => error && error.code === code,
      labelText,
    );
  };
  await rejectsDecode(truncated, tamperPassword, 'invalid-container', 'truncated final encrypted chunk was accepted');
  await rejectsDecode(reordered, tamperPassword, 'wrong-password', 'reordered encrypted chunks were accepted');
  await rejectsDecode(duplicated, tamperPassword, 'wrong-password', 'duplicated encrypted chunks were accepted');
  await rejectsDecode(flippedAad, tamperPassword, 'wrong-password', 'flipped encrypted header/AAD was accepted');
  await rejectsDecode(tamperArchive, 'wrong password', 'wrong-password', 'wrong encrypted stream password was accepted');
  note('PPRX v2 truncation reorder duplication AAD and password tamper rejection');

  assert.ok(recipientNote(false).includes('https://alx8g.github.io/pipr/'), 'recipient note missing extractor link');
  assert.ok(recipientNote(true).includes('password I sent separately'), 'encrypted recipient note missing password guidance');
  note('browser created archive recipient note');
}

  for (const [tag, hostile] of [
    ['backslash', 'a\\b.txt'],
    ['unc', '\\\\server\\share'],
    ['drive-root', 'C:'],
    ['drive-relative', 'C:x'],
    ['drive-path', 'C:/x'],
    ['less-than', 'x/a<b'],
    ['greater-than', 'x/a>b'],
    ['quote', 'x/a"b'],
    ['colon', 'x/a:b'],
    ['question', 'x/a?b'],
    ['star', 'x/a*b'],
    ['pipe', 'x/a|b'],
    ['windows-device-con', 'CON'],
    ['windows-device-aux', 'x/AUX.txt'],
    ['windows-device-com1', 'x/COM1'],
    ['windows-device-lpt9', 'x/lpt9.txt'],
    ['control', 'a\x01b.txt'],
    ['delete', 'a\x7fb.txt'],
    ['trailing-dot', 'name.'],
    ['trailing-space', 'name '],
  ]) {
    const hostileArchive = archiveWithStoredName(fs.readFileSync(fastArchive), Buffer.from(hostile, 'utf8'));
    const hostileDecode = await decodePlain(mod, hostileArchive, `hostile stored name ${tag}`);
    assert.equal(hostileDecode.ok, 0, `hostile stored name decoded: ${tag}`);
    assert.match(hostileDecode.error, /unsafe|invalid|rejected/i, `hostile stored name error missing for ${tag}`);
  }
  note('WASM rejects hostile PPR2 stored names');

  const positivePsld = buildPsld([
    { path: 'a', data: Buffer.from('x') },
    { path: 'sub/b', data: Buffer.from('y') },
  ]);
  const positiveSolid = await decodePlain(mod, wrapV3EzStored(positivePsld, 'fixture', true), 'hand-built positive solid archive');
  assert.equal(positiveSolid.ok, 1, `hand-built positive solid archive failed: ${positiveSolid.error}`);
  assert.equal(positiveSolid.meta.solid, true, 'hand-built positive solid archive metadata mismatch');
  assert.deepEqual(positiveSolid.meta.entries.map((entry) => entry.path), ['a', 'sub/b']);
  assert.equal(positiveSolid.data.toString('utf8'), 'xy');
  for (const [tag, entries] of [
    ['case-collision', [
      { path: 'same/Foo.txt', data: Buffer.from('x') },
      { path: 'same/foo.txt', data: Buffer.from('y') },
    ]],
    ['case-insensitive-file-blocks-descendant', [
      { path: 'Foo', data: Buffer.from('x') },
      { path: 'foo/bar', data: Buffer.from('y') },
    ]],
    ['windows-unc', [{ path: '\\\\server\\share', data: Buffer.from('x') }]],
    ['windows-device', [{ path: 'x/COM1', data: Buffer.from('x') }]],
    ['windows-punctuation', [{ path: 'x/a?b', data: Buffer.from('x') }]],
  ]) {
    const hostileSolid = await decodePlain(mod, wrapV3EzStored(buildPsld(entries), 'fixture', true), `hostile solid ${tag}`);
    assert.equal(hostileSolid.ok, 0, `hostile solid archive decoded in WASM: ${tag}`);
    assert.match(hostileSolid.error, /case-colliding|archive path|conflicts with descendant|unsafe|rejected/i, `hostile solid error missing for ${tag}`);
  }
  note('WASM solid manifest path validation matches native');

  const corrupted = Buffer.from(fs.readFileSync(fastArchive));
  corrupted[100] ^= 0x40;
  const bad = await decodePlain(mod, corrupted, 'corrupted archive');
  assert.equal(bad.ok, 0, 'corrupted archive unexpectedly decoded');
  assert.ok(bad.error.length > 0, 'corrupted archive did not produce an error string');
  note(`corrupted archive failed cleanly (${bad.error})`);

  const invalid = Buffer.from(fs.readFileSync(fastArchive));
  invalid[0] ^= 1;
  const invalidResult = await decodePlain(mod, invalid, 'invalid archive');
  assert.equal(invalidResult.ok, 0, 'invalid magic unexpectedly decoded');
  assert.ok(invalidResult.error.length > 0, 'invalid magic did not produce an error string');
  note(`invalid archive failed cleanly (${invalidResult.error})`);

  const oversizedHeader = Buffer.from(fs.readFileSync(fastArchive));
  oversizedHeader.writeBigUInt64LE(BigInt(256 * 1024 * 1024 + 1), 6);
  oversizedHeader.writeBigUInt64LE(BigInt(256 * 1024 * 1024 + 1), 50);
  const variableHeaderLength = (oversizedHeader[5] & 0x40) !== 0 ? 1 + oversizedHeader[78] : 0;
  const headerCrcInput = Buffer.concat([
    oversizedHeader.subarray(0, 74),
    oversizedHeader.subarray(78, 78 + variableHeaderLength),
  ]);
  oversizedHeader.writeUInt32LE(crc32(headerCrcInput), 74);
  const oversizedDecode = await decodePlain(mod, oversizedHeader, 'oversized browser resource header');
  assert.equal(oversizedDecode.ok, 0, 'oversized archive header unexpectedly decoded');
  assert.match(oversizedDecode.error, /browser decoder resource limits/i);
  note('oversized archive header rejected before backend allocation');

  console.log(`\n${passed} checks passed`);
}

main().catch((err) => {
  console.error(err?.stack || err);
  process.exitCode = 1;
});
