#!/usr/bin/env node
import { execFileSync, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import createPiprDecoder from './pipr_decoder.js';

const repo = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const pipr = path.join(repo, 'pipr');
const iterations = Number(process.argv[2] || 200);
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'pipr-raster-fuzz-'));
const mod = await createPiprDecoder();

function readCString(ptr) {
  if (!ptr) return '';
  const bytes = [];
  for (let p = ptr; mod.HEAPU8[p] !== 0; ++p) bytes.push(mod.HEAPU8[p]);
  return Buffer.from(bytes).toString('utf8');
}

function decodeWasm(archive) {
  const ptr = mod._malloc(archive.length);
  mod.HEAPU8.set(archive, ptr);
  const ok = mod._pipr_wasm_decode(ptr, archive.length);
  const error = readCString(mod._pipr_wasm_last_error_ptr());
  mod._free(ptr);
  mod._pipr_wasm_free_result();
  return { ok, error };
}

function makeInput(root) {
  fs.rmSync(root, { recursive: true, force: true });
  fs.mkdirSync(path.join(root, 'sub'), { recursive: true });
  fs.copyFileSync(path.join(repo, 'README.md'), path.join(root, 'a.md'));
  fs.copyFileSync(path.join(repo, 'Makefile'), path.join(root, 'sub/Makefile'));
  fs.writeFileSync(path.join(root, 'sub/x.txt'), Buffer.alloc(10000, 'x'));
}

for (let i = 1; i <= iterations; ++i) {
  const input = path.join(tmp, `case-${i}`, 'auto-raster-folder');
  const archivePath = path.join(tmp, `case-${i}.pipr`);
  makeInput(input);
  execFileSync(pipr, ['c', '-q', '-f', '--mode', 'auto', input, archivePath]);
  const archive = fs.readFileSync(archivePath);
  const wasm = decodeWasm(archive);
  fs.rmSync(path.dirname(input), { recursive: true, force: true });
  if (wasm.ok !== 1) {
    const kept = path.join(tmp, `failing-${i}.pipr`);
    fs.copyFileSync(archivePath, kept);
    const nativeOut = path.join(tmp, `native-${i}`);
    fs.mkdirSync(nativeOut, { recursive: true });
    const native = spawnSync(pipr, ['d', '-q', '-f', archivePath, path.join(nativeOut, 'out')], { encoding: 'utf8' });
    console.error(`wasm failure iteration ${i}: ${wasm.error}`);
    console.error(`native status ${native.status}: ${native.stderr.trim()}`);
    console.error(`failing archive path ${kept}`);
    console.error(`failing archive base64: ${archive.toString('base64')}`);
    process.exit(1);
  }
  fs.rmSync(archivePath, { force: true });
  if (i % 50 === 0) console.log(`ok ${i} raster archives decoded`);
}
console.log(`${iterations} raster archives decoded in WASM`);
