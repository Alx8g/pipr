//! PIPRPARC version-1 independent-chunk container.
//!
//! This module implements the outer parallel container specified in
//! `CHUNKSPEC_RESULTS.md`.  It deliberately reuses the canonical fixed-point
//! codec unchanged for every arithmetic chunk: each chunk is a fresh cold-start
//! model instance and there is no cross-chunk compressor state.  The nested
//! canonical model metadata is generated and registry-validated by the CLI;
//! this module treats those bytes as opaque model identity while enforcing all
//! outer-container framing, length, representation, checksum, and offset rules.

use crate::fixed::{
    adaptive_decode_stream_with_feature_options_and_window,
    adaptive_encode_stream_with_feature_options_and_window, FixedFeatureOptions,
};
use crate::{e8e9, preproc};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::thread;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

pub const PARC_MAGIC: &[u8; 8] = b"PIPRPARC";
pub const PARC_VERSION: u8 = 1;
pub const PARC_END_MARKER: &[u8; 8] = b"PIPREND1";
pub const PARC_FIXED_HEADER_LEN: usize = 36;
pub const PARC_TABLE_ENTRY_LEN: usize = 24;

pub const CHUNK_CLASS_IRREGULAR: u8 = 0x00;
pub const CHUNK_CLASS_FIXED: u8 = 0x01;
pub const CHUNK_CLASS_BALANCED: u8 = 0x02;
pub const CHUNK_CLASS_THROUGHPUT: u8 = 0x03;

pub const REP_RAW: u8 = 0x00;
pub const REP_STORE: u8 = 0x01;
pub const REP_E8E9_CHUNK: u8 = 0x02;
pub const REP_PP41_IDENT512_CHUNK: u8 = 0x03;

/// Local implementation resource limits.  They are deliberately far above the
/// intended 1-16 MiB operating chunks but prevent a malicious table from making
/// the decoder allocate unbounded memory before CRC validation.
const MAX_TABLE_BYTES: u64 = 256 * 1024 * 1024;
const MAX_CHUNK_BUFFER_BYTES: usize = 512 * 1024 * 1024;
const DEFAULT_WORKER_MEMORY_BYTES: u64 = 250 * 1024 * 1024;
const BALANCED_CHUNK_FLOOR: u64 = 4 * 1024 * 1024;
const THROUGHPUT_CHUNK_FLOOR: u64 = 1024 * 1024;

// ---------------------------------------------------------------------------
// CRC32C (reflected Castagnoli)

const CRC32C_POLY: u32 = 0x82f6_3b78;

const fn make_crc32c_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut bit = 0;
        while bit < 8 {
            c = if c & 1 != 0 {
                (c >> 1) ^ CRC32C_POLY
            } else {
                c >> 1
            };
            bit += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
}

static CRC32C_TABLE: [u32; 256] = make_crc32c_table();

#[derive(Clone, Copy, Debug)]
pub struct Crc32C {
    state: u32,
}

impl Crc32C {
    pub fn new() -> Self {
        Self { state: 0xffff_ffff }
    }

    pub fn update(&mut self, bytes: &[u8]) {
        let mut crc = self.state;
        for &byte in bytes {
            let idx = ((crc ^ u32::from(byte)) & 0xff) as usize;
            crc = CRC32C_TABLE[idx] ^ (crc >> 8);
        }
        self.state = crc;
    }

    pub fn finish(self) -> u32 {
        self.state ^ 0xffff_ffff
    }
}

pub fn crc32c(bytes: &[u8]) -> u32 {
    let mut crc = Crc32C::new();
    crc.update(bytes);
    crc.finish()
}

struct CrcCountingWriter<W: Write> {
    inner: W,
    crc: Crc32C,
    len: u64,
}

impl<W: Write> CrcCountingWriter<W> {
    fn new(inner: W) -> Self {
        Self {
            inner,
            crc: Crc32C::new(),
            len: 0,
        }
    }
}

impl<W: Write> Write for CrcCountingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.crc.update(&buf[..n]);
        self.len = self
            .len
            .checked_add(n as u64)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "output length overflow"))?;
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

// ---------------------------------------------------------------------------
// Wire types and strict metadata validation

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Representation {
    Raw,
    Store,
    E8e9Chunk,
    Pp41Ident512Chunk,
}

impl Representation {
    pub fn opcode(self) -> u8 {
        match self {
            Self::Raw => REP_RAW,
            Self::Store => REP_STORE,
            Self::E8e9Chunk => REP_E8E9_CHUNK,
            Self::Pp41Ident512Chunk => REP_PP41_IDENT512_CHUNK,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Raw => "raw",
            Self::Store => "store",
            Self::E8e9Chunk => "e8e9-chunk",
            Self::Pp41Ident512Chunk => "pp41-ident512-chunk",
        }
    }

    fn from_opcode(opcode: u8) -> Result<Self, String> {
        match opcode {
            REP_RAW => Ok(Self::Raw),
            REP_STORE => Ok(Self::Store),
            REP_E8E9_CHUNK => Ok(Self::E8e9Chunk),
            REP_PP41_IDENT512_CHUNK => Ok(Self::Pp41Ident512Chunk),
            _ => Err(format!(
                "unknown chunk representation opcode 0x{opcode:02x}"
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkEntry {
    pub uncompressed_len: u32,
    pub coded_len: u32,
    pub compressed_len: u32,
    pub crc32c_plaintext: u32,
    pub crc32c_compressed: u32,
    pub representation: Representation,
}

impl ChunkEntry {
    fn parse(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() != PARC_TABLE_ENTRY_LEN {
            return Err("internal chunk table entry length error".into());
        }
        let uncompressed_len = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let coded_len = u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        let compressed_len = u32::from_be_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let crc32c_plaintext = u32::from_be_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        let crc32c_compressed = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let representation = Representation::from_opcode(bytes[20])?;
        if bytes[21] != 0 {
            return Err(format!(
                "nonzero representation flags 0x{:02x} in chunk table entry",
                bytes[21]
            ));
        }
        if bytes[22] != 0 || bytes[23] != 0 {
            return Err("nonzero reserved bytes in chunk table entry".into());
        }
        Ok(Self {
            uncompressed_len,
            coded_len,
            compressed_len,
            crc32c_plaintext,
            crc32c_compressed,
            representation,
        })
    }

    fn write_into(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.uncompressed_len.to_be_bytes());
        out.extend_from_slice(&self.coded_len.to_be_bytes());
        out.extend_from_slice(&self.compressed_len.to_be_bytes());
        out.extend_from_slice(&self.crc32c_plaintext.to_be_bytes());
        out.extend_from_slice(&self.crc32c_compressed.to_be_bytes());
        out.push(self.representation.opcode());
        out.push(0);
        out.extend_from_slice(&[0, 0]);
    }
}

#[derive(Clone, Debug)]
pub struct ParcMetadata {
    pub size_class: u8,
    pub total_uncompressed_len: u64,
    pub nominal_chunk_len: u32,
    pub model_meta: Vec<u8>,
    pub entries: Vec<ChunkEntry>,
    pub header_len: u64,
    pub compressed_offsets: Vec<u64>,
    pub plaintext_offsets: Vec<u64>,
    pub end_marker_offset: u64,
    pub container_len: u64,
}

impl ParcMetadata {
    pub fn chunk_count(&self) -> usize {
        self.entries.len()
    }
}

fn read_exact_at_position(
    file: &mut File,
    offset: u64,
    buf: &mut [u8],
    what: &str,
) -> Result<(), String> {
    file.seek(SeekFrom::Start(offset))
        .map_err(|e| format!("cannot seek to {what} at byte {offset}: {e}"))?;
    file.read_exact(buf)
        .map_err(|e| format!("cannot read {what} at byte {offset}: {e}"))
}

/// Parse and strictly validate the complete outer structure of a PIPRPARC v1
/// container.  This includes table CRC, all length arithmetic, representation
/// length relations, end-marker placement, and exact end-of-file.  It does not
/// decode payloads and does not interpret the nested canonical model metadata.
pub fn parse_container_metadata(path: &Path) -> Result<ParcMetadata, String> {
    let file_len = fs::metadata(path)
        .map_err(|e| format!("cannot stat PIPRPARC input {}: {e}", path.display()))?
        .len();
    let mut file = File::open(path)
        .map_err(|e| format!("cannot open PIPRPARC input {}: {e}", path.display()))?;
    let mut fixed = [0u8; PARC_FIXED_HEADER_LEN];
    file.read_exact(&mut fixed)
        .map_err(|e| format!("truncated PIPRPARC fixed header in {}: {e}", path.display()))?;
    if &fixed[..8] != PARC_MAGIC {
        return Err("input does not start with the PIPRPARC magic".into());
    }
    if fixed[8] != PARC_VERSION {
        return Err(format!("unsupported PIPRPARC version {}", fixed[8]));
    }
    if fixed[9] != 0 {
        return Err(format!("nonzero PIPRPARC flags byte 0x{:02x}", fixed[9]));
    }
    let size_class = fixed[10];
    if size_class > CHUNK_CLASS_THROUGHPUT {
        return Err(format!(
            "reserved PIPRPARC chunk_size_class 0x{size_class:02x}"
        ));
    }
    if fixed[11] != 0 {
        return Err(format!(
            "unsupported PIPRPARC context_mode 0x{:02x}; v1 permits only independent cold-start chunks",
            fixed[11]
        ));
    }
    let header_len = u32::from_be_bytes([fixed[12], fixed[13], fixed[14], fixed[15]]) as u64;
    let total_uncompressed_len = u64::from_be_bytes([
        fixed[16], fixed[17], fixed[18], fixed[19], fixed[20], fixed[21], fixed[22], fixed[23],
    ]);
    let nominal_chunk_len = u32::from_be_bytes([fixed[24], fixed[25], fixed[26], fixed[27]]);
    let chunk_count = u32::from_be_bytes([fixed[28], fixed[29], fixed[30], fixed[31]]) as usize;
    let model_meta_len = u16::from_be_bytes([fixed[32], fixed[33]]) as usize;
    if fixed[34] != 0 || fixed[35] != 0 {
        return Err("nonzero reserved bytes in PIPRPARC fixed header".into());
    }
    if model_meta_len < 16 {
        return Err(format!(
            "PIPRPARC nested model metadata too short: {model_meta_len} bytes"
        ));
    }
    let table_bytes = (chunk_count as u64)
        .checked_mul(PARC_TABLE_ENTRY_LEN as u64)
        .ok_or_else(|| "PIPRPARC chunk table byte count overflow".to_string())?;
    if table_bytes > MAX_TABLE_BYTES {
        return Err(format!(
            "PIPRPARC chunk table is {table_bytes} bytes, exceeding the local {}-byte resource limit",
            MAX_TABLE_BYTES
        ));
    }
    let expected_header_len = (PARC_FIXED_HEADER_LEN as u64)
        .checked_add(model_meta_len as u64)
        .and_then(|x| x.checked_add(table_bytes))
        .and_then(|x| x.checked_add(4))
        .ok_or_else(|| "PIPRPARC header length arithmetic overflow".to_string())?;
    if header_len != expected_header_len {
        return Err(format!(
            "PIPRPARC header_len mismatch: header says {header_len}, exact formula requires {expected_header_len}"
        ));
    }
    if file_len < header_len {
        return Err(format!(
            "truncated PIPRPARC header/table: file has {file_len} bytes, header requires {header_len}"
        ));
    }

    let mut model_meta = vec![0u8; model_meta_len];
    read_exact_at_position(
        &mut file,
        PARC_FIXED_HEADER_LEN as u64,
        &mut model_meta,
        "PIPRPARC model metadata",
    )?;
    let table_start = PARC_FIXED_HEADER_LEN as u64 + model_meta_len as u64;
    let mut table = vec![0u8; table_bytes as usize];
    read_exact_at_position(&mut file, table_start, &mut table, "PIPRPARC chunk table")?;
    let mut crc_bytes = [0u8; 4];
    read_exact_at_position(
        &mut file,
        table_start + table_bytes,
        &mut crc_bytes,
        "PIPRPARC table CRC",
    )?;
    let stored_table_crc = u32::from_be_bytes(crc_bytes);
    let actual_table_crc = crc32c(&table);
    if stored_table_crc != actual_table_crc {
        return Err(format!(
            "PIPRPARC chunk table CRC mismatch: stored 0x{stored_table_crc:08x}, computed 0x{actual_table_crc:08x}"
        ));
    }

    let mut entries = Vec::with_capacity(chunk_count);
    for index in 0..chunk_count {
        let start = index * PARC_TABLE_ENTRY_LEN;
        entries.push(
            ChunkEntry::parse(&table[start..start + PARC_TABLE_ENTRY_LEN])
                .map_err(|e| format!("PIPRPARC chunk table entry {index}: {e}"))?,
        );
    }

    if chunk_count == 0 {
        if total_uncompressed_len != 0 {
            return Err("PIPRPARC has zero chunks but nonzero total plaintext length".into());
        }
        if nominal_chunk_len != 0 {
            return Err("PIPRPARC empty input has nonzero nominal chunk length".into());
        }
        if size_class != CHUNK_CLASS_IRREGULAR {
            return Err("PIPRPARC empty input must use explicit/irregular chunk class 0".into());
        }
    } else {
        if total_uncompressed_len == 0 {
            return Err("PIPRPARC has chunks but zero total plaintext length".into());
        }
        if size_class == CHUNK_CLASS_IRREGULAR {
            if nominal_chunk_len != 0 {
                return Err(
                    "PIPRPARC irregular chunk class must have nominal chunk length zero".into(),
                );
            }
        } else {
            if nominal_chunk_len == 0 {
                return Err("PIPRPARC uniform chunk class has zero nominal chunk length".into());
            }
            let nominal = nominal_chunk_len as u64;
            let expected_count = total_uncompressed_len.div_ceil(nominal);
            if expected_count != chunk_count as u64 {
                return Err(format!(
                    "PIPRPARC uniform chunk count mismatch: ceil({total_uncompressed_len}/{nominal})={expected_count}, table has {chunk_count}"
                ));
            }
            for (index, entry) in entries.iter().enumerate() {
                let expected = if index + 1 == chunk_count {
                    total_uncompressed_len - nominal * (chunk_count as u64 - 1)
                } else {
                    nominal
                };
                if entry.uncompressed_len as u64 != expected {
                    return Err(format!(
                        "PIPRPARC uniform chunk length mismatch at index {index}: table {}, expected {expected}",
                        entry.uncompressed_len
                    ));
                }
            }
        }
    }

    let mut compressed_offsets = Vec::with_capacity(chunk_count);
    let mut plaintext_offsets = Vec::with_capacity(chunk_count);
    let mut compressed_cursor = header_len;
    let mut plaintext_total = 0u64;
    for (index, entry) in entries.iter().enumerate() {
        if entry.uncompressed_len == 0 {
            return Err(format!("PIPRPARC chunk {index} has zero plaintext length"));
        }
        if entry.coded_len == 0 {
            return Err(format!("PIPRPARC chunk {index} has zero coded length"));
        }
        if entry.compressed_len == 0 {
            return Err(format!("PIPRPARC chunk {index} has zero compressed length"));
        }
        match entry.representation {
            Representation::Raw | Representation::E8e9Chunk => {
                if entry.coded_len != entry.uncompressed_len {
                    return Err(format!(
                        "PIPRPARC chunk {index} representation {} requires coded_len == uncompressed_len ({} != {})",
                        entry.representation.label(), entry.coded_len, entry.uncompressed_len
                    ));
                }
            }
            Representation::Store => {
                if entry.coded_len != entry.uncompressed_len
                    || entry.compressed_len != entry.uncompressed_len
                {
                    return Err(format!(
                        "PIPRPARC chunk {index} STORE requires coded_len == uncompressed_len == compressed_len"
                    ));
                }
            }
            Representation::Pp41Ident512Chunk => {}
        }
        compressed_offsets.push(compressed_cursor);
        plaintext_offsets.push(plaintext_total);
        compressed_cursor = compressed_cursor
            .checked_add(entry.compressed_len as u64)
            .ok_or_else(|| "PIPRPARC compressed-offset arithmetic overflow".to_string())?;
        plaintext_total = plaintext_total
            .checked_add(entry.uncompressed_len as u64)
            .ok_or_else(|| "PIPRPARC plaintext-offset arithmetic overflow".to_string())?;
    }
    if plaintext_total != total_uncompressed_len {
        return Err(format!(
            "PIPRPARC plaintext length mismatch: table sum {plaintext_total}, header total {total_uncompressed_len}"
        ));
    }
    let end_marker_offset = compressed_cursor;
    let container_len = end_marker_offset
        .checked_add(PARC_END_MARKER.len() as u64)
        .ok_or_else(|| "PIPRPARC end offset arithmetic overflow".to_string())?;
    if file_len < container_len {
        return Err(format!(
            "truncated PIPRPARC payload/end marker: file has {file_len} bytes, exact container size is {container_len}"
        ));
    }
    if file_len > container_len {
        return Err(format!(
            "trailing bytes after PIPRPARC end marker: file has {file_len} bytes, exact container size is {container_len}"
        ));
    }
    let mut end = [0u8; 8];
    read_exact_at_position(
        &mut file,
        end_marker_offset,
        &mut end,
        "PIPRPARC end marker",
    )?;
    if &end != PARC_END_MARKER {
        return Err(format!(
            "misplaced or corrupt PIPRPARC end marker at byte {end_marker_offset}"
        ));
    }

    Ok(ParcMetadata {
        size_class,
        total_uncompressed_len,
        nominal_chunk_len,
        model_meta,
        entries,
        header_len,
        compressed_offsets,
        plaintext_offsets,
        end_marker_offset,
        container_len,
    })
}

// ---------------------------------------------------------------------------
// Temporary-file discipline

struct TempFileGuard {
    path: Option<PathBuf>,
}

impl TempFileGuard {
    fn path(&self) -> &Path {
        self.path
            .as_ref()
            .expect("temporary guard path present before persist")
            .as_path()
    }

    fn byte_len(&self) -> Result<u64, String> {
        fs::metadata(self.path())
            .map(|m| m.len())
            .map_err(|e| format!("cannot stat temporary file {}: {e}", self.path().display()))
    }

    fn persist(mut self, destination: &Path) -> Result<(), String> {
        let source = self
            .path
            .take()
            .expect("temporary guard path present before persist");
        match fs::rename(&source, destination) {
            Ok(()) => Ok(()),
            Err(first) => {
                // Unix rename atomically replaces an existing destination.  Some
                // other platforms do not; removing the stale destination at this
                // point is safe because the complete replacement already exists.
                if destination.exists() {
                    fs::remove_file(destination).map_err(|e| {
                        format!(
                            "cannot replace existing output {} after rename error {first}: {e}",
                            destination.display()
                        )
                    })?;
                    fs::rename(&source, destination).map_err(|e| {
                        format!(
                            "cannot move completed temporary output {} to {}: {e}",
                            source.display(),
                            destination.display()
                        )
                    })?;
                    Ok(())
                } else {
                    Err(format!(
                        "cannot move completed temporary output {} to {}: {first}",
                        source.display(),
                        destination.display()
                    ))
                }
            }
        }
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(path) = self.path.take() {
            let _ = fs::remove_file(path);
        }
    }
}

fn create_temp_file(output_path: &Path, label: &str) -> Result<(File, TempFileGuard), String> {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    for attempt in 0..200u128 {
        let file_name = format!(
            "{}.piprparc-tmp-{}-{}-{}",
            output_path
                .file_name()
                .and_then(|x| x.to_str())
                .unwrap_or("output"),
            label,
            std::process::id(),
            nonce + attempt
        );
        let path = output_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(file_name);
        match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(file) => return Ok((file, TempFileGuard { path: Some(path) })),
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => {
                return Err(format!(
                    "cannot create temporary PIPRPARC file {}: {err}",
                    path.display()
                ))
            }
        }
    }
    Err(format!(
        "cannot allocate a unique temporary PIPRPARC path near {}",
        output_path.display()
    ))
}

// ---------------------------------------------------------------------------
// Runtime worker/memory policy

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CandidatePolicy {
    /// One arithmetic RAW encode plus literal STORE fallback.  This is the
    /// balanced speed-first default because candidate CM work competes with
    /// useful chunk parallelism once workers are saturated.
    RawStore,
    /// Research heuristic filtering before evaluating PP41/E8E9 candidates.
    Filtered,
    /// Ratio-reference exhaustive per-chunk candidate evaluation.
    Exhaustive,
}

impl CandidatePolicy {
    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "raw-store" => Ok(Self::RawStore),
            "filtered" => Ok(Self::Filtered),
            "exhaustive" => Ok(Self::Exhaustive),
            _ => Err("--candidate-policy must be one of raw-store, filtered, or exhaustive".into()),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::RawStore => "raw-store",
            Self::Filtered => "filtered",
            Self::Exhaustive => "exhaustive",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChunkPolicy {
    Fixed,
    Balanced,
    Throughput,
}

impl ChunkPolicy {
    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "fixed" => Ok(Self::Fixed),
            "balanced" => Ok(Self::Balanced),
            "throughput" => Ok(Self::Throughput),
            _ => Err("--chunk-policy must be one of fixed, balanced, or throughput".into()),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Fixed => "fixed",
            Self::Balanced => "balanced",
            Self::Throughput => "throughput",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ParcEncodeOptions {
    pub threads: Option<usize>,
    pub chunk_policy: ChunkPolicy,
    pub chunk_size: Option<u64>,
    pub candidate_policy: CandidatePolicy,
    pub user_reserve_bytes: u64,
    pub worker_memory_bytes: Option<u64>,
    pub memory_budget_bytes: Option<u64>,
}

impl Default for ParcEncodeOptions {
    fn default() -> Self {
        Self {
            threads: None,
            chunk_policy: ChunkPolicy::Balanced,
            chunk_size: None,
            candidate_policy: CandidatePolicy::RawStore,
            user_reserve_bytes: 0,
            worker_memory_bytes: None,
            memory_budget_bytes: None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ParcDecodeOptions {
    pub threads: Option<usize>,
    pub extract_chunk: Option<usize>,
    pub user_reserve_bytes: u64,
    pub worker_memory_bytes: Option<u64>,
    pub memory_budget_bytes: Option<u64>,
}

impl Default for ParcDecodeOptions {
    fn default() -> Self {
        Self {
            threads: None,
            extract_chunk: None,
            user_reserve_bytes: 0,
            worker_memory_bytes: None,
            memory_budget_bytes: None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct WorkerPlan {
    pub requested: usize,
    pub core_cap: usize,
    pub memory_cap: usize,
    pub chunk_cap: usize,
    pub workers: usize,
    pub available_memory_bytes: u64,
    pub reserve_bytes: u64,
    pub per_worker_bytes: u64,
}

fn command_output_trimmed(program: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(program).args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8(out.stdout)
        .ok()
        .map(|s| s.trim().to_string())
}

pub fn physical_core_count() -> usize {
    #[cfg(target_os = "macos")]
    {
        for program in ["/usr/sbin/sysctl", "sysctl"] {
            if let Some(text) = command_output_trimmed(program, &["-n", "hw.physicalcpu"]) {
                if let Ok(n) = text.parse::<usize>() {
                    if n != 0 {
                        return n;
                    }
                }
            }
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(cpuinfo) = fs::read_to_string("/proc/cpuinfo") {
            let mut packages = std::collections::BTreeSet::new();
            let mut cores = std::collections::BTreeSet::new();
            let mut physical = None::<String>;
            let mut core = None::<String>;
            let mut flush = |physical: &mut Option<String>, core: &mut Option<String>| {
                if let (Some(p), Some(c)) = (physical.as_ref(), core.as_ref()) {
                    packages.insert(p.clone());
                    cores.insert(format!("{p}:{c}"));
                }
                *physical = None;
                *core = None;
            };
            for line in cpuinfo.lines() {
                if line.trim().is_empty() {
                    flush(&mut physical, &mut core);
                } else if let Some((key, value)) = line.split_once(':') {
                    match key.trim() {
                        "physical id" => physical = Some(value.trim().to_string()),
                        "core id" => core = Some(value.trim().to_string()),
                        _ => {}
                    }
                }
            }
            flush(&mut physical, &mut core);
            if !cores.is_empty() {
                return cores.len();
            }
        }
    }
    thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

fn total_memory_bytes() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        for key in ["hw.memsize_usable", "hw.memsize"] {
            for program in ["/usr/sbin/sysctl", "sysctl"] {
                if let Some(text) = command_output_trimmed(program, &["-n", key]) {
                    if let Ok(n) = text.parse::<u64>() {
                        if n != 0 {
                            return Some(n);
                        }
                    }
                }
            }
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(meminfo) = fs::read_to_string("/proc/meminfo") {
            for line in meminfo.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    let kb: u64 = rest
                        .split_whitespace()
                        .next()
                        .and_then(|x| x.parse().ok())?;
                    return Some(kb * 1024);
                }
            }
        }
    }
    None
}

fn os_available_memory_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        if let Ok(meminfo) = fs::read_to_string("/proc/meminfo") {
            for line in meminfo.lines() {
                if let Some(rest) = line.strip_prefix("MemAvailable:") {
                    let kb: u64 = rest
                        .split_whitespace()
                        .next()
                        .and_then(|x| x.parse().ok())?;
                    return Some(kb * 1024);
                }
            }
        }
    }
    #[cfg(target_os = "macos")]
    {
        // vm_stat's free+inactive+speculative+purgeable page count is the closest
        // nonprivileged approximation.  It is noisy on a compressed-memory macOS
        // host, so callers may supply an explicit worker-memory budget for
        // controlled benchmark runs.  That override is reported in WorkerPlan.
        let text = command_output_trimmed("vm_stat", &[])?;
        let mut page_size = 0u64;
        if let Some(start) = text.find("page size of ") {
            let rest = &text[start + "page size of ".len()..];
            if let Some(end) = rest.find(" bytes") {
                page_size = rest[..end].trim().parse().unwrap_or(0);
            }
        }
        if page_size == 0 {
            page_size = 4096;
        }
        let mut pages = 0u64;
        for wanted in [
            "Pages free:",
            "Pages inactive:",
            "Pages speculative:",
            "Pages purgeable:",
        ] {
            let mut found = None;
            for line in text.lines() {
                if let Some(rest) = line.strip_prefix(wanted) {
                    found = rest
                        .trim()
                        .trim_end_matches('.')
                        .replace('_', "")
                        .parse::<u64>()
                        .ok();
                    break;
                }
            }
            pages = pages.checked_add(found?)?;
        }
        return Some(pages.checked_mul(page_size)?);
    }
    #[allow(unreachable_code)]
    total_memory_bytes()
}

fn memory_worker_cap(
    user_reserve_bytes: u64,
    memory_budget_bytes: Option<u64>,
    per_worker_bytes: u64,
) -> (usize, u64, u64) {
    if per_worker_bytes == 0 {
        return (usize::MAX, 0, 0);
    }
    if let Some(budget) = memory_budget_bytes {
        return ((budget / per_worker_bytes) as usize, budget, 0);
    }
    let total = total_memory_bytes().unwrap_or(0);
    let available = os_available_memory_bytes()
        .or(total_memory_bytes())
        .unwrap_or(0);
    let base_reserve = if total == 0 {
        2 * 1024 * 1024 * 1024
    } else {
        (2 * 1024 * 1024 * 1024).max(total / 4)
    };
    let reserve = base_reserve.saturating_add(user_reserve_bytes);
    if available <= reserve {
        return (0, available, reserve);
    }
    (
        ((available - reserve) / per_worker_bytes) as usize,
        available,
        reserve,
    )
}

fn worker_plan(
    requested_threads: Option<usize>,
    chunk_count: usize,
    user_reserve_bytes: u64,
    worker_memory_bytes: Option<u64>,
    memory_budget_bytes: Option<u64>,
) -> WorkerPlan {
    let core_cap = physical_core_count().max(1);
    let requested = requested_threads.unwrap_or(core_cap).max(1).min(core_cap);
    let per_worker = worker_memory_bytes.unwrap_or(DEFAULT_WORKER_MEMORY_BYTES);
    let (memory_cap, available, reserve) =
        memory_worker_cap(user_reserve_bytes, memory_budget_bytes, per_worker);
    let chunk_cap = chunk_count.max(1);
    let workers = requested.min(memory_cap).min(chunk_cap).max(1);
    WorkerPlan {
        requested,
        core_cap,
        memory_cap,
        chunk_cap,
        workers,
        available_memory_bytes: available,
        reserve_bytes: reserve,
        per_worker_bytes: per_worker,
    }
}

// ---------------------------------------------------------------------------
// Parallel encode

#[derive(Clone, Debug)]
pub struct ParcEncodeSummary {
    pub chunk_count: usize,
    pub nominal_chunk_len: u32,
    pub size_class: u8,
    pub total_input_len: u64,
    pub payload_bytes: u64,
    pub container_bytes: u64,
    pub wall_seconds: f64,
    pub worker_plan: WorkerPlan,
    pub representation_counts: [usize; 4],
}

fn ceil_div_u64(n: u64, d: u64) -> u64 {
    n.div_ceil(d)
}

fn chunk_layout(
    input_len: u64,
    policy: ChunkPolicy,
    explicit_chunk_size: Option<u64>,
    target_workers: usize,
) -> Result<(u8, u32, Vec<u32>), String> {
    if input_len == 0 {
        return Ok((CHUNK_CLASS_IRREGULAR, 0, Vec::new()));
    }
    let (class, nominal) = if let Some(size) = explicit_chunk_size {
        if size == 0 || size > u32::MAX as u64 {
            return Err("--chunk-size must be in 1..=u32::MAX bytes".into());
        }
        if policy != ChunkPolicy::Fixed {
            return Err("--chunk-size requires --chunk-policy fixed".into());
        }
        (CHUNK_CLASS_FIXED, size)
    } else {
        let (target_multiplier, floor, class) = match policy {
            ChunkPolicy::Fixed => {
                return Err("--chunk-policy fixed requires --chunk-size".into());
            }
            ChunkPolicy::Balanced => (1u64, BALANCED_CHUNK_FLOOR, CHUNK_CLASS_BALANCED),
            ChunkPolicy::Throughput => (2u64, THROUGHPUT_CHUNK_FLOOR, CHUNK_CLASS_THROUGHPUT),
        };
        let target = (target_workers.max(1) as u64)
            .checked_mul(target_multiplier)
            .ok_or_else(|| "adaptive chunk target overflow".to_string())?;
        let sized = ceil_div_u64(input_len, target).max(floor);
        if sized > u32::MAX as u64 {
            return Err(format!(
                "adaptive nominal chunk length {sized} exceeds the v1 u32 chunk-length limit"
            ));
        }
        (class, sized)
    };
    let count = ceil_div_u64(input_len, nominal);
    if count > u32::MAX as u64 {
        return Err("chunk count exceeds the v1 u32 limit".into());
    }
    let mut lengths = Vec::with_capacity(count as usize);
    for index in 0..count {
        let start = index * nominal;
        let len = (input_len - start).min(nominal);
        if len == 0 || len > u32::MAX as u64 {
            return Err("internal chunk layout produced an invalid length".into());
        }
        lengths.push(len as u32);
    }
    Ok((class, nominal as u32, lengths))
}

struct Candidate {
    representation: Representation,
    coded_len: usize,
    compressed_len: usize,
    crc32c_compressed: u32,
    payload: TempFileGuard,
}

fn compress_arithmetic_candidate(
    coded: &[u8],
    representation: Representation,
    chunk_index: usize,
    output_path: &Path,
    zoo32: bool,
    features: FixedFeatureOptions,
) -> Result<Candidate, String> {
    let tag = format!("chunk{chunk_index}-{}", representation.label());
    let (file, guard) = create_temp_file(output_path, &tag)?;
    let mut writer = CrcCountingWriter::new(file);
    let (input_bytes, _report) = adaptive_encode_stream_with_feature_options_and_window(
        coded,
        &mut writer,
        zoo32,
        features,
        None,
        Some(coded.len()),
    )
    .map_err(|e| {
        format!(
            "PIPRPARC chunk {chunk_index} {} arithmetic encode failed: {e}",
            representation.label()
        )
    })?;
    if input_bytes != coded.len() {
        return Err(format!(
            "PIPRPARC chunk {chunk_index} {} internal encode length mismatch",
            representation.label()
        ));
    }
    writer.flush().map_err(|e| {
        format!(
            "PIPRPARC chunk {chunk_index} {} compressed spool flush failed: {e}",
            representation.label()
        )
    })?;
    let compressed_len = usize::try_from(writer.len)
        .map_err(|_| "compressed candidate length does not fit in usize".to_string())?;
    if compressed_len == 0 {
        return Err("internal zero-length compressed candidate".into());
    }
    Ok(Candidate {
        representation,
        coded_len: coded.len(),
        compressed_len,
        crc32c_compressed: writer.crc.finish(),
        payload: guard,
    })
}

fn store_candidate(
    plaintext: &[u8],
    chunk_index: usize,
    output_path: &Path,
) -> Result<Candidate, String> {
    let tag = format!("chunk{chunk_index}-store");
    let (file, guard) = create_temp_file(output_path, &tag)?;
    let mut writer = CrcCountingWriter::new(file);
    writer
        .write_all(plaintext)
        .and_then(|_| writer.flush())
        .map_err(|e| format!("PIPRPARC chunk {chunk_index} STORE spool write failed: {e}"))?;
    if writer.len != plaintext.len() as u64 {
        return Err(format!(
            "PIPRPARC chunk {chunk_index} STORE spool length mismatch"
        ));
    }
    Ok(Candidate {
        representation: Representation::Store,
        coded_len: plaintext.len(),
        compressed_len: plaintext.len(),
        crc32c_compressed: writer.crc.finish(),
        payload: guard,
    })
}

fn count_complete_e8e9_candidates(data: &[u8]) -> usize {
    let mut count = 0usize;
    let mut pos = 0usize;
    while pos + e8e9::INSTRUCTION_LEN <= data.len() {
        if matches!(data[pos], e8e9::CALL_OPCODE | e8e9::JMP_OPCODE) {
            count += 1;
            pos += e8e9::INSTRUCTION_LEN;
        } else {
            pos += 1;
        }
    }
    count
}

/// Provisional filtered-mode heuristic.  It is deliberately encoder-policy
/// only, not wire semantics and not a claimed CANDPRUNE result: evaluate E8E9
/// when complete branch candidates are at least moderately dense.  Sparse or
/// absent x86 branch structure almost never repays a second CM encode.
fn filtered_allows_e8e9(data: &[u8]) -> bool {
    let hits = count_complete_e8e9_candidates(data);
    hits >= 4 && hits.saturating_mul(32 * 1024) >= data.len()
}

/// Provisional filtered-mode PP41 heuristic.  The transform itself is cheap
/// relative to a CM encode and is already computed; require valid UTF-8 and a
/// tangible raw bundle reduction before spending the second arithmetic pass.
fn filtered_allows_pp41(data: &[u8], bundle: &[u8]) -> bool {
    if std::str::from_utf8(data).is_err() || data.len() < 4096 {
        return false;
    }
    let savings = data.len().saturating_sub(bundle.len());
    savings >= 512.max(data.len() / 100)
}

struct EncodedChunk {
    entry: ChunkEntry,
    payload: TempFileGuard,
}

fn encode_one_chunk(
    chunk_index: usize,
    plaintext_offset: u64,
    plaintext_len: usize,
    input_path: &Path,
    output_path: &Path,
    zoo32: bool,
    features: FixedFeatureOptions,
    candidate_policy: CandidatePolicy,
) -> Result<EncodedChunk, String> {
    if plaintext_len > MAX_CHUNK_BUFFER_BYTES {
        return Err(format!(
            "PIPRPARC chunk {chunk_index} plaintext length {plaintext_len} exceeds the local {}-byte encode buffer resource limit",
            MAX_CHUNK_BUFFER_BYTES
        ));
    }
    let mut input = File::open(input_path).map_err(|e| {
        format!(
            "PIPRPARC chunk {chunk_index}: cannot open input {}: {e}",
            input_path.display()
        )
    })?;
    input
        .seek(SeekFrom::Start(plaintext_offset))
        .map_err(|e| format!("PIPRPARC chunk {chunk_index}: cannot seek input: {e}"))?;
    let mut plaintext = Vec::new();
    plaintext.try_reserve_exact(plaintext_len).map_err(|e| {
        format!("PIPRPARC chunk {chunk_index}: cannot allocate plaintext buffer: {e}")
    })?;
    let mut limited = input.take(plaintext_len as u64);
    limited
        .read_to_end(&mut plaintext)
        .map_err(|e| format!("PIPRPARC chunk {chunk_index}: cannot read input plaintext: {e}"))?;
    if plaintext.len() != plaintext_len {
        return Err(format!(
            "PIPRPARC chunk {chunk_index}: input truncated or mutated while reading (expected {plaintext_len}, got {})",
            plaintext.len()
        ));
    }
    let crc_plaintext = crc32c(&plaintext);

    let raw = compress_arithmetic_candidate(
        &plaintext,
        Representation::Raw,
        chunk_index,
        output_path,
        zoo32,
        features,
    )?;
    let mut best = raw;

    let consider_pp41 = candidate_policy != CandidatePolicy::RawStore;
    if consider_pp41 {
        let bundle = preproc::transform_ident512(&plaintext).map_err(|e| {
            format!("PIPRPARC chunk {chunk_index} PP41 forward transform failed: {e}")
        })?;
        let allowed = candidate_policy == CandidatePolicy::Exhaustive
            || filtered_allows_pp41(&plaintext, &bundle);
        if allowed {
            let pp41 = compress_arithmetic_candidate(
                &bundle,
                Representation::Pp41Ident512Chunk,
                chunk_index,
                output_path,
                zoo32,
                features,
            )?;
            if pp41.compressed_len < best.compressed_len {
                best = pp41;
            }
        }
    }

    let consider_e8e9 = candidate_policy != CandidatePolicy::RawStore;
    if consider_e8e9 {
        let allowed =
            candidate_policy == CandidatePolicy::Exhaustive || filtered_allows_e8e9(&plaintext);
        if allowed {
            let transformed = e8e9::transformed_copy(&plaintext, e8e9::Direction::Forward);
            // Mandatory identity deduplication: a byte-identical E8E9 transform
            // would produce exactly the RAW arithmetic stream, and ties select RAW.
            if transformed != plaintext {
                let e8 = compress_arithmetic_candidate(
                    &transformed,
                    Representation::E8e9Chunk,
                    chunk_index,
                    output_path,
                    zoo32,
                    features,
                )?;
                if e8.compressed_len < best.compressed_len {
                    best = e8;
                }
            }
        }
    }

    // STORE is the strict fallback and never wins ties.
    if plaintext.len() < best.compressed_len {
        best = store_candidate(&plaintext, chunk_index, output_path)?;
    }

    if plaintext_len > u32::MAX as usize
        || best.coded_len > u32::MAX as usize
        || best.compressed_len > u32::MAX as usize
    {
        return Err(format!(
            "PIPRPARC chunk {chunk_index} length exceeds the v1 u32 table range"
        ));
    }
    let entry = ChunkEntry {
        uncompressed_len: plaintext_len as u32,
        coded_len: best.coded_len as u32,
        compressed_len: best.compressed_len as u32,
        crc32c_plaintext: crc_plaintext,
        crc32c_compressed: best.crc32c_compressed,
        representation: best.representation,
    };
    Ok(EncodedChunk {
        entry,
        payload: best.payload,
    })
}

fn write_fixed_header(
    out: &mut Vec<u8>,
    size_class: u8,
    total_len: u64,
    nominal: u32,
    chunk_count: u32,
    model_meta_len: u16,
    header_len: u32,
) {
    out.extend_from_slice(PARC_MAGIC);
    out.push(PARC_VERSION);
    out.push(0);
    out.push(size_class);
    out.push(0);
    out.extend_from_slice(&header_len.to_be_bytes());
    out.extend_from_slice(&total_len.to_be_bytes());
    out.extend_from_slice(&nominal.to_be_bytes());
    out.extend_from_slice(&chunk_count.to_be_bytes());
    out.extend_from_slice(&model_meta_len.to_be_bytes());
    out.extend_from_slice(&[0, 0]);
}

/// Encode a regular input file as a PIPRPARC v1 container.  `model_meta` must
/// already be canonical length-zero/no-representation metadata validated by the
/// caller.  Chunk jobs are independent cold starts and are scheduled through a
/// bounded worker pool; payload bytes are spooled per chunk so total compressed
/// plaintext is not resident in memory before the front table can be written.
pub fn encode_parc_container(
    input_path: &Path,
    output_path: &Path,
    model_meta: &[u8],
    zoo32: bool,
    features: FixedFeatureOptions,
    options: ParcEncodeOptions,
) -> Result<ParcEncodeSummary, String> {
    let started = Instant::now();
    if model_meta.len() < 16 || model_meta.len() > u16::MAX as usize {
        return Err(format!(
            "PIPRPARC nested model metadata length {} is outside 16..=65535",
            model_meta.len()
        ));
    }
    let input_meta = fs::metadata(input_path)
        .map_err(|e| format!("cannot stat PIPRPARC input {}: {e}", input_path.display()))?;
    if !input_meta.is_file() {
        return Err("PIPRPARC encoding requires a regular input file".into());
    }
    let input_len = input_meta.len();

    // Adaptive chunking targets usable workers.  Memory is estimated first with
    // the conservative spec placeholder, independent of completion order.  If
    // the memory cap reduces the worker count, recompute the layout once at
    // that reduced target; the estimate itself is deliberately fixed so the
    // feedback cannot spiral into one huge in-memory chunk.
    // Probe the core/memory worker capacity before the chunk count exists.
    // Passing usize::MAX makes the chunk cap inert; folding it in later is
    // exactly the wave-scheduling discipline (workers never exceed chunks).
    let initial_target = worker_plan(
        options.threads,
        usize::MAX,
        options.user_reserve_bytes,
        options.worker_memory_bytes,
        options.memory_budget_bytes,
    )
    .workers;
    let (mut size_class, mut nominal, mut lengths) = chunk_layout(
        input_len,
        options.chunk_policy,
        options.chunk_size,
        initial_target,
    )?;
    let mut plan = worker_plan(
        options.threads,
        lengths.len(),
        options.user_reserve_bytes,
        options.worker_memory_bytes,
        options.memory_budget_bytes,
    );
    if plan.workers != initial_target && options.chunk_size.is_none() {
        let rebuilt = chunk_layout(input_len, options.chunk_policy, None, plan.workers)?;
        size_class = rebuilt.0;
        nominal = rebuilt.1;
        lengths = rebuilt.2;
        plan = worker_plan(
            options.threads,
            lengths.len(),
            options.user_reserve_bytes,
            options.worker_memory_bytes,
            options.memory_budget_bytes,
        );
    }
    let chunk_count = lengths.len();
    let workers = plan.workers.min(chunk_count.max(1));

    let results: Vec<Mutex<Option<Result<EncodedChunk, String>>>> =
        (0..chunk_count).map(|_| Mutex::new(None)).collect();
    let next = AtomicUsize::new(0);
    if chunk_count != 0 {
        thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| loop {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    if index >= chunk_count {
                        break;
                    }
                    let mut offset = 0u64;
                    for &len in &lengths[..index] {
                        offset += len as u64;
                    }
                    let result = encode_one_chunk(
                        index,
                        offset,
                        lengths[index] as usize,
                        input_path,
                        output_path,
                        zoo32,
                        features,
                        options.candidate_policy,
                    );
                    *results[index]
                        .lock()
                        .expect("PIPRPARC result mutex poisoned") = Some(result);
                });
            }
        });
    }

    let mut encoded = Vec::with_capacity(chunk_count);
    let mut first_error = None;
    for (index, slot) in results.into_iter().enumerate() {
        match slot
            .into_inner()
            .expect("PIPRPARC result mutex poisoned")
            .unwrap_or_else(|| Err(format!("PIPRPARC chunk {index} was not scheduled")))
        {
            Ok(chunk) => encoded.push(chunk),
            Err(err) => {
                if first_error.is_none() {
                    first_error = Some(err);
                }
            }
        }
    }
    if let Some(err) = first_error {
        return Err(err);
    }

    let mut entries = Vec::with_capacity(chunk_count);
    let mut table = Vec::with_capacity(chunk_count * PARC_TABLE_ENTRY_LEN);
    let mut payload_bytes = 0u64;
    let mut representation_counts = [0usize; 4];
    for chunk in &encoded {
        entries.push(chunk.entry);
        chunk.entry.write_into(&mut table);
        payload_bytes += chunk.entry.compressed_len as u64;
        representation_counts[chunk.entry.representation.opcode() as usize] += 1;
    }
    let table_crc = crc32c(&table);
    let header_len_u64 =
        PARC_FIXED_HEADER_LEN as u64 + model_meta.len() as u64 + table.len() as u64 + 4;
    if header_len_u64 > u32::MAX as u64 {
        return Err("PIPRPARC header length does not fit in the u32 wire field".into());
    }
    if chunk_count > u32::MAX as usize {
        return Err("PIPRPARC chunk count does not fit in the u32 wire field".into());
    }
    let mut prefix = Vec::with_capacity(header_len_u64 as usize);
    write_fixed_header(
        &mut prefix,
        size_class,
        input_len,
        nominal,
        chunk_count as u32,
        model_meta.len() as u16,
        header_len_u64 as u32,
    );
    prefix.extend_from_slice(model_meta);
    prefix.extend_from_slice(&table);
    prefix.extend_from_slice(&table_crc.to_be_bytes());
    debug_assert_eq!(prefix.len() as u64, header_len_u64);

    let (mut final_file, final_guard) = create_temp_file(output_path, "final")?;
    final_file
        .write_all(&prefix)
        .map_err(|e| format!("cannot write PIPRPARC header to temporary output: {e}"))?;
    for (index, chunk) in encoded.iter().enumerate() {
        let mut payload = File::open(chunk.payload.path()).map_err(|e| {
            format!(
                "cannot reopen compressed payload spool {} for chunk {index}: {e}",
                chunk.payload.path().display()
            )
        })?;
        let copied = io::copy(&mut payload, &mut final_file)
            .map_err(|e| format!("cannot concatenate PIPRPARC payload for chunk {index}: {e}"))?;
        if copied != chunk.entry.compressed_len as u64 {
            return Err(format!(
                "compressed payload spool for chunk {index} changed while assembling container"
            ));
        }
    }
    final_file
        .write_all(PARC_END_MARKER)
        .and_then(|_| final_file.flush())
        .map_err(|e| format!("cannot finish PIPRPARC temporary output: {e}"))?;
    drop(final_file);
    let expected_container_len = header_len_u64 + payload_bytes + PARC_END_MARKER.len() as u64;
    let actual_container_len = final_guard.byte_len()?;
    if actual_container_len != expected_container_len {
        return Err(format!(
            "internal PIPRPARC container assembly length mismatch: expected {expected_container_len}, wrote {actual_container_len}"
        ));
    }
    final_guard.persist(output_path)?;

    Ok(ParcEncodeSummary {
        chunk_count,
        nominal_chunk_len: nominal,
        size_class,
        total_input_len: input_len,
        payload_bytes,
        container_bytes: expected_container_len,
        wall_seconds: started.elapsed().as_secs_f64(),
        worker_plan: plan,
        representation_counts,
    })
}

// ---------------------------------------------------------------------------
// Decode / random access

#[derive(Clone, Debug)]
pub struct ParcDecodeSummary {
    pub chunk_count: usize,
    pub decoded_len: u64,
    pub wall_seconds: f64,
    pub worker_plan: WorkerPlan,
    pub extracted_chunk: Option<usize>,
}

fn crc32c_file_range(path: &Path, offset: u64, len: u64) -> Result<u32, String> {
    let mut file = File::open(path)
        .map_err(|e| format!("cannot open PIPRPARC input {}: {e}", path.display()))?;
    file.seek(SeekFrom::Start(offset))
        .map_err(|e| format!("cannot seek to PIPRPARC payload byte {offset}: {e}"))?;
    let mut crc = Crc32C::new();
    let mut remaining = len;
    let mut buf = [0u8; 64 * 1024];
    while remaining != 0 {
        let want = remaining.min(buf.len() as u64) as usize;
        let n = file
            .read(&mut buf[..want])
            .map_err(|e| format!("cannot read PIPRPARC payload at byte {offset}: {e}"))?;
        if n == 0 {
            return Err(format!(
                "truncated PIPRPARC payload at byte {offset}: needed {len} bytes"
            ));
        }
        crc.update(&buf[..n]);
        remaining -= n as u64;
    }
    Ok(crc.finish())
}

fn read_file_range(path: &Path, offset: u64, len: usize, what: &str) -> Result<Vec<u8>, String> {
    if len > MAX_CHUNK_BUFFER_BYTES {
        return Err(format!(
            "PIPRPARC {what} length {len} exceeds the local {}-byte decode buffer resource limit",
            MAX_CHUNK_BUFFER_BYTES
        ));
    }
    let mut file = File::open(path)
        .map_err(|e| format!("cannot open PIPRPARC input {}: {e}", path.display()))?;
    file.seek(SeekFrom::Start(offset))
        .map_err(|e| format!("cannot seek to PIPRPARC {what} byte {offset}: {e}"))?;
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|e| format!("cannot allocate PIPRPARC {what} buffer: {e}"))?;
    let mut limited = file.take(len as u64);
    limited
        .read_to_end(&mut out)
        .map_err(|e| format!("cannot read PIPRPARC {what}: {e}"))?;
    if out.len() != len {
        return Err(format!(
            "truncated PIPRPARC {what}: expected {len} bytes, got {}",
            out.len()
        ));
    }
    Ok(out)
}

fn decode_chunk_plaintext(
    input_path: &Path,
    metadata: &ParcMetadata,
    index: usize,
    zoo32: bool,
    features: FixedFeatureOptions,
) -> Result<Vec<u8>, String> {
    let entry = metadata
        .entries
        .get(index)
        .ok_or_else(|| format!("PIPRPARC chunk index {index} out of range"))?;
    let compressed_offset = metadata.compressed_offsets[index];
    let compressed_len = entry.compressed_len as usize;
    let coded_len = entry.coded_len as usize;
    let uncompressed_len = entry.uncompressed_len as usize;
    if compressed_len > MAX_CHUNK_BUFFER_BYTES
        || coded_len > MAX_CHUNK_BUFFER_BYTES
        || uncompressed_len > MAX_CHUNK_BUFFER_BYTES
    {
        return Err(format!(
            "PIPRPARC chunk {index} exceeds the local {}-byte decode buffer resource limit",
            MAX_CHUNK_BUFFER_BYTES
        ));
    }

    let actual_compressed_crc =
        crc32c_file_range(input_path, compressed_offset, entry.compressed_len as u64)?;
    if actual_compressed_crc != entry.crc32c_compressed {
        return Err(format!(
            "PIPRPARC chunk {index} compressed CRC mismatch: stored 0x{:08x}, computed 0x{actual_compressed_crc:08x}",
            entry.crc32c_compressed
        ));
    }

    let plaintext = match entry.representation {
        Representation::Store => read_file_range(
            input_path,
            compressed_offset,
            compressed_len,
            "STORE payload",
        )?,
        Representation::Raw | Representation::E8e9Chunk | Representation::Pp41Ident512Chunk => {
            let mut file = File::open(input_path)
                .map_err(|e| format!("cannot open PIPRPARC input {}: {e}", input_path.display()))?;
            file.seek(SeekFrom::Start(compressed_offset)).map_err(|e| {
                format!(
                    "cannot seek to PIPRPARC chunk {index} payload byte {compressed_offset}: {e}"
                )
            })?;
            let limited = file.take(entry.compressed_len as u64);
            let mut coded = Vec::new();
            coded.try_reserve_exact(coded_len).map_err(|e| {
                format!("cannot allocate PIPRPARC chunk {index} arithmetic output buffer: {e}")
            })?;
            adaptive_decode_stream_with_feature_options_and_window(
                limited,
                coded_len,
                zoo32,
                features,
                &mut coded,
                None,
                Some(coded_len),
            )
            .map_err(|e| format!("PIPRPARC chunk {index} arithmetic decode failed: {e}"))?;
            if coded.len() != coded_len {
                return Err(format!(
                    "PIPRPARC chunk {index} arithmetic decode length mismatch: expected {coded_len}, got {}",
                    coded.len()
                ));
            }
            match entry.representation {
                Representation::Raw => coded,
                Representation::E8e9Chunk => {
                    e8e9::inverse_in_place(&mut coded);
                    coded
                }
                Representation::Pp41Ident512Chunk => {
                    let restored = preproc::inverse_bundle(&coded).map_err(|e| {
                        format!("PIPRPARC chunk {index} PP41 inverse validation failed: {e}")
                    })?;
                    if restored.len() != uncompressed_len {
                        return Err(format!(
                            "PIPRPARC chunk {index} PP41 inverse length mismatch: table expects {uncompressed_len}, inverse produced {}",
                            restored.len()
                        ));
                    }
                    restored
                }
                Representation::Store => unreachable!(),
            }
        }
    };
    if plaintext.len() != uncompressed_len {
        return Err(format!(
            "PIPRPARC chunk {index} plaintext length mismatch: table expects {uncompressed_len}, decoded {}",
            plaintext.len()
        ));
    }
    let actual_plaintext_crc = crc32c(&plaintext);
    if actual_plaintext_crc != entry.crc32c_plaintext {
        return Err(format!(
            "PIPRPARC chunk {index} plaintext CRC mismatch: stored 0x{:08x}, computed 0x{actual_plaintext_crc:08x}",
            entry.crc32c_plaintext
        ));
    }
    Ok(plaintext)
}

fn write_chunk_plaintext(
    output_path: &Path,
    offset: u64,
    plaintext: &[u8],
    index: usize,
) -> Result<(), String> {
    let mut output = OpenOptions::new()
        .write(true)
        .open(output_path)
        .map_err(|e| {
            format!(
                "cannot open PIPRPARC plaintext output {}: {e}",
                output_path.display()
            )
        })?;
    output
        .seek(SeekFrom::Start(offset))
        .map_err(|e| format!("cannot seek PIPRPARC output for chunk {index}: {e}"))?;
    output
        .write_all(plaintext)
        .and_then(|_| output.flush())
        .map_err(|e| format!("cannot write PIPRPARC plaintext chunk {index}: {e}"))
}

/// Decode a complete PIPRPARC container, or extract exactly one chunk when
/// `options.extract_chunk` is set.  Full decode uses a bounded independent
/// worker pool and positional writes into a temporary output file; no output is
/// exposed at the requested path until every chunk CRC/inverse validation and
/// the end-marker/EOF validation have succeeded.
pub fn decode_parc_container(
    input_path: &Path,
    output_path: &Path,
    zoo32: bool,
    features: FixedFeatureOptions,
    options: ParcDecodeOptions,
) -> Result<ParcDecodeSummary, String> {
    let started = Instant::now();
    let metadata = parse_container_metadata(input_path)?;
    let chunk_count = metadata.chunk_count();

    if let Some(index) = options.extract_chunk {
        if index >= chunk_count {
            return Err(format!(
                "PIPRPARC chunk extraction index {index} out of range for {chunk_count} chunks"
            ));
        }
        let plaintext = decode_chunk_plaintext(input_path, &metadata, index, zoo32, features)?;
        let (mut file, guard) = create_temp_file(output_path, "extract-final")?;
        file.write_all(&plaintext)
            .and_then(|_| file.flush())
            .map_err(|e| format!("cannot write PIPRPARC extracted chunk output: {e}"))?;
        drop(file);
        guard.persist(output_path)?;
        return Ok(ParcDecodeSummary {
            chunk_count,
            decoded_len: plaintext.len() as u64,
            wall_seconds: started.elapsed().as_secs_f64(),
            worker_plan: worker_plan(
                options.threads,
                1,
                options.user_reserve_bytes,
                options.worker_memory_bytes,
                options.memory_budget_bytes,
            ),
            extracted_chunk: Some(index),
        });
    }

    let plan = worker_plan(
        options.threads,
        chunk_count,
        options.user_reserve_bytes,
        options.worker_memory_bytes,
        options.memory_budget_bytes,
    );
    let workers = plan.workers.min(chunk_count.max(1));
    let (output_file, output_guard) = create_temp_file(output_path, "decode-final")?;
    output_file
        .set_len(metadata.total_uncompressed_len)
        .map_err(|e| format!("cannot preallocate PIPRPARC plaintext output: {e}"))?;
    drop(output_file);

    let results: Vec<Mutex<Option<Result<(), String>>>> =
        (0..chunk_count).map(|_| Mutex::new(None)).collect();
    let next = AtomicUsize::new(0);
    if chunk_count != 0 {
        thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| loop {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    if index >= chunk_count {
                        break;
                    }
                    let result =
                        decode_chunk_plaintext(input_path, &metadata, index, zoo32, features)
                            .and_then(|plaintext| {
                                write_chunk_plaintext(
                                    output_guard.path(),
                                    metadata.plaintext_offsets[index],
                                    &plaintext,
                                    index,
                                )
                            });
                    *results[index]
                        .lock()
                        .expect("PIPRPARC decode result mutex poisoned") = Some(result);
                });
            }
        });
    }

    let mut first_error = None;
    for (index, slot) in results.into_iter().enumerate() {
        match slot
            .into_inner()
            .expect("PIPRPARC decode result mutex poisoned")
            .unwrap_or_else(|| Err(format!("PIPRPARC chunk {index} was not scheduled")))
        {
            Ok(()) => {}
            Err(err) => {
                if first_error.is_none() {
                    first_error = Some(err);
                }
            }
        }
    }
    if let Some(err) = first_error {
        return Err(err);
    }

    // The complete structure/end marker was validated before decoding.  The
    // output length is fixed by the table; verify the temporary output length
    // as a final implementation invariant before exposing it.
    let out_len = fs::metadata(output_guard.path())
        .map_err(|e| format!("cannot stat completed PIPRPARC plaintext output: {e}"))?
        .len();
    if out_len != metadata.total_uncompressed_len {
        return Err(format!(
            "PIPRPARC output length invariant failed: expected {}, temporary output has {out_len}",
            metadata.total_uncompressed_len
        ));
    }
    output_guard.persist(output_path)?;

    Ok(ParcDecodeSummary {
        chunk_count,
        decoded_len: metadata.total_uncompressed_len,
        wall_seconds: started.elapsed().as_secs_f64(),
        worker_plan: plan,
        extracted_chunk: None,
    })
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

    static TEST_TEMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

    pub fn test_path(label: &str) -> PathBuf {
        let n = TEST_TEMP_COUNTER.fetch_add(1, AtomicOrdering::Relaxed);
        std::env::temp_dir().join(format!(
            "piprparc-test-{}-{}-{n}",
            std::process::id(),
            label
        ))
    }

    pub fn legacy_model_meta(zoo32: bool) -> Vec<u8> {
        // Canonical 16-byte legacy fixeddirect header at arithmetic length zero.
        // The nested metadata contract only requires exact canonical bytes;
        // PIPRPARC itself does not interpret them.
        let mut meta = Vec::with_capacity(16);
        meta.extend_from_slice(b"PIPR");
        meta.push(1); // legacy wire version
        meta.push(1); // fixeddirect codec id
        meta.push(if zoo32 { 1 } else { 0 });
        meta.push(0);
        meta.extend_from_slice(&0u64.to_be_bytes());
        meta
    }

    pub fn read_container_payload(path: &Path, metadata: &ParcMetadata, index: usize) -> Vec<u8> {
        let offset = metadata.compressed_offsets[index];
        let len = metadata.entries[index].compressed_len as usize;
        read_file_range(path, offset, len, "test payload").expect("read payload")
    }

    const MIB: u64 = 1024 * 1024;

    fn write_input(path: &Path, data: &[u8]) {
        fs::write(path, data).expect("write test input");
    }

    fn test_features() -> FixedFeatureOptions {
        FixedFeatureOptions::legacy()
    }

    fn fixed_encode_options(threads: usize) -> ParcEncodeOptions {
        ParcEncodeOptions {
            threads: Some(threads),
            chunk_policy: ChunkPolicy::Fixed,
            chunk_size: Some(256),
            candidate_policy: CandidatePolicy::RawStore,
            user_reserve_bytes: 0,
            worker_memory_bytes: Some(64 * MIB),
            memory_budget_bytes: Some(512 * MIB),
        }
    }

    fn fixed_decode_options(threads: usize) -> ParcDecodeOptions {
        ParcDecodeOptions {
            threads: Some(threads),
            extract_chunk: None,
            user_reserve_bytes: 0,
            worker_memory_bytes: Some(64 * MIB),
            memory_budget_bytes: Some(512 * MIB),
        }
    }

    fn encode_test_file(
        label: &str,
        data: &[u8],
        mut options: ParcEncodeOptions,
    ) -> (PathBuf, PathBuf, ParcEncodeSummary) {
        let input = test_path(&format!("{label}-input"));
        let output = test_path(&format!("{label}-container"));
        write_input(&input, data);
        if options.chunk_size.is_none() && options.chunk_policy == ChunkPolicy::Fixed {
            options.chunk_size = Some(256);
        }
        let summary = encode_parc_container(
            &input,
            &output,
            &legacy_model_meta(true),
            true,
            test_features(),
            options,
        )
        .expect("encode test PIPRPARC container");
        (input, output, summary)
    }

    fn decode_test_file(
        input: &Path,
        output: &Path,
        options: ParcDecodeOptions,
    ) -> Result<ParcDecodeSummary, String> {
        decode_parc_container(input, output, true, test_features(), options)
    }

    fn patch_bytes(path: &Path, offset: u64, bytes: &[u8]) {
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .expect("open mutation target");
        file.seek(SeekFrom::Start(offset))
            .expect("seek mutation target");
        file.write_all(bytes).expect("write mutation");
    }

    fn refresh_table_crc(path: &Path, metadata: &ParcMetadata) {
        let table_start = PARC_FIXED_HEADER_LEN + metadata.model_meta.len();
        let table_len = metadata.entries.len() * PARC_TABLE_ENTRY_LEN;
        let all = fs::read(path).expect("read container before table CRC refresh");
        let crc = crc32c(&all[table_start..table_start + table_len]);
        patch_bytes(path, (table_start + table_len) as u64, &crc.to_be_bytes());
    }

    fn copy_container(path: &Path, label: &str) -> PathBuf {
        let out = test_path(label);
        fs::write(&out, fs::read(path).expect("read base container"))
            .expect("write copied container");
        out
    }

    fn deterministic_bytes(len: usize, seed: u8) -> Vec<u8> {
        // Small deterministic xorshift stream: enough structure to be valid test
        // data without relying on a random-number crate.
        let mut x = (seed as u32) | 1;
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            if i % 17 == 0 {
                out.push(b'a' + (i % 23) as u8);
            } else {
                out.push((x >> 24) as u8);
            }
        }
        out
    }

    fn compressible_text(len: usize) -> Vec<u8> {
        let unit = b"alpha beta gamma alpha beta gamma\n";
        let mut out = Vec::with_capacity(len);
        while out.len() < len {
            out.extend_from_slice(unit);
        }
        out.truncate(len);
        out
    }

    fn pure_noise(len: usize, seed: u32) -> Vec<u8> {
        let mut x = seed ^ 0x9e37_79b9;
        let mut out = Vec::with_capacity(len);
        while out.len() < len {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            out.extend_from_slice(&x.to_le_bytes());
        }
        out.truncate(len);
        out
    }

    fn write_custom_single_chunk_container(
        output: &Path,
        plaintext_len: usize,
        coded_len: usize,
        representation: Representation,
        crc_plaintext: u32,
        payload: &[u8],
    ) {
        let entry = ChunkEntry {
            uncompressed_len: plaintext_len as u32,
            coded_len: coded_len as u32,
            compressed_len: payload.len() as u32,
            crc32c_plaintext: crc_plaintext,
            crc32c_compressed: crc32c(payload),
            representation,
        };
        let meta = legacy_model_meta(true);
        let mut table = Vec::new();
        entry.write_into(&mut table);
        let header_len = (PARC_FIXED_HEADER_LEN + meta.len() + table.len() + 4) as u32;
        let mut bytes = Vec::new();
        write_fixed_header(
            &mut bytes,
            CHUNK_CLASS_IRREGULAR,
            plaintext_len as u64,
            0,
            1,
            meta.len() as u16,
            header_len,
        );
        bytes.extend_from_slice(&meta);
        bytes.extend_from_slice(&table);
        bytes.extend_from_slice(&crc32c(&table).to_be_bytes());
        bytes.extend_from_slice(payload);
        bytes.extend_from_slice(PARC_END_MARKER);
        fs::write(output, bytes).expect("write custom PIPRPARC container");
    }

    #[test]
    fn crc32c_reference_vector() {
        assert_eq!(crc32c(b"123456789"), 0xe306_9283);
        assert_eq!(crc32c(b""), 0);
    }

    #[test]
    fn worker_plan_memory_core_and_chunk_caps_are_deterministic() {
        let plan = worker_plan(Some(8), 3, 0, Some(64 * MIB), Some(128 * MIB));
        assert_eq!(plan.memory_cap, 2);
        assert_eq!(plan.chunk_cap, 3);
        assert_eq!(plan.workers, 2);
        assert!(plan.requested <= plan.core_cap);

        let one_chunk = worker_plan(Some(8), 1, 0, Some(64 * MIB), Some(1024 * MIB));
        assert_eq!(one_chunk.workers, 1, "workers never exceed chunks");

        // Even an overly small explicit memory budget falls back to sequential
        // decoding/encoding rather than promising zero or extra workers.
        let sequential = worker_plan(Some(8), 9, 0, Some(64 * MIB), Some(32 * MIB));
        assert_eq!(sequential.memory_cap, 0);
        assert_eq!(sequential.workers, 1);
    }

    #[test]
    fn adaptive_chunk_layout_matches_uniform_policy_formulas() {
        let (class, nominal, lengths) =
            chunk_layout(16 * MIB, ChunkPolicy::Balanced, None, 4).expect("balanced layout");
        assert_eq!(class, CHUNK_CLASS_BALANCED);
        assert_eq!(nominal, 4 * MIB as u32);
        assert_eq!(lengths, vec![4 * MIB as u32; 4]);

        let (class, nominal, lengths) =
            chunk_layout(8 * MIB, ChunkPolicy::Throughput, None, 4).expect("throughput layout");
        assert_eq!(class, CHUNK_CLASS_THROUGHPUT);
        assert_eq!(nominal, MIB as u32);
        assert_eq!(lengths, vec![MIB as u32; 8]);
    }

    #[test]
    fn empty_container_has_exact_zero_chunk_layout_and_roundtrips() {
        let (_input, container, summary) = encode_test_file("empty", b"", fixed_encode_options(1));
        assert_eq!(summary.chunk_count, 0);
        assert_eq!(summary.size_class, CHUNK_CLASS_IRREGULAR);
        assert_eq!(summary.nominal_chunk_len, 0);
        let metadata = parse_container_metadata(&container).expect("parse empty container");
        assert_eq!(metadata.total_uncompressed_len, 0);
        assert_eq!(metadata.entries.len(), 0);
        assert_eq!(metadata.header_len, 36 + 16 + 4);
        assert_eq!(metadata.end_marker_offset, metadata.header_len);
        assert_eq!(metadata.container_len, metadata.header_len + 8);
        let bytes = fs::read(&container).expect("read empty container");
        assert_eq!(bytes.len() as u64, metadata.container_len);
        assert_eq!(
            &bytes[metadata.end_marker_offset as usize..],
            PARC_END_MARKER
        );

        let decoded = test_path("empty-decoded");
        decode_test_file(&container, &decoded, fixed_decode_options(1)).expect("decode empty");
        assert_eq!(fs::read(&decoded).expect("read empty decoded"), b"");
    }

    #[test]
    fn fixed_multichunk_roundtrip_and_random_access_match_source() {
        let mut data = compressible_text(1024);
        data.extend_from_slice(&deterministic_bytes(389, 7));
        let mut options = fixed_encode_options(1);
        options.chunk_size = Some(256);
        let (input, container, summary) = encode_test_file("multi", &data, options);
        assert_eq!(summary.chunk_count, 6);
        assert_eq!(summary.worker_plan.workers, 1);
        let metadata = parse_container_metadata(&container).expect("parse multichunk");
        assert_eq!(metadata.size_class, CHUNK_CLASS_FIXED);
        assert_eq!(metadata.nominal_chunk_len, 256);
        assert_eq!(metadata.entries.len(), 6);
        assert_eq!(metadata.entries[0].uncompressed_len, 256);
        assert_eq!(
            metadata.entries[5].uncompressed_len,
            (data.len() - 5 * 256) as u32
        );
        for (i, entry) in metadata.entries.iter().enumerate() {
            assert_eq!(metadata.plaintext_offsets[i], i as u64 * 256);
            assert!(entry.compressed_len > 0);
        }

        // Exercise true worker-pool decode while retaining a small memory
        // footprint in the test process.
        let decoded = test_path("multi-decoded");
        let dec_summary = decode_test_file(&container, &decoded, fixed_decode_options(2))
            .expect("parallel decode multichunk");
        assert_eq!(dec_summary.worker_plan.workers, 2);
        assert_eq!(fs::read(&decoded).expect("read decoded"), data);
        assert_eq!(fs::read(&decoded).unwrap(), fs::read(&input).unwrap());

        for index in [0usize, 2, 5] {
            let extracted = test_path(&format!("multi-extract-{index}"));
            let mut extract_options = fixed_decode_options(1);
            extract_options.extract_chunk = Some(index);
            let summary = decode_test_file(&container, &extracted, extract_options)
                .expect("extract one chunk");
            assert_eq!(summary.extracted_chunk, Some(index));
            assert_eq!(
                summary.decoded_len,
                metadata.entries[index].uncompressed_len as u64
            );
            let start = metadata.plaintext_offsets[index] as usize;
            let end = start + metadata.entries[index].uncompressed_len as usize;
            assert_eq!(
                fs::read(&extracted).expect("read extraction"),
                data[start..end]
            );
        }
    }

    #[test]
    fn worker_count_is_scheduling_only_and_container_bytes_are_deterministic() {
        let mut data = compressible_text(900);
        data.extend_from_slice(&deterministic_bytes(213, 31));
        let mut one = fixed_encode_options(1);
        one.chunk_size = Some(128);
        let mut two = fixed_encode_options(2);
        two.chunk_size = Some(128);
        let (_in1, container1, summary1) = encode_test_file("det-w1", &data, one);
        let (_in2, container2, summary2) = encode_test_file("det-w2", &data, two);
        assert_eq!(summary1.worker_plan.workers, 1);
        assert_eq!(summary2.worker_plan.workers, 2);
        assert_eq!(summary1.chunk_count, 9);
        assert_eq!(
            fs::read(&container1).expect("read one-worker container"),
            fs::read(&container2).expect("read two-worker container"),
            "worker completion order must not affect the PIPRPARC wire bytes"
        );

        let decoded1 = test_path("det-dec-w1");
        let decoded2 = test_path("det-dec-w2");
        decode_test_file(&container1, &decoded1, fixed_decode_options(1)).expect("decode w1");
        decode_test_file(&container2, &decoded2, fixed_decode_options(2)).expect("decode w2");
        assert_eq!(fs::read(&decoded1).unwrap(), data);
        assert_eq!(fs::read(&decoded1).unwrap(), fs::read(&decoded2).unwrap());
    }

    #[test]
    fn raw_chunk_payload_is_bit_identical_to_canonical_cold_start_stream() {
        let data = compressible_text(512);
        let mut options = fixed_encode_options(1);
        options.chunk_size = Some(data.len() as u64);
        let (_input, container, _summary) = encode_test_file("bitexact", &data, options);
        let metadata = parse_container_metadata(&container).expect("parse bit-exact container");
        assert_eq!(metadata.entries.len(), 1);
        assert_eq!(metadata.entries[0].representation, Representation::Raw);
        let payload = read_container_payload(&container, &metadata, 0);

        let mut canonical = Vec::new();
        let (consumed, _report) = adaptive_encode_stream_with_feature_options_and_window(
            data.as_slice(),
            &mut canonical,
            true,
            test_features(),
            None,
            Some(data.len()),
        )
        .expect("canonical direct encode");
        assert_eq!(consumed, data.len());
        assert_eq!(
            payload, canonical,
            "PIPRPARC RAW chunk payload must be byte-identical to the canonical cold-start arithmetic stream"
        );
    }

    #[test]
    fn incompressible_chunk_uses_strict_store_fallback_and_roundtrips() {
        // Find a tiny deterministic high-entropy input whose RAW arithmetic
        // payload is strictly larger than plaintext.  Kraft's inequality makes
        // such inputs inevitable; searching the first few lengths avoids any
        // assumption about a particular model initialization byte bias.
        let scratch = test_path("store-candidate-scratch");
        let mut chosen = None;
        for len in [16usize, 32, 64, 128, 256, 512, 1024] {
            let candidate_data = pure_noise(len, 19);
            let encoded = compress_arithmetic_candidate(
                &candidate_data,
                Representation::Raw,
                0,
                &scratch,
                true,
                test_features(),
            )
            .expect("probe raw store fallback arithmetic length");
            if encoded.compressed_len > len {
                chosen = Some(candidate_data);
                break;
            }
        }
        let data = chosen.expect("no tiny deterministic input requires STORE fallback");
        let mut options = fixed_encode_options(1);
        options.chunk_size = Some(data.len() as u64);
        let (_input, container, _summary) = encode_test_file("store", &data, options);
        let metadata = parse_container_metadata(&container).expect("parse store container");
        assert_eq!(metadata.entries.len(), 1);
        assert_eq!(metadata.entries[0].representation, Representation::Store);
        assert_eq!(metadata.entries[0].compressed_len, data.len() as u32);
        assert_eq!(read_container_payload(&container, &metadata, 0), data);

        let decoded = test_path("store-decoded");
        decode_test_file(&container, &decoded, fixed_decode_options(1)).expect("decode store");
        assert_eq!(fs::read(&decoded).expect("read store decoded"), data);
    }

    #[test]
    fn explicit_e8e9_representation_uses_chunk_local_inverse() {
        let mut data = Vec::new();
        for i in 0..96usize {
            data.push(e8e9::CALL_OPCODE);
            data.extend_from_slice(&(i as u32).to_le_bytes());
            data.push((i * 17) as u8);
        }
        let transformed = e8e9::transformed_copy(&data, e8e9::Direction::Forward);
        assert_ne!(transformed, data);
        let output_path = test_path("e8-candidate-scratch");
        let candidate = compress_arithmetic_candidate(
            &transformed,
            Representation::E8e9Chunk,
            0,
            &output_path,
            true,
            test_features(),
        )
        .expect("encode custom E8E9 chunk candidate");
        let payload = fs::read(candidate.payload.path()).expect("read custom E8E9 payload");
        let mut canonical = Vec::new();
        adaptive_encode_stream_with_feature_options_and_window(
            transformed.as_slice(),
            &mut canonical,
            true,
            test_features(),
            None,
            Some(transformed.len()),
        )
        .expect("canonical direct E8E9-coded encode");
        assert_eq!(
            payload, canonical,
            "E8E9 chunk payload must be canonical bit-exact"
        );
        let container = test_path("e8-custom-container");
        write_custom_single_chunk_container(
            &container,
            data.len(),
            data.len(),
            Representation::E8e9Chunk,
            crc32c(&data),
            &payload,
        );
        let decoded = test_path("e8-custom-decoded");
        decode_test_file(&container, &decoded, fixed_decode_options(1))
            .expect("decode custom E8E9");
        assert_eq!(fs::read(&decoded).expect("read custom E8E9 decoded"), data);
    }

    #[test]
    fn explicit_pp41_representation_validates_bundle_and_inverse_length() {
        let mut text = Vec::new();
        for i in 0..32 {
            text.extend_from_slice(
                format!("function alpha_value_{i} beta_value gamma_value alpha_value_{i}\n")
                    .as_bytes(),
            );
        }
        let bundle = preproc::transform_ident512(&text).expect("PP41 forward bundle");
        assert!(bundle.len() < text.len());
        let output_path = test_path("pp41-candidate-scratch");
        let candidate = compress_arithmetic_candidate(
            &bundle,
            Representation::Pp41Ident512Chunk,
            0,
            &output_path,
            true,
            test_features(),
        )
        .expect("encode custom PP41 chunk candidate");
        let payload = fs::read(candidate.payload.path()).expect("read custom PP41 payload");
        let mut canonical = Vec::new();
        adaptive_encode_stream_with_feature_options_and_window(
            bundle.as_slice(),
            &mut canonical,
            true,
            test_features(),
            None,
            Some(bundle.len()),
        )
        .expect("canonical direct PP41-bundle encode");
        assert_eq!(
            payload, canonical,
            "PP41 chunk payload must be canonical bit-exact"
        );
        let container = test_path("pp41-custom-container");
        write_custom_single_chunk_container(
            &container,
            text.len(),
            bundle.len(),
            Representation::Pp41Ident512Chunk,
            crc32c(&text),
            &payload,
        );
        let decoded = test_path("pp41-custom-decoded");
        decode_test_file(&container, &decoded, fixed_decode_options(1))
            .expect("decode custom PP41");
        assert_eq!(fs::read(&decoded).expect("read custom PP41 decoded"), text);
    }

    #[test]
    fn exhaustive_and_filtered_candidate_policies_roundtrip_transform_capable_chunks() {
        let mut data = Vec::new();
        for i in 0..24 {
            data.extend_from_slice(
                format!("function alpha_{i} beta_{i} gamma alpha_{i}\n").as_bytes(),
            );
            data.push(e8e9::CALL_OPCODE);
            data.extend_from_slice(&(i as u32).to_le_bytes());
        }
        for policy in [CandidatePolicy::Exhaustive, CandidatePolicy::Filtered] {
            let mut options = fixed_encode_options(1);
            options.chunk_size = Some(256);
            options.candidate_policy = policy;
            let label = match policy {
                CandidatePolicy::Exhaustive => "cand-exhaustive",
                CandidatePolicy::Filtered => "cand-filtered",
                CandidatePolicy::RawStore => unreachable!(),
            };
            let (_input, container, _summary) = encode_test_file(label, &data, options);
            let decoded = test_path(&format!("{label}-decoded"));
            decode_test_file(&container, &decoded, fixed_decode_options(1))
                .expect("decode transform-candidate container");
            assert_eq!(fs::read(&decoded).expect("read candidate decode"), data);
        }
    }

    #[test]
    fn corruption_in_payload_table_header_end_and_length_is_rejected() {
        let data = compressible_text(600);
        let mut options = fixed_encode_options(1);
        options.chunk_size = Some(300);
        let (_input, container, _summary) = encode_test_file("corrupt-base", &data, options);
        let metadata = parse_container_metadata(&container).expect("parse corruption base");

        // Payload corruption: outer structure remains coherent, but the exact
        // compressed-range CRC must fail before arithmetic decode/output.
        let bad_payload = copy_container(&container, "corrupt-payload");
        let byte = fs::read(&bad_payload).expect("read payload corruption copy")
            [metadata.compressed_offsets[0] as usize]
            ^ 0x01;
        patch_bytes(&bad_payload, metadata.compressed_offsets[0], &[byte]);
        let out = test_path("corrupt-payload-output");
        let err = decode_test_file(&bad_payload, &out, fixed_decode_options(1))
            .expect_err("payload bitflip must reject");
        assert!(
            err.contains("compressed CRC mismatch"),
            "unexpected error: {err}"
        );
        assert!(!out.exists(), "failed decode must not expose an output");

        // Table corruption invalidates the table CRC.
        let bad_table = copy_container(&container, "corrupt-table");
        let table_crc_pos = metadata.header_len - 4;
        patch_bytes(&bad_table, table_crc_pos, &[0xff]);
        let err =
            parse_container_metadata(&bad_table).expect_err("table CRC corruption must reject");
        assert!(
            err.contains("table CRC mismatch"),
            "unexpected error: {err}"
        );

        // Fixed-header corruption is strict even when lengths still parse.
        let bad_header = copy_container(&container, "corrupt-header");
        patch_bytes(&bad_header, 9, &[1]);
        let err = parse_container_metadata(&bad_header).expect_err("nonzero flags must reject");
        assert!(err.contains("flags"), "unexpected error: {err}");

        // Trailing bytes and truncation are both malformed, not silently ignored.
        let mut trailing_bytes = fs::read(&container).expect("read base for trailing");
        trailing_bytes.push(0);
        let trailing = test_path("corrupt-trailing");
        fs::write(&trailing, trailing_bytes).expect("write trailing corruption");
        let err = parse_container_metadata(&trailing).expect_err("trailing byte must reject");
        assert!(err.contains("trailing bytes"), "unexpected error: {err}");

        let mut truncated_bytes = fs::read(&container).expect("read base for truncation");
        truncated_bytes.pop();
        let truncated = test_path("corrupt-truncated");
        fs::write(&truncated, truncated_bytes).expect("write truncated corruption");
        let err = parse_container_metadata(&truncated).expect_err("truncation must reject");
        assert!(err.contains("truncated"), "unexpected error: {err}");

        // A semantically wrong plaintext CRC with a corrected table CRC proves
        // validation goes beyond the outer table checksum.
        let bad_plain_crc = copy_container(&container, "corrupt-plaintext-crc");
        let table_start = (PARC_FIXED_HEADER_LEN + metadata.model_meta.len()) as u64;
        let crc_pos = table_start + 12;
        let old = fs::read(&bad_plain_crc).expect("read plaintext CRC copy")[crc_pos as usize];
        patch_bytes(&bad_plain_crc, crc_pos, &[old ^ 1]);
        refresh_table_crc(&bad_plain_crc, &metadata);
        let out = test_path("corrupt-plaintext-crc-output");
        let err = decode_test_file(&bad_plain_crc, &out, fixed_decode_options(1))
            .expect_err("plaintext CRC mismatch must reject");
        assert!(
            err.contains("plaintext CRC mismatch"),
            "unexpected error: {err}"
        );
        assert!(!out.exists());
    }

    #[test]
    fn strict_structure_rejects_uniform_length_and_zero_length_violations() {
        let data = compressible_text(512);
        let mut options = fixed_encode_options(1);
        options.chunk_size = Some(256);
        let (_input, container, _summary) = encode_test_file("strict-base", &data, options);
        let metadata = parse_container_metadata(&container).expect("parse strict base");
        let table_start = PARC_FIXED_HEADER_LEN + metadata.model_meta.len();

        // Change chunk zero's uncompressed length but restore table CRC: the
        // uniform-class formula itself must reject the semantically invalid table.
        let bad_uniform = copy_container(&container, "strict-bad-uniform");
        patch_bytes(&bad_uniform, table_start as u64, &127u32.to_be_bytes());
        refresh_table_crc(&bad_uniform, &metadata);
        let err =
            parse_container_metadata(&bad_uniform).expect_err("uniform violation must reject");
        assert!(
            err.contains("uniform chunk length mismatch"),
            "unexpected error: {err}"
        );

        // Zero compressed length is forbidden even if the table checksum is correct.
        let bad_zero = copy_container(&container, "strict-bad-zero");
        patch_bytes(&bad_zero, (table_start + 8) as u64, &0u32.to_be_bytes());
        refresh_table_crc(&bad_zero, &metadata);
        let err =
            parse_container_metadata(&bad_zero).expect_err("zero compressed length must reject");
        assert!(
            err.contains("zero compressed length"),
            "unexpected error: {err}"
        );

        // Irregular class cannot carry a nominal length.
        let bad_irregular = copy_container(&container, "strict-bad-irregular");
        patch_bytes(&bad_irregular, 10, &[CHUNK_CLASS_IRREGULAR]);
        let err = parse_container_metadata(&bad_irregular)
            .expect_err("irregular/nominal conflict must reject");
        assert!(
            err.contains("uniform chunk count mismatch")
                || err.contains("uniform chunk length mismatch")
                || err.contains("irregular"),
            "unexpected error: {err}"
        );
    }
}
