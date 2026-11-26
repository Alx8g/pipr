use std::env;
use std::fs;
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use pipr::balance_experts::{BALANCE_ALL, BALANCE_OFF};
use pipr::chunked::{CandidatePolicy, ChunkPolicy, ParcDecodeOptions, ParcEncodeOptions};
use pipr::diet_mixer::DietProfile;
use pipr::domainkey_experts::{DOMAINKEY_ALL, DOMAINKEY_OFF};
use pipr::fixed::{
    adaptive_decode_stream_with_feature_options_and_window,
    adaptive_encode_stream_with_feature_options_and_window,
    adaptive_encode_stream_with_feature_options_and_window_costdiag, FixedFeatureOptions,
    COPYPOST_FULL, COPYPOST_OFF, COPYPOST_SIMPLE, CP_AB_NO_EVIDENCE, CROWN2_ALL, CROWN2_DBLIND,
    CROWN2_DBLIND3, CROWN2_KNOWN, CROWN2_MIXER2L, CROWN2_WMATCHBIG, CROWN2_WORDIND,
    CROWN2_WORDMATCH, INFOMASS_OFF, INFOMASS_PRESET36, SSE13_HETERO_STAGE_BITS, SSE13_QBITS,
    SSE13_UNIFORM_STAGE_BITS, SSE_CASCADE_CANONICAL_QBITS, SSE_CASCADE_PRESET_STAGE_BITS,
    SUBSHADOW_CANONICAL, SUBSHADOW_OFF,
};
use pipr::numcol_experts::{NUMCOL_ALL, NUMCOL_OFF};
use pipr::osdbrow_experts::OSDBROW_CANONICAL_MASK;
use pipr::record_experts::{SAOSPEC_ALL, SAOSPEC_OFF};
use pipr::synskel_experts::{SYNSKEL_CANONICAL, SYNSKEL_OFF, SYNSKEL_RAW_MAX_MODE};
use pipr::text_experts::TEXT_ALL;
use pipr::u16res_experts::{XRAY2D_CANONICAL_MASK, XRAY2D_OFF};
use pipr::utf8_experts::{UTF8_ALL, UTF8_OFF};
use pipr::wikictx_experts::WIKI_ALL;
use pipr::zipstruct_experts::{ZIPSTRUCT_ALL, ZIPSTRUCT_OFF};

const MAGIC: &[u8; 4] = b"PIPR";
const VERSION_LEGACY: u8 = 1;
const VERSION_GRAND: u8 = 2;
const VERSION_CROWN2: u8 = 3;
// Wire container version 5: the fixed-layout extension-registry container
// introduced for grand-v8.  Wire version 4 is deliberately unassigned:
// grand-v4 itself remained wire version 3, so allocating 4 now would suggest
// a historical layout that never existed.
const VERSION_REGISTRY: u8 = 5;
const CODEC_FIXED_DIRECT: u8 = 1;
const CODEC_FIXED_GRAND: u8 = 2;
const HEADER_LEN: usize = 16;

// Unified 16-bit feature flag word, stored little-endian in header bytes 6..7
// for version-2/codec-2 files.  Bits 0..3 deliberately retain the exact p25
// zoo32/match/align meanings, so p25 streams with byte7=0 decode under the
// unified layout.  Bits 5..11 are the p26 text ablation mask and bits 12..13
// are the validated p19 confidence-skip margin code.  Bit 14 is the grand-v3
// PPMD escape-cascade feature; bit 15 is the level-namespace marker.
const FLAG_ZOO32: u16 = 1 << 0;
const FLAG_MATCH: u16 = 1 << 1;
const FLAG_ALIGN4: u16 = 1 << 2;
const FLAG_ALIGN16: u16 = 1 << 3;
const FLAG_SSE: u16 = 1 << 4;
const TEXT_SHIFT: u16 = 5;
const TEXT_MASK_FLAGS: u16 = 0x7f << TEXT_SHIFT;
const CONFSKIP_SHIFT: u16 = 12;
const CONFSKIP_MASK_FLAGS: u16 = 0x3 << CONFSKIP_SHIFT;
const CONFSKIP_64_CODE: u16 = 1;
const CONFSKIP_128_CODE: u16 = 2;
const FLAG_PPMD: u16 = 1 << 14;
// CENTRAL EXTENSION REGISTRY.  All extension bits must be allocated here,
// never in branch-local headers.  The registry has three generations:
//
// byte8 (version-3 original extension byte):
//        0x01 crown2 wordmatch, 0x02 crown2 dblind, 0x04 crown2 wordind,
//        0x08 crown2 mixer2l, 0x10 crown2 dblind3, 0x20 big wordmatch,
//        0x40 diet2 geometry (EXT_DIET2), 0x80 grand-v5 extension escape.
// byte9 (grand-v5..v7 feature byte, present in version-3 only when byte8
//        bit 0x80 is set): 0x01 copypost full posterior marginalization,
//        0x02 RMSProp-preconditioned mixer,
//        0x04 canonical generic-text cold-start prior,
//        0x08 information-mass preset 36 (grand-v6),
//        0x10 wiki structural contexts mask7 (grand-v6),
//        0x20 small-geometry SSE cascade + decay0.95 (grand-v6),
//        0x40 T3 copy indel/reanchor recovery (grand-v7),
//        0x80 CM2 confidence-shaped secondary inputs (grand-v7).
//
// byte9 is now FULL.  It cannot be chained by reusing one of its bits or the
// all-ones value as an escape: every bit is already meaningful and the
// all-bits-set combination is representable by the v7 encoder (the optional
// text prior is orthogonal to the other seven features).  Any such "escape"
// would reinterpret a valid pre-v8 stream.  grand-v8 therefore uses a new
// wire container, VERSION_REGISTRY=5, rather than an ambiguous byte9 escape.
//
// VERSION_REGISTRY fixed 16-byte layout:
//   bytes 0..3   magic "PIPR"
//   byte  4      wire version 5
//   byte  5      codec id 2 (fixed-grand model family)
//   bytes 6..7   unchanged little-endian grand feature word
//   byte  8      byte8 registry above; bit 0x80 is mandatory because byte9
//                is physically present in this container generation
//   byte  9      byte9 registry above (all v5..v7 bits, possibly zero)
//   byte 10      grand-v8+ feature byte, registry below
//   bytes 11..15 arithmetic-decoded length, 40-bit big-endian
//                (final plaintext length when byte10 PP41 is clear;
//                transformed PP41 bundle length when it is set)
//
// byte10 (grand-v8+ registry feature byte), canonical allocations:
//        0x01 PPMD-confidence-conditioned final-mixer rows (confrows),
//        0x02 SparseMatchModel-lite masked matches 0xDF+0x0F,
//        0x04 RecordModel-lite adaptive-period columnar experts,
//        0x08 PP41 reversible preprocessing selection metadata (grand-v9),
//        0x10 pos2lite-83 packed positional experts (grand-v10),
//        0x20 reduced deterministic DMC forest, canonical 2^19-node geometry,
//        0x40 numeric umbrella (fixed-point LMS + hand extrapolation specialists),
//        0x80 chained-extension escape.
//
// byte10 0x08 is unlike the model bits: it is try-both selection metadata.
// When it is clear, bytes 11..15 are the plaintext length and the stream is
// the exact raw-model candidate (unless chained E8E9/STORE selection says
// otherwise).  When it is set, bytes 11..15 are the arithmetic-decoded PP41
// bundle length and decode must invert that self-describing bundle before
// producing plaintext.
//
// byte16 (the first chained-extension byte, physically at zero-based offset 16
// when byte10 bit 0x80 is set) is the grand-v12 registry:
//        0x01 p82 substitution-shadow copy continuation, canonical conservative
//            mode only;
//        0x02 p87 causal DMC/copy-conflict gate, valid only together with the
//            byte10 DMC bit and the canonical copypost-full model;
//        0x04 p79/grand-v11 E8E9 x86 branch preprocessing selection metadata.
//            This is a preprocessing selection bit, not model state.  It is
//            mutually exclusive with byte10 PP41 and byte16 STORE selection and
//            is length-preserving, so bytes 11..15 remain the plaintext length;
//        0x08 LINECAP passenger umbrella: LINEMODEL-lite plus CAPSTATE-lite;
//        0x10 GAPXWORD passenger umbrella: GAPJOINT-lite plus XWORD-lite;
//        0x20 XMLTYPE passenger umbrella: XMLATTR2 plus TYPESTREAM2-lite;
//        0x40 STORE selection metadata.  STORE is mutually exclusive with PP41
//            and E8E9; bytes 11..15 are plaintext length and the payload is
//            exactly that many literal bytes with no arithmetic coder/model;
//        0x80 further-chain marker: byte17 is physically present.
// The three text bits are passenger umbrellas because the branch-local
// subfeature allocations collided (0x04/0x08, and two independent claims to
// 0x10/0x20).  Partial subfeature combinations remain raw-research-only.
// The chained byte follows the fixed 16-byte base header before the payload;
// the decoded/stored length remains in bytes 11..15.  No pre-p82 encoder emits
// byte10 0x80, so old streams cannot be reinterpreted.
//
// byte17 (the second chained-extension byte, physically at zero-based offset
// 17 when byte16 bit 0x80 is set) is the grand-v13 registry:
//        0x01 SYNSKEL canonical mode 3;
//        0x02 BALANCE full canonical mask 15;
//        0x04 UTF8 full canonical mask 15;
//        0x08 SSE cascade q4 heterogeneous widths 12/14/12;
//        0x10 SSE cascade q4 uniform widths 15/15/15;
//        0x20 p134 sleeping u16 sample-domain residual experts;
//        0x40 p145 sleeping XRAY2D raster GAP/folded residual experts;
//        0x80 further-chain marker: byte18 is physically present.
// The two SSE bits are mutually exclusive generation-select metadata.  Their
// absence with byte9 EXT5_SSEGEOM preserves the exact pre-v13 q5/15/15/15
// cascade; either set bit requires that same byte9 cascade feature.  The
// passenger bits centrally reassign colliding branch-local claims: p103 and
// p104 both used byte16 0x08 on a v11 base, while p102 used byte16 0x40.
// Partial SYNSKEL modes and BALANCE/UTF8 masks remain raw-research-only.
//
// The version-5 container spends eight length bits to make room for byte10
// while keeping the fixed header at 16 bytes; the optional chained byte is
// present only for features/selection metadata that need it.  The resulting
// 1 TiB-1 arithmetic-decoded-length limit is far beyond the
// benchmark scale and far beyond what the deliberately unbounded canonical
// match history can practically address; legacy unescaped and byte9-escaped
// streams retain their original 56/48-bit length interpretation exactly.  When
// no byte10 feature is enabled the encoder continues to write the older
// byte9-escaped version-3 container, preserving bit-exact v5/v6/v7
// compatibility streams.  PP41 is deliberately allocated here rather than in
// byte9 because byte9 bits 0x40/0x80 already mean grand-v7 reanchor/CM2:
// setting byte10 0x08 never reinterprets a pre-v9 stream.
//
// EXT_DIET2 resolves the p33/grand-v3 bit-14 collision.  The byte8 0x80 escape
// was reserved-and-rejected in every valid grand-v4 stream, so using it could
// not collide with existing anchors.  Codec id 3 is deliberately not used by
// the registry line: p45-precond and p42-PIPC both experimentally claimed it,
// so codec3 remains reserved for the future hardened PIPC container line.
const EXT_DIET2: u8 = 0x40;
const EXT_V5_MORE: u8 = 0x80;
const EXT_KNOWN: u8 = CROWN2_KNOWN | EXT_DIET2 | EXT_V5_MORE;
const EXT5_COPYPOST: u8 = 0x01;
const EXT5_PRECOND: u8 = 0x02;
const EXT5_TEXTPRIOR: u8 = 0x04;
const EXT5_INFOMASS: u8 = 0x08;
const EXT5_WIKICTX: u8 = 0x10;
const EXT5_SSEGEOM: u8 = 0x20;
const EXT5_REANCHOR: u8 = 0x40;
const EXT5_CM2CONF: u8 = 0x80;
const EXTV8_CONFROWS_PPMD: u8 = 0x01;
const EXTV8_SPARSEMATCH: u8 = 0x02;
const EXTV8_RECORD: u8 = 0x04;
const EXTV8_PP41: u8 = 0x08;
const EXTV8_POS2LITE: u8 = 0x10;
const EXTV8_DMC: u8 = 0x20;
const EXTV8_NUMERIC: u8 = 0x40;
const EXTV8_FUTURE_ESCAPE: u8 = 0x80;
// First chained-extension byte, physically immediately after the fixed
// 16-byte VERSION_REGISTRY header when byte10 bit 0x80 is set.  grand-v12
// uses passenger-umbrella bits for the three text families: the independent
// branch-local sub-bit allocations collided with one another and with E8E9,
// while the composition unit being integrated (and measured pairwise) is the
// passenger family.  STORE and E8E9 are representation-selection metadata,
// not model features.  Bit 0x80 is the byte17-present chain marker; no valid
// pre-v13 encoder could emit it because v12 rejected the bit.
const EXTC_SUBSHADOW: u8 = 0x01;
const EXTC_DMC_COPY_GATE: u8 = 0x02;
const EXTC_E8E9: u8 = 0x04;
const EXTC_LINECAP: u8 = 0x08;
const EXTC_GAPXWORD: u8 = 0x10;
const EXTC_XMLTYPE: u8 = 0x20;
const EXTC_STORE: u8 = 0x40;
const EXTC_MORE: u8 = 0x80;
const EXTC_KNOWN: u8 = EXTC_SUBSHADOW
    | EXTC_DMC_COPY_GATE
    | EXTC_E8E9
    | EXTC_LINECAP
    | EXTC_GAPXWORD
    | EXTC_XMLTYPE
    | EXTC_STORE;

// Second chained-extension byte (physical byte17), present when byte16 bit
// 0x80 is set.  grand-v13 centrally reassigns the colliding branch-local
// SYNSKEL/BALANCE claims here because byte16 is full in canonical v12.  UTF8's
// branch-local 0x40 likewise collided with STORE and is remapped.  The two q4
// SSE geometry bits are mutually exclusive generation-select metadata.
const EXTC2_SYNSKEL: u8 = 0x01;
const EXTC2_BALANCE: u8 = 0x02;
const EXTC2_UTF8: u8 = 0x04;
const EXTC2_SSE_Q4HETERO: u8 = 0x08;
const EXTC2_SSE_Q4UNIFORM: u8 = 0x10;
const EXTC2_U16RES: u8 = 0x20;
const EXTC2_XRAY2D: u8 = 0x40;
const EXTC2_MORE: u8 = 0x80;
const EXTC2_KNOWN: u8 = EXTC2_SYNSKEL
    | EXTC2_BALANCE
    | EXTC2_UTF8
    | EXTC2_SSE_Q4HETERO
    | EXTC2_SSE_Q4UNIFORM
    | EXTC2_U16RES
    | EXTC2_XRAY2D;

// Third chained-extension byte (physical byte18), present only when byte17
// bit 0x80 is set.  grand-v14 allocated the low three bits as the central
// reconciliation of sibling p144/p145 byte17-0x40 collisions plus the v12-era
// DOMAINKEY port.  grand-v15 extends the same byte rather than chaining
// byte19: the colliding p143/p158, p150, and p149 branch-local byte17-0x40
// claims are centrally remapped here.
const EXTC3_NUMCOL: u8 = 0x01;
const EXTC3_DOMAINKEY: u8 = 0x02;
const EXTC3_PRECOND_STRIDE4: u8 = 0x04;
const EXTC3_OSDBROW: u8 = 0x08;
const EXTC3_SAOSPEC: u8 = 0x10;
const EXTC3_ZIPSTRUCT: u8 = 0x20;
const EXTC3_MORE: u8 = 0x80;
const EXTC3_KNOWN: u8 = EXTC3_NUMCOL
    | EXTC3_DOMAINKEY
    | EXTC3_PRECOND_STRIDE4
    | EXTC3_OSDBROW
    | EXTC3_SAOSPEC
    | EXTC3_ZIPSTRUCT;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PreprocContainer {
    None,
    Pp41,
    E8e9,
    Store,
}

impl PreprocContainer {
    fn label(self) -> &'static str {
        match self {
            PreprocContainer::None => "raw-selected",
            PreprocContainer::Pp41 => "pp41",
            PreprocContainer::E8e9 => "e8e9",
            PreprocContainer::Store => "store",
        }
    }
}
const EXTV8_KNOWN: u8 = EXTV8_CONFROWS_PPMD
    | EXTV8_SPARSEMATCH
    | EXTV8_RECORD
    | EXTV8_PP41
    | EXTV8_POS2LITE
    | EXTV8_DMC
    | EXTV8_NUMERIC;
const CANONICAL_POS2LITE_SPEC: u8 = 83;
const CANONICAL_DMC_NODE_BITS: u8 = 19;
const EXT5_KNOWN: u8 = EXT5_COPYPOST
    | EXT5_PRECOND
    | EXT5_TEXTPRIOR
    | EXT5_INFOMASS
    | EXT5_WIKICTX
    | EXT5_SSEGEOM
    | EXT5_REANCHOR
    | EXT5_CM2CONF;
const CANONICAL_TEXT_PRIOR_MODE: u8 = 7;
// Bit 15 marks the legacy numeric compression-level namespace.  Level streams
// are always version-2 and never carry grand-v4 extended features.
const LEVEL_FLAG: u16 = 1 << 15;
const LEVEL_VALUE_MASK: u16 = !LEVEL_FLAG;
const KNOWN_FLAGS: u16 = FLAG_ZOO32
    | FLAG_MATCH
    | FLAG_ALIGN4
    | FLAG_ALIGN16
    | FLAG_SSE
    | TEXT_MASK_FLAGS
    | CONFSKIP_MASK_FLAGS
    | FLAG_PPMD;

// Compatibility namespace for p21's experimental version-1/codec-2 SSE-only
// files.  New grand-v3 files are never written in that ambiguous form.
const LEGACY_SSE_FLAG_ZOO32: u8 = 1;
const LEGACY_SSE_FLAG_SSE: u8 = 2;

const USAGE: &str = "usage:
  pipr c [--level 1..9] [--zoo32|--no-zoo32] [--match|--no-match] [--align|--no-align] [--align4|--no-align4] [--align16|--no-align16] [--sse|--no-sse] [--textmask N|--no-text] [--confskip 64|128|--no-confskip] [--ppmd|--no-ppmd] [--wordmatch|--dblind|--wordind|--mixer2l|--dblind3|--crown2|--no-crown2] [--diet2|--no-diet2] [--copypost off|simple|full|--no-copypost] [--cp-ablate N] [--precond|--no-precond] [--precond-stride N] [--text-prior 0|7] [--auto-text-prior] [--infomass 36|--no-infomass] [--wikictx 7|--no-wikictx] [--decay95|--no-decay95] [--sse-cascade-geom N|--no-sse-cascade] [--sse-cascade-qbits N|--sse-cascade-stage-bits A[,B[,C]]|--ssegeom12|--ssegeom13|--no-ssegeom13] [--reanchor|--no-reanchor] [--cm2conf|--no-cm2conf] [--subshadow|--no-subshadow] [--confrows-ppmd|--no-confrows-ppmd] [--sparsematch|--no-sparsematch] [--record|--no-record] [--pos2lite N|--no-pos2lite] [--dmc|--no-dmc] [--dmcgate|--no-dmcgate] [--dmc-geom N] [--synskel N|--no-synskel] [--balance|--balancemask N|--no-balance] [--utf8|--utf8mask N|--no-utf8] [--u16res|--no-u16res] [--xray2d|--no-xray2d] [--xray2d-mask N] [--numcol|--numcolmask N|--no-numcol] [--domainkey|--domainkeymask N|--no-domainkey] [--osdbrow|--osdbrow-lanes N|--no-osdbrow] [--saospec|--saospecmask N|--no-saospec] [--zipstruct|--zipstructmask N|--no-zipstruct] [--numeric|--no-numeric] [--numeric-lms|--no-numeric-lms] [--numeric-hand|--no-numeric-hand] [--linemodel|--no-linemodel] [--capstate|--no-capstate] [--linecap|--no-linecap] [--gapjoint|--no-gapjoint] [--xword|--no-xword] [--gapxword|--no-gapxword] [--xmlattr2|--no-xmlattr2] [--typestream2|--no-typestream2] [--xmltype|--no-xmltype] [--preproc|--no-preproc] [--e8e9|--no-e8e9] [--cand-threads 1|2|3] [--costdiag] [--grand|--legacy] [--raw] [--match-window N] [--parallel [N]|--threads N] [--chunk-policy fixed|balanced|throughput] [--chunk-size N[KiB|MiB]] [--candidate-policy raw-store|filtered|exhaustive] [--parallel-memory-mib N] [--worker-memory-mib N] [--parallel-reserve-mib N] <input> <output>
  pipr d [same model options] [--raw --length N] [--parallel [N]|--threads N] [--extract-chunk N] <input> <output>

Default files are self-describing grand-v15 streams: grand-v14 plus sleeping
OSDBROW, SAOSPEC, and ZIPSTRUCT structured-domain experts, with independent
try-both PP41 and E8E9 preprocessing candidates.  Use the matching
--no-* ablations or --precond-stride 1 for exact earlier-generation reproduction.
encoder compresses the raw input, the cap-512 identifier-substitution bundle,
and (unless --no-e8e9) the length-preserving x86 E8/E9 branch-transformed
form, then emits the smallest self-describing candidate.  Ties select raw,
then PP41.  RecordModel-lite remains wired but default-off as a binary-domain
specialist, as are the p73 numeric families.  The version-5 registry container
is emitted whenever a byte10 feature is enabled.  In that container byte8 bit
0x80 remains the byte9-present marker, byte9 carries the v5..v7 registry,
byte10 carries the v8+ registry, and bytes 11..15 a 40-bit arithmetic-decoded
length.  When byte10 bit 0x08 is set that length is the PP41 bundle length;
otherwise it is the final plaintext length (E8E9 is length-preserving).  The
first chained byte at physical offset 16 carries 0x01 subshadow, 0x02 dmcgate,
and 0x04 E8E9 selection.  Use --no-subshadow --no-dmcgate --no-e8e9 for exact
grand-v10; add --no-pos2lite --no-dmc for exact grand-v9 and add --no-preproc
for exact grand-v8.  Adding --no-confrows-ppmd --no-sparsematch
--no-record reproduces exact grand-v7; with all byte10 features off,
unextended and byte9-escaped grand-v7/v6/v5/v4/v3/v2/legacy streams decode
exactly.  Use --no-reanchor --no-cm2conf for exact grand-v6; adding
--no-infomass --no-wikictx --no-decay95 --no-sse-cascade reproduces exact
grand-v5; adding --copypost off --no-precond reproduces exact grand-v4;
--no-crown2 --no-diet2 reproduces grand-v3; adding --no-ppmd reproduces
grand-v2.  --level 1..9 selects the legacy speed/ratio ladder exactly (level
9 is grand-v2, not the v8 default) and implicitly disables preprocessing.
--raw research streams do not use preprocessing because they are not
self-describing.  --match-window N is a non-canonical experiment accepted only
with --raw; windowed raw encode/decode invocations must use the same N.
--cand-threads N is a pure encode-time scheduling control: the raw, PP41, and
E8E9 candidates are independent complete encodings whose compressed outputs do
not depend on execution order or concurrency, so N never changes the emitted
stream.  1 forces the historical sequential schedule, while 2 or 3 overlap the
candidate encodes on that many threads.  Without the flag, inputs up to 32 MiB
use 3 threads and larger inputs use 1, because parallel candidates multiply
peak memory by the thread count.

PIPRPARC parallel chunked containers are strictly opt-in: `pipr c --parallel`
(or --threads N) emits the distinct PIPRPARC v1 outer format.  Chunking uses
the balanced adaptive policy unless --chunk-policy/--chunk-size is given;
--candidate-policy selects raw-store, filtered, or exhaustive per-chunk
RAW/STORE/E8E9/PP41 evaluation.  `pipr d` detects PIPRPARC by magic, decodes
sequentially by default, uses independent workers with --parallel, and
--extract-chunk N performs front-table random access of one chunk.  Canonical
single-stream encode/decode remains the default when --parallel is absent.";

struct Args {
    mode: String,
    input: String,
    output: String,
    raw: bool,
    zoo32: bool,
    features: FixedFeatureOptions,
    length: Option<usize>,
    history_window: Option<usize>,
    level: Option<u8>,
    auto_text_prior: bool,
    text_prior_explicit: bool,
    preproc: bool,
    e8e9: bool,
    costdiag: bool,
    cand_threads: Option<usize>,
    parallel: bool,
    parallel_threads: Option<usize>,
    chunk_policy: ChunkPolicy,
    chunk_size: Option<u64>,
    candidate_policy: CandidatePolicy,
    parallel_memory_mib: Option<u64>,
    worker_memory_mib: Option<u64>,
    parallel_reserve_mib: u64,
    extract_chunk: Option<usize>,
}

/// Input-length ceiling for the automatic parallel-candidate policy.  At or
/// below this size the raw/PP41/E8E9 candidate encodes run concurrently (one
/// thread each, three total); above it they run sequentially exactly as the
/// pre-PARCAND encoder did.  Candidate outputs are pure functions of the input
/// bytes and selection consumes only their lengths, so this value can never
/// change the emitted stream; it only trades wall time for peak memory.
/// `--cand-threads` overrides the policy in both directions.
const CAND_PARALLEL_MAX_INPUT: usize = 32 * 1024 * 1024;

fn parse_confskip(value: &str) -> Result<u16, String> {
    let parsed = value
        .parse::<u16>()
        .map_err(|_| "--confskip must be one of 0, 64, or 128".to_string())?;
    match parsed {
        0 | 64 | 128 => Ok(parsed),
        _ => Err("--confskip must be one of 0, 64, or 128".to_string()),
    }
}

fn parse_copypost(value: &str) -> Result<u8, String> {
    match value {
        "off" | "0" => Ok(COPYPOST_OFF),
        "simple" | "1" => Ok(COPYPOST_SIMPLE),
        "full" | "2" => Ok(COPYPOST_FULL),
        _ => Err("--copypost must be one of off, simple, or full".to_string()),
    }
}

fn parse_byte_size(value: &str, flag: &str) -> Result<u64, String> {
    let lower = value.trim().to_ascii_lowercase();
    let multipliers: [(&str, u64); 6] = [
        ("kib", 1024),
        ("mib", 1024 * 1024),
        ("gib", 1024 * 1024 * 1024),
        ("k", 1024),
        ("m", 1024 * 1024),
        ("g", 1024 * 1024 * 1024),
    ];
    for (suffix, multiplier) in multipliers {
        if let Some(number) = lower.strip_suffix(suffix) {
            let parsed = number.parse::<u64>().map_err(|_| {
                format!("{flag} must be a positive byte size, optionally suffixed KiB/MiB/GiB")
            })?;
            return parsed
                .checked_mul(multiplier)
                .filter(|&x| x != 0)
                .ok_or_else(|| format!("{flag} byte size overflows or is zero"));
        }
    }
    lower
        .parse::<u64>()
        .ok()
        .filter(|&x| x != 0)
        .ok_or_else(|| {
            format!("{flag} must be a positive byte size, optionally suffixed KiB/MiB/GiB")
        })
}

fn mib_to_bytes(value: u64, flag: &str) -> Result<u64, String> {
    value
        .checked_mul(1024 * 1024)
        .ok_or_else(|| format!("{flag} is too large"))
}

fn parse_diet(value: &str) -> Result<DietProfile, String> {
    match value {
        "full" => Ok(DietProfile::Full),
        "max8" => Ok(DietProfile::Max8),
        "max4" => Ok(DietProfile::Max4),
        "low2" => Ok(DietProfile::Low2),
        _ => Err("--diet must be one of full, max8, max4, or low2".to_string()),
    }
}

/// Curated compression levels.  Unlike the independent grand feature flags,
/// these include substrate-shape choices (memory-diet depth, copy-expert
/// orders/associativity/backward scan, and SSE lane count).  The numeric level
/// is therefore part of the bitstream metadata.
fn level_features(level: u8) -> Result<(bool, FixedFeatureOptions), String> {
    if !(1..=9).contains(&level) {
        return Err("--level must be an integer in 1..=9".into());
    }
    let zoo32 = true;
    let mut f = FixedFeatureOptions::legacy();
    f.match_model = true;
    f.conf_skip_margin = 128;
    match level {
        // Fast substrate: dense order-2 memory diet plus order-4/6 copy
        // experts, two-way match tables, and a backward-extension cap of 16.
        1 | 2 | 3 => {
            f.diet_profile = DietProfile::Low2;
            f.match_orders = 3;
            f.match_backward_cap = 16;
            f.match_ways = 2;
            f.sse_variant = 3;
            f.sse = level != 1;
            f.text_mask = if level == 3 { 1 } else { 0 };
        }
        // Sparse order-4 memory diet.  Level 5 adds the order-8 copy expert.
        4 | 5 => {
            f.diet_profile = DietProfile::Max4;
            f.match_orders = if level == 4 { 3 } else { 7 };
            f.match_backward_cap = 16;
            f.match_ways = 2;
            f.sse = true;
            f.sse_variant = 3;
        }
        // Sparse order-4/8 memory diet with the canonical three-order copy set.
        6 => {
            f.diet_profile = DietProfile::Max8;
            f.match_orders = 7;
            f.match_backward_cap = 16;
            f.match_ways = 2;
            f.sse = true;
            f.sse_variant = 0;
        }
        // Canonical full memory diet and copy substrate, without structure or
        // text experts.  This is the fastest full-context operating point.
        7 => {
            f.diet_profile = DietProfile::Full;
            f.match_orders = 7;
            f.match_backward_cap = 64;
            f.match_ways = 4;
            f.sse = true;
            f.sse_variant = 0;
        }
        // Full substrate plus positional/alignment experts and the dominant
        // current-token text expert.
        8 => {
            f = FixedFeatureOptions::grand_v2();
            f.text_mask = 1;
            f.conf_skip_margin = 128;
        }
        // Exact full grand-v2 default composition.
        9 => {
            f = FixedFeatureOptions::grand_v2();
        }
        _ => unreachable!(),
    }
    Ok((zoo32, f))
}

fn parse_sse_cascade_stage_bits(value: &str) -> Result<[u8; 3], String> {
    if matches!(value, "preset" | "default" | "canonical" | "v12") {
        return Ok(SSE_CASCADE_PRESET_STAGE_BITS);
    }
    let parts: Vec<&str> = value.split(',').collect();
    if parts.is_empty() || parts.len() > 3 {
        return Err("SSE cascade stage widths must be one to three comma-separated values".into());
    }
    let mut out = SSE_CASCADE_PRESET_STAGE_BITS;
    for (i, part) in parts.iter().enumerate() {
        let width = part
            .trim()
            .parse::<u8>()
            .map_err(|_| "SSE cascade stage widths must be integers in 6..=16".to_string())?;
        if !(6..=16).contains(&width) {
            return Err("SSE cascade stage widths must be integers in 6..=16".into());
        }
        out[i] = width;
    }
    Ok(out)
}

fn parse_sse_cascade_qbits(value: &str) -> Result<u8, String> {
    let parsed = value
        .parse::<u8>()
        .map_err(|_| "SSE cascade qbits must be an integer in 2..=6".to_string())?;
    if !(2..=6).contains(&parsed) {
        return Err("SSE cascade qbits must be an integer in 2..=6".into());
    }
    Ok(parsed)
}

fn sse13_geometry_bit(features: FixedFeatureOptions) -> Result<u8, String> {
    if features.sse_cascade_geometry == 0 {
        // The shape controls are inert when the cascade itself is disabled.
        // In particular --no-sse-cascade remains a valid one-flag ablation of
        // the grand-v13 default and needs no shape override.
        return Ok(0);
    }
    if features.sse_cascade_geometry == 2
        && features.sse_cascade_qbits == SSE_CASCADE_CANONICAL_QBITS
        && features.sse_cascade_stage_bits == SSE_CASCADE_PRESET_STAGE_BITS
    {
        return Ok(0);
    }
    if features.sse_cascade_geometry == 2 && features.sse_cascade_qbits == SSE13_QBITS {
        if features.sse_cascade_stage_bits == SSE13_HETERO_STAGE_BITS {
            return Ok(EXTC2_SSE_Q4HETERO);
        }
        if features.sse_cascade_stage_bits == SSE13_UNIFORM_STAGE_BITS {
            return Ok(EXTC2_SSE_Q4UNIFORM);
        }
    }
    Err("noncanonical SSE cascade widths/qbits are raw-research-only; use --raw with explicit matching geometry on decode".into())
}

fn validate_dmc_copy_gate(features: &FixedFeatureOptions) -> Result<(), String> {
    if !features.dmc_copy_gate {
        return Ok(());
    }
    if !features.dmc {
        return Err("--dmcgate requires the canonical DMC forest (--dmc)".into());
    }
    if !features.match_model
        || features.copypost_mode != COPYPOST_FULL
        || features.copypost_ablate != CP_AB_NO_EVIDENCE
    {
        return Err(
            "--dmcgate requires the canonical copypost-full model with --cp-ablate 4".into(),
        );
    }
    Ok(())
}

fn parse_args() -> Result<Args, String> {
    let mut positional = Vec::new();
    let mut raw = false;
    let mut zoo32 = true;
    // grand-v5 measured default: the grand-v4 substrate plus canonical
    // copypost candidate marginalization and RMSProp mixer preconditioning.
    // The neutral text prior is available explicitly but not automatic by
    // default.  `--copypost off --no-precond` is the exact grand-v4 operating
    // point, and `--grand` is the exact complete grand-v4 composition.
    let mut features = FixedFeatureOptions::grand_diet2();
    features.copypost_mode = COPYPOST_FULL;
    features.copypost_ablate = CP_AB_NO_EVIDENCE;
    features.preconditioner = true;
    features.info_mass = INFOMASS_PRESET36;
    features.wiki_mask = WIKI_ALL;
    features.count_decay95 = true;
    features.sse_cascade_geometry = 2;
    // grand-v7's validated ratio passengers: T3 copy indel/reanchor recovery
    // and CM2 uncertainty-gated confidence inputs, both measured as positive
    // increments on the full v6 composition.
    features.reanchor = true;
    features.cm2_confidence = true;
    // grand-v8's measured ratio passengers.  Record remains default-off: its
    // in-composition Lean increment is below the 150 B kill gate and its value
    // is concentrated in fixed-record binary data, while confrows and sparsematch
    // both survive the same gate with scaling-positive prior evidence.
    features.confrows_ppmd = true;
    features.sparsematch = true;
    // grand-v12/SPECIALON: the sleeping record and numeric specialists are
    // canonical always-on inputs.  Their bit-invariant sleep discipline was
    // measured regression-free on text while supplying large structured-data wins.
    features.record = true;
    // grand-v10 candidate passengers.  Pos2lite restores the binary positional
    // mechanism in packed 1.31MiB form; DMC attacks copy-wrong tails.  Both are
    // self-describing independently so ablations can disable either one.
    features.pos2lite = CANONICAL_POS2LITE_SPEC;
    features.dmc = true;
    features.dmc_node_bits = CANONICAL_DMC_NODE_BITS;
    // grand-v11's validated copy/DMC passengers.  Both are chained-byte
    // features and therefore cost exactly one shared metadata byte in every
    // canonical container; ablations can disable either independently.
    features.subshadow = SUBSHADOW_CANONICAL;
    features.dmc_copy_gate = true;
    features.numeric_lms = true;
    features.numeric_hand = true;
    // grand-v12 text passengers, integrated as umbrella feature families.
    features.linemodel = true;
    features.capstate = true;
    features.gapjoint = true;
    features.xword = true;
    features.xmlattr_mask = pipr::wikictx_experts::XMLATTR2_ALL;
    features.typestream_mask = pipr::wikictx_experts::TYPESTREAM2_ALL;
    // grand-v13 canonical passengers and the measured ratio-first q4 uniform
    // SSE geometry.  The alternate validated hetero geometry remains
    // self-describing through byte17 for measurement/ablation.
    features.synskel_mode = SYNSKEL_CANONICAL;
    features.balance_mask = BALANCE_ALL;
    features.utf8_mask = UTF8_ALL;
    // p134's measured-positive u16 sample-domain residual passenger.  It is
    // canonical in this generation; --no-u16res is the exact feature-off
    // ablation and reproduces the grand-v13 base.
    features.u16res = true;
    features.xray2d_mask = XRAY2D_CANONICAL_MASK;
    // p144 NUMCOL strict detector-gated fixed-column lanes and p117 DOMAINKEY
    // structural frames are canonical v14 passengers; both sleep exactly on
    // nonmatching inputs.  Stride4 is the measured reduced-frequency RMSProp
    // operating point and is self-described in byte18.
    features.numcol_mask = NUMCOL_ALL;
    features.domainkey_mask = DOMAINKEY_ALL;
    // grand-v15 structured-domain passengers.  All are strict sleeping
    // detector-gated families and canonical-default in this generation.
    features.osdbrow = true;
    features.osdbrow_mask = OSDBROW_CANONICAL_MASK;
    features.saospec_mask = SAOSPEC_ALL;
    features.zipstruct_mask = ZIPSTRUCT_ALL;
    features.precond_stride = 4;
    features.sse_cascade_qbits = SSE13_QBITS;
    features.sse_cascade_stage_bits = SSE13_UNIFORM_STAGE_BITS;
    let mut length = None;
    let mut history_window = None;
    let mut level = None;
    let mut auto_text_prior = false;
    let mut text_prior_explicit = false;
    // PP41 is encode-side try-both selection, so enabling it by default is
    // regression-free in compressed size.  Exact-compatibility modes below
    // explicitly clear it when their purpose is reproduction of an older
    // container family.
    let mut preproc = true;
    let mut preproc_explicit = false;
    // E8E9 is a second independent preprocessing candidate inside the same
    // regression-free try-both framework.  It can be disabled separately for
    // exact grand-v10/PP41 reproduction while leaving PP41 active.
    let mut e8e9 = true;
    let mut costdiag = false;
    let mut cand_threads = None;
    let mut parallel = false;
    let mut parallel_threads = None;
    let mut chunk_policy = ChunkPolicy::Balanced;
    let mut chunk_size = None;
    let mut candidate_policy = CandidatePolicy::RawStore;
    let mut parallel_memory_mib = None;
    let mut worker_memory_mib = None;
    let mut parallel_reserve_mib = 0u64;
    let mut extract_chunk = None;
    let mut it = env::args().skip(1).peekable();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--raw" => raw = true,
            "--zoo32" => zoo32 = true,
            "--no-zoo32" => zoo32 = false,
            "--match" => features.match_model = true,
            "--no-match" => features.match_model = false,
            "--matchorders" => {
                let value = it.next().ok_or("--matchorders requires a value")?;
                let parsed = value
                    .parse::<u8>()
                    .map_err(|_| "--matchorders must be an integer in 0..=7")?;
                if parsed > 7 {
                    return Err("--matchorders must be an integer in 0..=7".into());
                }
                features.match_model = parsed != 0;
                features.match_orders = parsed;
            }
            "--matchcap" => {
                let value = it.next().ok_or("--matchcap requires a value")?;
                let parsed = value
                    .parse::<usize>()
                    .map_err(|_| "--matchcap must be an integer in 0..=64")?;
                if parsed > 64 {
                    return Err("--matchcap must be an integer in 0..=64".into());
                }
                features.match_backward_cap = parsed;
            }
            "--matchways" => {
                let value = it.next().ok_or("--matchways requires a value")?;
                let parsed = value
                    .parse::<usize>()
                    .map_err(|_| "--matchways must be one of 1, 2, or 4")?;
                if !matches!(parsed, 1 | 2 | 4) {
                    return Err("--matchways must be one of 1, 2, or 4".into());
                }
                features.match_ways = parsed;
            }
            "--align" => {
                features.align4 = true;
                features.align16 = true;
            }
            "--no-align" => {
                features.align4 = false;
                features.align16 = false;
            }
            "--align4" => features.align4 = true,
            "--no-align4" => features.align4 = false,
            "--align16" => features.align16 = true,
            "--no-align16" => features.align16 = false,
            "--sse" => features.sse = true,
            "--no-sse" => features.sse = false,
            "--ssevariant" => {
                let value = it.next().ok_or("--ssevariant requires a value")?;
                let parsed = value
                    .parse::<u8>()
                    .map_err(|_| "--ssevariant must be an integer in 0..=3")?;
                if parsed > 3 {
                    return Err("--ssevariant must be an integer in 0..=3".into());
                }
                features.sse = true;
                features.sse_variant = parsed;
            }
            "--no-text" => features.text_mask = 0,
            "--textmask" => {
                let value = it.next().ok_or("--textmask requires a value")?;
                let parsed = value
                    .parse::<u8>()
                    .map_err(|_| "--textmask must be an integer in 0..=127")?;
                if parsed > TEXT_ALL {
                    return Err("--textmask must be an integer in 0..=127".into());
                }
                features.text_mask = parsed;
            }
            "--confskip" => {
                let value = it.next().ok_or("--confskip requires a value")?;
                features.conf_skip_margin = parse_confskip(&value)?;
            }
            "--no-confskip" => features.conf_skip_margin = 0,
            "--ppmd" => features.ppmd = true,
            "--no-ppmd" => features.ppmd = false,
            "--wordmatch" => features.crown2 |= CROWN2_WORDMATCH,
            "--no-wordmatch" => features.crown2 &= !CROWN2_WORDMATCH,
            "--dblind" => features.crown2 |= CROWN2_DBLIND,
            "--no-dblind" => features.crown2 &= !CROWN2_DBLIND,
            "--wordind" => features.crown2 |= CROWN2_WORDIND,
            "--no-wordind" => features.crown2 &= !CROWN2_WORDIND,
            "--mixer2l" => features.crown2 |= CROWN2_MIXER2L,
            "--no-mixer2l" => features.crown2 &= !CROWN2_MIXER2L,
            "--dblind3" => features.crown2 |= CROWN2_DBLIND3,
            "--no-dblind3" => features.crown2 &= !CROWN2_DBLIND3,
            "--wmatchbig" => features.crown2 |= CROWN2_WMATCHBIG,
            "--crown2" => features.crown2 |= CROWN2_ALL,
            "--no-crown2" => features.crown2 = 0,
            "--diet2" => features.diet2 = true,
            "--no-diet2" => features.diet2 = false,
            "--no-copypost" => {
                features.copypost_mode = COPYPOST_OFF;
                features.copypost_ablate = 0;
            }
            "--copypost" => {
                let value = it.next().ok_or("--copypost requires a value")?;
                features.copypost_mode = parse_copypost(&value)?;
                if features.copypost_mode != COPYPOST_OFF && features.copypost_ablate == 0 {
                    // The measured canonical winner disables the direct evidence lanes.
                    features.copypost_ablate = CP_AB_NO_EVIDENCE;
                } else if features.copypost_mode == COPYPOST_OFF {
                    features.copypost_ablate = 0;
                }
            }
            "--cp-ablate" => {
                let value = it.next().ok_or("--cp-ablate requires a value")?;
                let parsed = value
                    .parse::<u8>()
                    .map_err(|_| "--cp-ablate must be an integer in 0..=15")?;
                if parsed > 15 {
                    return Err("--cp-ablate must be an integer in 0..=15".into());
                }
                features.copypost_ablate = parsed;
            }
            "--text-prior" => {
                text_prior_explicit = true;
                let value = it.next().ok_or("--text-prior requires 0 or 7")?;
                features.text_prior_mode = match value.as_str() {
                    "0" | "off" => 0,
                    "7" | "on" | "canonical" => CANONICAL_TEXT_PRIOR_MODE,
                    _ => return Err("only --text-prior 0 or 7 is integrated in grand-v5".into()),
                };
            }
            "--auto-text-prior" => auto_text_prior = true,
            "--no-auto-text-prior" => auto_text_prior = false,
            "--precond" => features.preconditioner = true,
            "--no-precond" => {
                features.preconditioner = false;
                features.precond_stride = 1;
            }
            "--precond-stride" => {
                let value = it.next().ok_or("--precond-stride requires a value")?;
                let parsed = value
                    .parse::<u8>()
                    .map_err(|_| "--precond-stride must be 1, 2, 4, or 8")?;
                if !matches!(parsed, 1 | 2 | 4 | 8) {
                    return Err("--precond-stride must be 1, 2, 4, or 8".into());
                }
                features.precond_stride = parsed;
                if parsed != 1 {
                    features.preconditioner = true;
                }
            }
            "--infomass" => {
                let value = it.next().ok_or("--infomass requires 36")?;
                features.info_mass = match value.as_str() {
                    "36" | "on" | "canonical" => INFOMASS_PRESET36,
                    "0" | "off" => INFOMASS_OFF,
                    _ => return Err("only --infomass 36 is integrated in grand-v6".into()),
                };
            }
            "--no-infomass" => features.info_mass = INFOMASS_OFF,
            "--wikictx" => {
                let value = it.next().ok_or("--wikictx requires 7")?;
                features.wiki_mask = match value.as_str() {
                    "7" | "on" | "all" => WIKI_ALL,
                    "0" | "off" => 0,
                    _ => {
                        return Err("only composition --wikictx 7 is integrated in grand-v6".into())
                    }
                };
            }
            "--no-wikictx" => features.wiki_mask = 0,
            "--decay95" => features.count_decay95 = true,
            "--no-decay95" => features.count_decay95 = false,
            "--sse-cascade-geom" => {
                let value = it.next().ok_or("--sse-cascade-geom requires 1..=5")?;
                let parsed = value
                    .parse::<u8>()
                    .map_err(|_| "--sse-cascade-geom requires 1..=5")?;
                if !(1..=5).contains(&parsed) {
                    return Err("--sse-cascade-geom requires 1..=5".into());
                }
                features.sse_cascade_geometry = parsed;
            }
            "--no-sse-cascade" => features.sse_cascade_geometry = 0,
            "--sse-cascade-stage-bits" => {
                let value = it.next().ok_or(
                    "--sse-cascade-stage-bits requires one to three comma-separated widths",
                )?;
                features.sse_cascade_stage_bits = parse_sse_cascade_stage_bits(&value)?;
            }
            "--sse-cascade-qbits" => {
                let value = it.next().ok_or("--sse-cascade-qbits requires 2..=6")?;
                features.sse_cascade_qbits = parse_sse_cascade_qbits(&value)?;
            }
            "--ssegeom12" | "--no-ssegeom13" => {
                features.sse_cascade_qbits = SSE_CASCADE_CANONICAL_QBITS;
                features.sse_cascade_stage_bits = SSE_CASCADE_PRESET_STAGE_BITS;
            }
            "--ssegeom13" => {
                features.sse_cascade_qbits = SSE13_QBITS;
                features.sse_cascade_stage_bits = SSE13_UNIFORM_STAGE_BITS;
            }
            "--reanchor" => features.reanchor = true,
            "--no-reanchor" => features.reanchor = false,
            "--cm2conf" => features.cm2_confidence = true,
            "--no-cm2conf" => features.cm2_confidence = false,
            "--subshadow" => features.subshadow = SUBSHADOW_CANONICAL,
            "--no-subshadow" => features.subshadow = SUBSHADOW_OFF,
            "--confrows-ppmd" => features.confrows_ppmd = true,
            "--no-confrows-ppmd" => features.confrows_ppmd = false,
            "--sparsematch" => features.sparsematch = true,
            "--no-sparsematch" => features.sparsematch = false,
            "--record" => features.record = true,
            "--no-record" => features.record = false,
            "--pos2lite" => {
                let value = it.next().ok_or("--pos2lite requires a value")?;
                let parsed = value
                    .parse::<u8>()
                    .map_err(|_| "--pos2lite must be state_bits*10+shiftmask or 0")?;
                if parsed != 0 {
                    let sb = parsed / 10;
                    let sm = parsed % 10;
                    if !(6..=12).contains(&sb) || !(1..=3).contains(&sm) {
                        return Err(
                            "--pos2lite must be state_bits(6..=12)*10 + shiftmask(1..=3), or 0"
                                .into(),
                        );
                    }
                }
                features.pos2lite = parsed;
            }
            "--no-pos2lite" => features.pos2lite = 0,
            "--dmc" => features.dmc = true,
            "--no-dmc" => features.dmc = false,
            "--dmcgate" => features.dmc_copy_gate = true,
            "--no-dmcgate" => features.dmc_copy_gate = false,
            "--synskel" => {
                let value = it.next().ok_or("--synskel requires a mode in 0..=5")?;
                let parsed = value
                    .parse::<u8>()
                    .map_err(|_| "--synskel requires a mode in 0..=5")?;
                if parsed > SYNSKEL_RAW_MAX_MODE {
                    return Err("--synskel requires a mode in 0..=5".into());
                }
                features.synskel_mode = parsed;
            }
            "--no-synskel" => features.synskel_mode = SYNSKEL_OFF,
            "--balance" => features.balance_mask = BALANCE_ALL,
            "--balancemask" => {
                let value = it.next().ok_or("--balancemask requires a value")?;
                let parsed = value
                    .parse::<u8>()
                    .map_err(|_| "--balancemask must be an integer in 0..=15")?;
                if parsed > BALANCE_ALL {
                    return Err("--balancemask must be an integer in 0..=15".into());
                }
                features.balance_mask = parsed;
            }
            "--no-balance" => features.balance_mask = BALANCE_OFF,
            "--utf8" => features.utf8_mask = UTF8_ALL,
            "--utf8mask" => {
                let value = it.next().ok_or("--utf8mask requires a value")?;
                let parsed = value
                    .parse::<u8>()
                    .map_err(|_| "--utf8mask must be an integer in 0..=15")?;
                if parsed > UTF8_ALL {
                    return Err("--utf8mask must be an integer in 0..=15".into());
                }
                features.utf8_mask = parsed;
            }
            "--no-utf8" => features.utf8_mask = UTF8_OFF,
            "--u16res" => features.u16res = true,
            "--no-u16res" => {
                features.u16res = false;
                features.xray2d_mask = XRAY2D_OFF;
            }
            "--xray2d" => features.xray2d_mask = XRAY2D_CANONICAL_MASK,
            "--no-xray2d" => features.xray2d_mask = XRAY2D_OFF,
            "--xray2d-mask" => {
                let value = it.next().ok_or("--xray2d-mask requires a value")?;
                let parsed = value
                    .parse::<u8>()
                    .map_err(|_| "--xray2d-mask must be an integer in 0..=15")?;
                if parsed > XRAY2D_CANONICAL_MASK {
                    return Err("--xray2d-mask must be an integer in 0..=15".into());
                }
                features.xray2d_mask = parsed;
            }
            "--numcol" => features.numcol_mask = NUMCOL_ALL,
            "--numcolmask" => {
                let value = it.next().ok_or("--numcolmask requires a value")?;
                let parsed = value
                    .parse::<u8>()
                    .map_err(|_| "--numcolmask must be an integer in 0..=15")?;
                if parsed > NUMCOL_ALL {
                    return Err("--numcolmask must be an integer in 0..=15".into());
                }
                features.numcol_mask = parsed;
            }
            "--no-numcol" => features.numcol_mask = NUMCOL_OFF,
            "--domainkey" => features.domainkey_mask = DOMAINKEY_ALL,
            "--domainkeymask" => {
                let value = it.next().ok_or("--domainkeymask requires a value")?;
                let parsed = value
                    .parse::<u8>()
                    .map_err(|_| "--domainkeymask must be an integer in 0..=15")?;
                if parsed > DOMAINKEY_ALL {
                    return Err("--domainkeymask must be an integer in 0..=15".into());
                }
                features.domainkey_mask = parsed;
            }
            "--no-domainkey" => features.domainkey_mask = DOMAINKEY_OFF,
            "--osdbrow" => {
                features.osdbrow = true;
                features.osdbrow_mask = OSDBROW_CANONICAL_MASK;
            }
            "--osdbrow-lanes" => {
                let value = it.next().ok_or("--osdbrow-lanes requires a value")?;
                let parsed = value
                    .parse::<u16>()
                    .map_err(|_| "--osdbrow-lanes must be an integer in 0..=1023")?;
                if parsed > OSDBROW_CANONICAL_MASK {
                    return Err("--osdbrow-lanes must be an integer in 0..=1023".into());
                }
                features.osdbrow = parsed != 0;
                features.osdbrow_mask = parsed;
            }
            "--no-osdbrow" => features.osdbrow = false,
            "--saospec" => features.saospec_mask = SAOSPEC_ALL,
            "--saospecmask" => {
                let value = it.next().ok_or("--saospecmask requires a value")?;
                let parsed = value
                    .parse::<u8>()
                    .map_err(|_| "--saospecmask must be an integer in 0..=15")?;
                if parsed > SAOSPEC_ALL {
                    return Err("--saospecmask must be an integer in 0..=15".into());
                }
                features.saospec_mask = parsed;
            }
            "--no-saospec" => features.saospec_mask = SAOSPEC_OFF,
            "--zipstruct" => features.zipstruct_mask = ZIPSTRUCT_ALL,
            "--zipstructmask" => {
                let value = it.next().ok_or("--zipstructmask requires a value")?;
                let parsed = value
                    .parse::<u8>()
                    .map_err(|_| "--zipstructmask must be an integer in 0..=15")?;
                if parsed > ZIPSTRUCT_ALL {
                    return Err("--zipstructmask must be an integer in 0..=15".into());
                }
                features.zipstruct_mask = parsed;
            }
            "--no-zipstruct" => features.zipstruct_mask = ZIPSTRUCT_OFF,
            "--dmc-geom" => {
                let value = it.next().ok_or("--dmc-geom requires a value")?;
                let parsed = value
                    .parse::<u8>()
                    .map_err(|_| "--dmc-geom must be 17, 18, or 19")?;
                if !(17..=19).contains(&parsed) {
                    return Err("--dmc-geom must be 17, 18, or 19".into());
                }
                features.dmc_node_bits = parsed;
                features.dmc = true;
            }
            "--numeric" => {
                features.numeric_lms = true;
                features.numeric_hand = true;
            }
            "--no-numeric" => {
                features.numeric_lms = false;
                features.numeric_hand = false;
            }
            "--numeric-lms" => features.numeric_lms = true,
            "--no-numeric-lms" => features.numeric_lms = false,
            "--numeric-hand" => features.numeric_hand = true,
            "--no-numeric-hand" => features.numeric_hand = false,
            "--linemodel" => features.linemodel = true,
            "--no-linemodel" => features.linemodel = false,
            "--capstate" => features.capstate = true,
            "--no-capstate" => features.capstate = false,
            "--linecap" => {
                features.linemodel = true;
                features.capstate = true;
            }
            "--no-linecap" => {
                features.linemodel = false;
                features.capstate = false;
            }
            "--gapjoint" => features.gapjoint = true,
            "--no-gapjoint" => features.gapjoint = false,
            "--xword" => features.xword = true,
            "--no-xword" => features.xword = false,
            "--gapxword" => {
                features.gapjoint = true;
                features.xword = true;
            }
            "--no-gapxword" => {
                features.gapjoint = false;
                features.xword = false;
            }
            "--xmlattr" | "--xmlattr2" => {
                features.xmlattr_mask = pipr::wikictx_experts::XMLATTR2_ALL
            }
            "--no-xmlattr" | "--no-xmlattr2" => features.xmlattr_mask = 0,
            "--typestream" | "--typestream2" => {
                features.typestream_mask = pipr::wikictx_experts::TYPESTREAM2_ALL
            }
            "--no-typestream" | "--no-typestream2" => features.typestream_mask = 0,
            "--xmltype" => {
                features.xmlattr_mask = pipr::wikictx_experts::XMLATTR2_ALL;
                features.typestream_mask = pipr::wikictx_experts::TYPESTREAM2_ALL;
            }
            "--no-xmltype" => {
                features.xmlattr_mask = 0;
                features.typestream_mask = 0;
            }
            "--costdiag" => costdiag = true,
            "--parallel" => {
                parallel = true;
                // Optional positional numeric form: --parallel 4.  Use the
                // unambiguous --threads 4 form when an input filename itself
                // happens to be numeric.
                if let Some(next) = it.peek() {
                    if let Ok(n) = next.parse::<usize>() {
                        if n == 0 {
                            return Err("--parallel worker count must be positive".into());
                        }
                        parallel_threads = Some(n);
                        it.next();
                    }
                }
            }
            "--threads" => {
                let value = it.next().ok_or("--threads requires a value")?;
                let parsed = value
                    .parse::<usize>()
                    .map_err(|_| "--threads must be a positive integer")?;
                if parsed == 0 {
                    return Err("--threads must be a positive integer".into());
                }
                parallel = true;
                parallel_threads = Some(parsed);
            }
            "--chunk-policy" => {
                let value = it.next().ok_or("--chunk-policy requires a value")?;
                chunk_policy = ChunkPolicy::parse(&value)?;
            }
            "--chunk-size" => {
                let value = it.next().ok_or("--chunk-size requires a value")?;
                chunk_size = Some(parse_byte_size(&value, "--chunk-size")?);
                chunk_policy = ChunkPolicy::Fixed;
            }
            "--candidate-policy" => {
                let value = it.next().ok_or("--candidate-policy requires a value")?;
                candidate_policy = CandidatePolicy::parse(&value)?;
            }
            "--parallel-memory-mib" => {
                let value = it.next().ok_or("--parallel-memory-mib requires a value")?;
                parallel_memory_mib = Some(
                    value
                        .parse::<u64>()
                        .map_err(|_| "--parallel-memory-mib must be a positive integer")?,
                );
                if parallel_memory_mib == Some(0) {
                    return Err("--parallel-memory-mib must be positive".into());
                }
            }
            "--worker-memory-mib" => {
                let value = it.next().ok_or("--worker-memory-mib requires a value")?;
                worker_memory_mib = Some(
                    value
                        .parse::<u64>()
                        .map_err(|_| "--worker-memory-mib must be a positive integer")?,
                );
                if worker_memory_mib == Some(0) {
                    return Err("--worker-memory-mib must be positive".into());
                }
            }
            "--parallel-reserve-mib" => {
                let value = it.next().ok_or("--parallel-reserve-mib requires a value")?;
                parallel_reserve_mib = value
                    .parse::<u64>()
                    .map_err(|_| "--parallel-reserve-mib must be a nonnegative integer")?;
            }
            "--extract-chunk" => {
                let value = it.next().ok_or("--extract-chunk requires a value")?;
                extract_chunk = Some(
                    value
                        .parse::<usize>()
                        .map_err(|_| "--extract-chunk must be a nonnegative integer")?,
                );
            }
            "--preproc" => {
                preproc = true;
                preproc_explicit = true;
            }
            "--no-preproc" => {
                preproc = false;
                preproc_explicit = false;
            }
            "--e8e9" => e8e9 = true,
            "--no-e8e9" => e8e9 = false,
            "--cand-threads" => {
                let value = it.next().ok_or("--cand-threads requires a value")?;
                let parsed = value
                    .parse::<usize>()
                    .map_err(|_| "--cand-threads must be an integer in 1..=3")?;
                if !(1..=3).contains(&parsed) {
                    return Err("--cand-threads must be an integer in 1..=3".into());
                }
                cand_threads = Some(parsed);
            }
            "--level" => {
                let value = it.next().ok_or("--level requires a value")?;
                let parsed = value
                    .parse::<u8>()
                    .map_err(|_| "--level must be an integer in 1..=9")?;
                let (lz, lf) = level_features(parsed)?;
                zoo32 = lz;
                features = lf;
                level = Some(parsed);
                preproc = false;
            }
            "--diet" => {
                let value = it.next().ok_or("--diet requires a value")?;
                features.diet_profile = parse_diet(&value)?;
                level = None;
            }
            "--legacy" => {
                features = FixedFeatureOptions::legacy();
                zoo32 = true;
                level = None;
                preproc = false;
            }
            "--grand" => {
                features = FixedFeatureOptions::grand_diet2();
                zoo32 = true;
                level = None;
                preproc = false;
            }
            "--length" => {
                let value = it.next().ok_or("--length requires a value")?;
                length = Some(
                    value
                        .parse::<usize>()
                        .map_err(|_| "--length must be a nonnegative integer")?,
                );
            }
            "--match-window" => {
                let value = it.next().ok_or("--match-window requires a value")?;
                let parsed = value
                    .parse::<usize>()
                    .map_err(|_| "--match-window must be a positive integer")?;
                if parsed == 0 {
                    return Err("--match-window must be a positive integer".into());
                }
                history_window = Some(parsed);
            }
            "--help" | "-h" => return Err(USAGE.to_string()),
            _ if arg.starts_with("--parallel=") => {
                let value = &arg["--parallel=".len()..];
                let parsed = value
                    .parse::<usize>()
                    .map_err(|_| "--parallel=N worker count must be a positive integer")?;
                if parsed == 0 {
                    return Err("--parallel=N worker count must be positive".into());
                }
                parallel = true;
                parallel_threads = Some(parsed);
            }
            _ if arg.starts_with('-') => return Err(format!("unknown option {arg}\n{USAGE}")),
            _ => positional.push(arg),
        }
    }
    if positional.len() != 3 || (positional[0] != "c" && positional[0] != "d") {
        return Err(USAGE.to_string());
    }
    if let Some(lv) = level {
        let (expect_zoo, expect_features) = level_features(lv)?;
        if zoo32 != expect_zoo || features != expect_features {
            return Err(
                "--level is a self-describing curated model and cannot be combined with feature overrides; use --raw for experimental custom substrates"
                    .into(),
            );
        }
        if preproc_explicit {
            return Err(
                "--level selects the exact legacy container ladder and cannot be combined with --preproc"
                    .into(),
            );
        }
    }
    validate_dmc_copy_gate(&features)?;
    let mode = positional[0].clone();
    if parallel && raw {
        return Err("--parallel requires self-describing canonical model metadata and is incompatible with --raw".into());
    }
    if parallel && history_window.is_some() {
        return Err("--parallel is canonical-model chunking and is incompatible with experimental --match-window".into());
    }
    if mode == "c" && extract_chunk.is_some() {
        return Err("--extract-chunk is a decode operation".into());
    }
    if mode == "d" && raw && extract_chunk.is_some() {
        return Err("--extract-chunk applies only to self-describing PIPRPARC containers".into());
    }
    if mode == "c" && !parallel {
        if chunk_size.is_some()
            || chunk_policy != ChunkPolicy::Balanced
            || candidate_policy != CandidatePolicy::RawStore
        {
            return Err(
                "--chunk-size/--chunk-policy/--candidate-policy require opt-in --parallel encoding"
                    .into(),
            );
        }
    }
    Ok(Args {
        mode,
        input: positional[1].clone(),
        output: positional[2].clone(),
        raw,
        zoo32,
        features,
        length,
        history_window,
        level,
        auto_text_prior,
        text_prior_explicit,
        preproc,
        e8e9,
        costdiag,
        cand_threads,
        parallel,
        parallel_threads,
        chunk_policy,
        chunk_size,
        candidate_policy,
        parallel_memory_mib,
        worker_memory_mib,
        parallel_reserve_mib,
        extract_chunk,
    })
}

fn confskip_code(margin: u16) -> Result<u16, String> {
    match margin {
        0 => Ok(0),
        64 => Ok(CONFSKIP_64_CODE),
        128 => Ok(CONFSKIP_128_CODE),
        _ => Err(format!("unrepresentable confidence-skip margin {margin}")),
    }
}

fn confskip_margin(code: u16) -> Result<u16, String> {
    match code {
        0 => Ok(0),
        CONFSKIP_64_CODE => Ok(64),
        CONFSKIP_128_CODE => Ok(128),
        _ => Err(format!("reserved confidence-skip code {code}")),
    }
}

fn feature_flags(zoo32: bool, features: FixedFeatureOptions) -> Result<u16, String> {
    if features.diet_profile != DietProfile::Full
        || (features.match_model
            && (features.match_orders != 7
                || features.match_backward_cap != 64
                || features.match_ways != 4))
        || (features.sse && features.sse_variant != 0)
    {
        return Err(
            "reduced substrate tuning is representable only as a numeric --level (or in --raw mode)"
                .into(),
        );
    }
    let mut flags = if zoo32 { FLAG_ZOO32 } else { 0 };
    if features.match_model {
        flags |= FLAG_MATCH;
    }
    if features.align4 {
        flags |= FLAG_ALIGN4;
    }
    if features.align16 {
        flags |= FLAG_ALIGN16;
    }
    if features.sse {
        flags |= FLAG_SSE;
    }
    if features.ppmd {
        flags |= FLAG_PPMD;
    }
    if features.text_mask > TEXT_ALL {
        return Err(format!("unrepresentable text mask {}", features.text_mask));
    }
    flags |= (features.text_mask as u16) << TEXT_SHIFT;
    flags |= confskip_code(features.conf_skip_margin)? << CONFSKIP_SHIFT;
    Ok(flags)
}

fn features_from_flags(flags: u16) -> Result<FixedFeatureOptions, String> {
    if flags & !KNOWN_FLAGS != 0 {
        return Err(format!("unsupported grand codec flags 0x{flags:04x}"));
    }
    let conf_code = (flags & CONFSKIP_MASK_FLAGS) >> CONFSKIP_SHIFT;
    Ok(FixedFeatureOptions {
        match_model: flags & FLAG_MATCH != 0,
        align4: flags & FLAG_ALIGN4 != 0,
        align16: flags & FLAG_ALIGN16 != 0,
        sse: flags & FLAG_SSE != 0,
        text_mask: ((flags & TEXT_MASK_FLAGS) >> TEXT_SHIFT) as u8,
        conf_skip_margin: confskip_margin(conf_code)?,
        ppmd: flags & FLAG_PPMD != 0,
        crown2: 0,
        diet2: false,
        copypost_mode: COPYPOST_OFF,
        copypost_ablate: 0,
        preconditioner: false,
        precond_stride: 1,
        text_prior_mode: 0,
        info_mass: pipr::fixed::INFOMASS_OFF,
        wiki_mask: 0,
        count_decay95: false,
        sse_cascade_geometry: 0,
        diet_profile: DietProfile::Full,
        sse_cascade_qbits: SSE_CASCADE_CANONICAL_QBITS,
        sse_cascade_stage_bits: SSE_CASCADE_PRESET_STAGE_BITS,
        match_orders: 7,
        match_backward_cap: 64,
        match_ways: 4,
        sse_variant: 0,
        reanchor: false,
        cm2_confidence: false,
        subshadow: SUBSHADOW_OFF,
        confrows_ppmd: false,
        record: false,
        sparsematch: false,
        pos2lite: 0,
        dmc: false,
        dmc_node_bits: CANONICAL_DMC_NODE_BITS,
        dmc_copy_gate: false,
        numeric_lms: false,
        synskel_mode: SYNSKEL_OFF,
        balance_mask: BALANCE_OFF,
        utf8_mask: UTF8_OFF,
        u16res: false,
        xray2d_mask: XRAY2D_OFF,
        numcol_mask: NUMCOL_OFF,
        domainkey_mask: DOMAINKEY_OFF,
        osdbrow: false,
        osdbrow_mask: OSDBROW_CANONICAL_MASK,
        saospec_mask: SAOSPEC_OFF,
        zipstruct_mask: ZIPSTRUCT_OFF,
        numeric_hand: false,
        linemodel: false,
        capstate: false,
        gapjoint: false,
        xword: false,
        xmlattr_mask: 0,
        typestream_mask: 0,
    })
}

fn validate_text_passenger_registry(features: FixedFeatureOptions) -> Result<(), String> {
    if features.linemodel != features.capstate {
        return Err(
            "partial LINECAP subfeature combinations are raw-research-only; containers use the byte16 0x08 LINEMODEL+CAPSTATE umbrella"
                .into(),
        );
    }
    if features.gapjoint != features.xword {
        return Err(
            "partial GAPXWORD subfeature combinations are raw-research-only; containers use the byte16 0x10 GAPJOINT+XWORD umbrella"
                .into(),
        );
    }
    let xmlattr_on = features.xmlattr_mask == pipr::wikictx_experts::XMLATTR2_ALL;
    let typestream_on = features.typestream_mask == pipr::wikictx_experts::TYPESTREAM2_ALL;
    if (features.xmlattr_mask != 0 && !xmlattr_on)
        || (features.typestream_mask != 0 && !typestream_on)
    {
        return Err(
            "partial XMLATTR2/TYPESTREAM2 masks are raw-research-only; containers use only the canonical full families"
                .into(),
        );
    }
    if xmlattr_on != typestream_on {
        return Err(
            "XMLATTR2 without TYPESTREAM2 (or vice versa) is raw-research-only; containers use the byte16 0x20 XMLTYPE umbrella"
                .into(),
        );
    }
    Ok(())
}

fn chained_extension_bytes(
    features: FixedFeatureOptions,
    preproc: PreprocContainer,
) -> Result<Vec<u8>, String> {
    validate_text_passenger_registry(features)?;
    let mut x = 0u8;
    if features.subshadow == SUBSHADOW_CANONICAL {
        x |= EXTC_SUBSHADOW;
    } else if features.subshadow != SUBSHADOW_OFF {
        return Err(format!(
            "substitution-shadow mode {} is raw-research-only; only canonical mode {} is container-representable",
            features.subshadow, SUBSHADOW_CANONICAL
        ));
    }
    if features.dmc_copy_gate {
        x |= EXTC_DMC_COPY_GATE;
    }
    if features.linemodel && features.capstate {
        x |= EXTC_LINECAP;
    }
    if features.gapjoint && features.xword {
        x |= EXTC_GAPXWORD;
    }
    if features.xmlattr_mask == pipr::wikictx_experts::XMLATTR2_ALL
        && features.typestream_mask == pipr::wikictx_experts::TYPESTREAM2_ALL
    {
        x |= EXTC_XMLTYPE;
    }
    let mut x2 = 0u8;
    if features.synskel_mode == SYNSKEL_CANONICAL {
        x2 |= EXTC2_SYNSKEL;
    } else if features.synskel_mode != SYNSKEL_OFF {
        return Err(format!(
            "synskel mode {} is raw-research-only; only canonical mode {} is container-representable",
            features.synskel_mode, SYNSKEL_CANONICAL
        ));
    }
    if features.balance_mask == BALANCE_ALL {
        x2 |= EXTC2_BALANCE;
    } else if features.balance_mask != BALANCE_OFF {
        return Err(format!(
            "balance lane mask {} is raw-research-only; only canonical mask {} is container-representable",
            features.balance_mask, BALANCE_ALL
        ));
    }
    if features.utf8_mask == UTF8_ALL {
        x2 |= EXTC2_UTF8;
    } else if features.utf8_mask != UTF8_OFF {
        return Err(format!(
            "UTF-8 lane mask {} is raw-research-only; only canonical mask {} is container-representable",
            features.utf8_mask, UTF8_ALL
        ));
    }
    if features.u16res {
        x2 |= EXTC2_U16RES;
    }
    if features.xray2d_mask == XRAY2D_CANONICAL_MASK {
        x2 |= EXTC2_XRAY2D;
    } else if features.xray2d_mask != XRAY2D_OFF {
        return Err(format!(
            "XRAY2D lane mask {} is raw-research-only; only canonical mask {} is container-representable",
            features.xray2d_mask, XRAY2D_CANONICAL_MASK
        ));
    }
    if features.xray2d_mask != XRAY2D_OFF && !features.u16res {
        return Err("XRAY2D requires the U16RES wake lattice".into());
    }
    let mut x3 = 0u8;
    if features.numcol_mask == NUMCOL_ALL {
        x3 |= EXTC3_NUMCOL;
    } else if features.numcol_mask != NUMCOL_OFF {
        return Err(format!(
            "numcol lane mask {} is raw-research-only; only canonical mask {} is container-representable",
            features.numcol_mask, NUMCOL_ALL
        ));
    }
    if features.domainkey_mask == DOMAINKEY_ALL {
        x3 |= EXTC3_DOMAINKEY;
    } else if features.domainkey_mask != DOMAINKEY_OFF {
        return Err(format!(
            "domainkey lane mask {} is raw-research-only; only canonical mask {} is container-representable",
            features.domainkey_mask, DOMAINKEY_ALL
        ));
    }
    if features.osdbrow {
        if features.osdbrow_mask != OSDBROW_CANONICAL_MASK {
            return Err("partial OSDBROW lane masks are raw-research-only; containers require the canonical all-lane mask 0x3ff".into());
        }
        x3 |= EXTC3_OSDBROW;
    } else if features.osdbrow_mask != OSDBROW_CANONICAL_MASK {
        return Err("OSDBROW lane-mask ablations require the feature to be enabled; raw research may use --osdbrow-lanes with --raw".into());
    }
    if features.saospec_mask == SAOSPEC_ALL {
        if !features.record {
            return Err("SAOSPEC containers require the canonical record detector/feature".into());
        }
        x3 |= EXTC3_SAOSPEC;
    } else if features.saospec_mask != SAOSPEC_OFF {
        if !features.record {
            return Err("SAOSPEC ablations require the canonical record detector/feature".into());
        }
        return Err(format!(
            "SAOSPEC lane mask {} is raw-research-only; only canonical mask {} is container-representable",
            features.saospec_mask, SAOSPEC_ALL
        ));
    }
    if features.zipstruct_mask == ZIPSTRUCT_ALL {
        x3 |= EXTC3_ZIPSTRUCT;
    } else if features.zipstruct_mask != ZIPSTRUCT_OFF {
        return Err(format!(
            "zipstruct lane mask {} is raw-research-only; only canonical mask {} is container-representable",
            features.zipstruct_mask, ZIPSTRUCT_ALL
        ));
    }
    if features.precond_stride == 4 {
        if !features.preconditioner {
            return Err("stride4 preconditioner refresh requires --precond".into());
        }
        x3 |= EXTC3_PRECOND_STRIDE4;
    } else if features.precond_stride != 1 {
        return Err(format!(
            "preconditioner stride {} is raw-research-only; only stride 1 and canonical stride 4 are container-representable",
            features.precond_stride
        ));
    }
    x2 |= sse13_geometry_bit(features)?;
    match preproc {
        PreprocContainer::E8e9 => x |= EXTC_E8E9,
        PreprocContainer::Store => x |= EXTC_STORE,
        PreprocContainer::None | PreprocContainer::Pp41 => {}
    }
    if x3 != 0 {
        x2 |= EXTC2_MORE;
    }
    if x2 != 0 {
        x |= EXTC_MORE;
    }
    Ok(if x == 0 {
        Vec::new()
    } else if x3 != 0 {
        vec![x, x2, x3]
    } else if x2 != 0 {
        vec![x, x2]
    } else {
        vec![x]
    })
}

/// Apply the first chained byte to model features and return any chained
/// representation selection.  PP41 selection remains in byte10; E8E9 and STORE
/// are mutually exclusive chained metadata bits rather than model state.
fn apply_chained_extension_byte(
    x: u8,
    features: &mut FixedFeatureOptions,
) -> Result<PreprocContainer, String> {
    if x == 0 {
        return Err("byte10 chained-extension escape with an empty extension byte".into());
    }
    if x & EXTC_MORE != 0 {
        return Err(format!(
            "unsupported further chained extension byte 0x{x:02x}"
        ));
    }
    if x & !(EXTC_KNOWN | EXTC_MORE) != 0 {
        return Err(format!("unsupported chained extension byte 0x{x:02x}"));
    }
    if x & EXTC_E8E9 != 0 && x & EXTC_STORE != 0 {
        return Err(format!(
            "conflicting chained preprocessing selections in byte16 0x{x:02x}"
        ));
    }
    if x & EXTC_SUBSHADOW != 0 {
        features.subshadow = SUBSHADOW_CANONICAL;
    }
    if x & EXTC_DMC_COPY_GATE != 0 {
        features.dmc_copy_gate = true;
    }
    if x & EXTC_LINECAP != 0 {
        features.linemodel = true;
        features.capstate = true;
    }
    if x & EXTC_GAPXWORD != 0 {
        features.gapjoint = true;
        features.xword = true;
    }
    if x & EXTC_XMLTYPE != 0 {
        features.xmlattr_mask = pipr::wikictx_experts::XMLATTR2_ALL;
        features.typestream_mask = pipr::wikictx_experts::TYPESTREAM2_ALL;
    }
    validate_dmc_copy_gate(features)?;
    if features.subshadow == SUBSHADOW_CANONICAL && features.copypost_mode != COPYPOST_FULL {
        return Err("substitution-shadow containers require canonical full copypost".into());
    }
    Ok(if x & EXTC_E8E9 != 0 {
        PreprocContainer::E8e9
    } else if x & EXTC_STORE != 0 {
        PreprocContainer::Store
    } else {
        PreprocContainer::None
    })
}

fn apply_second_chained_extension_byte(
    x: u8,
    features: &mut FixedFeatureOptions,
) -> Result<(), String> {
    if x == 0 {
        return Err("byte16 further-chain marker with an empty byte17".into());
    }
    if x & EXTC2_MORE != 0 {
        return Err(format!(
            "unsupported third chained extension byte 0x{x:02x}"
        ));
    }
    if x & !EXTC2_KNOWN != 0 {
        return Err(format!(
            "unsupported second chained extension byte 0x{x:02x}"
        ));
    }
    if x & EXTC2_SSE_Q4HETERO != 0 && x & EXTC2_SSE_Q4UNIFORM != 0 {
        return Err(format!("conflicting SSE geometry bits in byte17 0x{x:02x}"));
    }
    if x & EXTC2_SYNSKEL != 0 {
        features.synskel_mode = SYNSKEL_CANONICAL;
    }
    if x & EXTC2_BALANCE != 0 {
        features.balance_mask = BALANCE_ALL;
    }
    if x & EXTC2_UTF8 != 0 {
        features.utf8_mask = UTF8_ALL;
    }
    if x & EXTC2_U16RES != 0 {
        features.u16res = true;
    }
    if x & EXTC2_XRAY2D != 0 {
        features.xray2d_mask = XRAY2D_CANONICAL_MASK;
    }
    if x & EXTC2_SSE_Q4HETERO != 0 {
        features.sse_cascade_qbits = SSE13_QBITS;
        features.sse_cascade_stage_bits = SSE13_HETERO_STAGE_BITS;
    }
    if x & EXTC2_SSE_Q4UNIFORM != 0 {
        features.sse_cascade_qbits = SSE13_QBITS;
        features.sse_cascade_stage_bits = SSE13_UNIFORM_STAGE_BITS;
    }
    if x & (EXTC2_SSE_Q4HETERO | EXTC2_SSE_Q4UNIFORM) != 0
        && !(features.count_decay95 && features.sse_cascade_geometry == 2)
    {
        return Err("byte17 SSE geometry requires canonical decay0.95 cascade geometry2".into());
    }
    if x & EXTC2_XRAY2D != 0 && x & EXTC2_U16RES == 0 {
        return Err("byte17 XRAY2D requires the U16RES bit".into());
    }
    Ok(())
}

fn apply_third_chained_extension_byte(
    x: u8,
    features: &mut FixedFeatureOptions,
) -> Result<(), String> {
    if x == 0 {
        return Err("byte17 further-chain marker with an empty byte18".into());
    }
    if x & EXTC3_MORE != 0 {
        return Err(format!(
            "unsupported fourth chained extension byte 0x{x:02x}"
        ));
    }
    if x & !EXTC3_KNOWN != 0 {
        return Err(format!(
            "unsupported third chained extension byte 0x{x:02x}"
        ));
    }
    if x & EXTC3_NUMCOL != 0 {
        features.numcol_mask = NUMCOL_ALL;
    }
    if x & EXTC3_DOMAINKEY != 0 {
        features.domainkey_mask = DOMAINKEY_ALL;
    }
    if x & EXTC3_OSDBROW != 0 {
        features.osdbrow = true;
        features.osdbrow_mask = OSDBROW_CANONICAL_MASK;
    }
    if x & EXTC3_SAOSPEC != 0 {
        if !features.record {
            return Err("byte18 SAOSPEC bit without the byte10 record feature".into());
        }
        features.saospec_mask = SAOSPEC_ALL;
    }
    if x & EXTC3_ZIPSTRUCT != 0 {
        features.zipstruct_mask = ZIPSTRUCT_ALL;
    }
    if x & EXTC3_PRECOND_STRIDE4 != 0 {
        if !features.preconditioner {
            return Err("byte18 stride4 preconditioner bit without byte9 preconditioner".into());
        }
        features.precond_stride = 4;
    }
    Ok(())
}

/// Construct the nested canonical model descriptor required by PIPRPARC:
/// the exact canonical header byte sequence at arithmetic length zero with no
/// whole-file preprocessing selection, followed by any chained registry bytes.
fn canonical_length_zero_model_meta(
    zoo32: bool,
    features: FixedFeatureOptions,
    level: Option<u8>,
) -> Result<Vec<u8>, String> {
    let header = header_bytes_with_preproc(0, zoo32, features, level, PreprocContainer::None)?;
    let chained = chained_extension_bytes(features, PreprocContainer::None)?;
    let mut meta = Vec::with_capacity(HEADER_LEN + chained.len());
    meta.extend_from_slice(&header);
    meta.extend_from_slice(&chained);
    Ok(meta)
}

/// Parse PIPRPARC nested model metadata with the same central registry logic
/// as canonical decode, plus the outer format's strict length-zero and
/// no-representation-selection rules.
fn parse_canonical_model_meta(meta: &[u8]) -> Result<(bool, FixedFeatureOptions), String> {
    if meta.len() < HEADER_LEN {
        return Err(format!(
            "PIPRPARC nested model metadata is {} bytes; canonical headers require at least {HEADER_LEN}",
            meta.len()
        ));
    }
    let mut fixed = [0u8; HEADER_LEN];
    fixed.copy_from_slice(&meta[..HEADER_LEN]);
    let (nested_len, zoo32, mut features, preproc) = parse_header_bytes(&fixed)
        .map_err(|e| format!("invalid PIPRPARC nested canonical model header: {e}"))?;
    if nested_len != 0 {
        return Err(format!(
            "PIPRPARC nested model metadata must have arithmetic length zero, got {nested_len}"
        ));
    }
    if preproc == PreprocContainer::Pp41 {
        return Err("PIPRPARC nested model metadata must not select whole-file PP41".into());
    }
    let mut pos = HEADER_LEN;
    if header_has_chained_extension(&fixed) {
        if pos >= meta.len() {
            return Err("truncated PIPRPARC nested chained extension byte".into());
        }
        let x16 = meta[pos];
        pos += 1;
        let has_byte17 = x16 & EXTC_MORE != 0;
        let chained_preproc = if has_byte17 {
            // The single-byte applier rejects a dangling chain marker.  Strip
            // the marker only because the chained byte is physically present
            // and strictly validated immediately below.
            let base = x16 & !EXTC_MORE;
            if base == 0 {
                PreprocContainer::None
            } else {
                apply_chained_extension_byte(base, &mut features)
                    .map_err(|e| format!("invalid PIPRPARC nested chained registry: {e}"))?
            }
        } else {
            apply_chained_extension_byte(x16, &mut features)
                .map_err(|e| format!("invalid PIPRPARC nested chained registry: {e}"))?
        };
        if chained_preproc != PreprocContainer::None {
            return Err(
                "PIPRPARC nested model metadata must not select whole-file E8E9 or STORE".into(),
            );
        }
        if has_byte17 {
            if pos >= meta.len() {
                return Err("truncated PIPRPARC nested second chained extension byte".into());
            }
            let x17 = meta[pos];
            pos += 1;
            let has_byte18 = x17 & EXTC2_MORE != 0;
            let base17 = x17 & !EXTC2_MORE;
            if base17 == 0 {
                return Err("byte16 further-chain marker with an empty byte17".into());
            }
            apply_second_chained_extension_byte(base17, &mut features)
                .map_err(|e| format!("invalid PIPRPARC nested byte17 registry: {e}"))?;
            if has_byte18 {
                if pos >= meta.len() {
                    return Err("truncated PIPRPARC nested third chained extension byte".into());
                }
                apply_third_chained_extension_byte(meta[pos], &mut features)
                    .map_err(|e| format!("invalid PIPRPARC nested byte18 registry: {e}"))?;
                pos += 1;
            }
        }
    }
    if pos != meta.len() {
        return Err(format!(
            "PIPRPARC nested model metadata has {} trailing bytes after the canonical registry chain",
            meta.len() - pos
        ));
    }
    validate_dmc_copy_gate(&features)?;
    Ok((zoo32, features))
}

fn header_has_chained_extension(header: &[u8; HEADER_LEN]) -> bool {
    header[4] == VERSION_REGISTRY
        && header[5] == CODEC_FIXED_GRAND
        && header[10] & EXTV8_FUTURE_ESCAPE != 0
}

#[cfg(test)]
fn header_bytes(
    len: usize,
    zoo32: bool,
    features: FixedFeatureOptions,
    level: Option<u8>,
) -> Result<[u8; HEADER_LEN], String> {
    header_bytes_with_preproc(len, zoo32, features, level, PreprocContainer::None)
}

fn header_bytes_with_preproc(
    len: usize,
    zoo32: bool,
    features: FixedFeatureOptions,
    level: Option<u8>,
    preproc: PreprocContainer,
) -> Result<[u8; HEADER_LEN], String> {
    if preproc != PreprocContainer::None && level.is_some() {
        return Err(
            "reversible preprocessing is not representable in the legacy numeric level namespace"
                .into(),
        );
    }
    validate_dmc_copy_gate(&features)?;
    let mut out = [0u8; HEADER_LEN];
    out[..4].copy_from_slice(MAGIC);
    let mut ext5 = 0u8;
    if features.copypost_mode != COPYPOST_OFF {
        if !features.match_model {
            return Err("copypost modes require the match model".into());
        }
        if features.copypost_mode != COPYPOST_FULL || features.copypost_ablate != CP_AB_NO_EVIDENCE
        {
            return Err(
                "only canonical full copypost with --cp-ablate 4 is representable in v5 containers; other modes are raw research streams"
                    .into(),
            );
        }
        ext5 |= EXT5_COPYPOST;
    } else if features.copypost_ablate != 0 {
        return Err("copypost ablation requires --copypost simple|full".into());
    }
    let mut extended = features.crown2 | if features.diet2 { EXT_DIET2 } else { 0 };
    if features.preconditioner {
        ext5 |= EXT5_PRECOND;
    }
    if features.text_prior_mode == CANONICAL_TEXT_PRIOR_MODE {
        ext5 |= EXT5_TEXTPRIOR;
    } else if features.text_prior_mode != 0 {
        return Err(format!(
            "text-prior mode {} is not representable in grand-v5 containers",
            features.text_prior_mode
        ));
    }
    if features.info_mass == INFOMASS_PRESET36 {
        ext5 |= EXT5_INFOMASS;
    } else if features.info_mass != INFOMASS_OFF {
        return Err(format!(
            "information-mass preset {} is not representable in grand-v6 containers",
            features.info_mass
        ));
    }
    if features.wiki_mask == WIKI_ALL {
        if features.crown2 & CROWN2_WORDMATCH != 0 {
            return Err("wikictx slots share the crown2 word-match lanes; the mechanisms are mutually exclusive in grand-v6 containers".into());
        }
        ext5 |= EXT5_WIKICTX;
    } else if features.wiki_mask != 0 {
        return Err(format!(
            "partial wiki mask {} is raw-research-only and not representable in grand-v6 containers",
            features.wiki_mask
        ));
    }
    if features.count_decay95 || features.sse_cascade_geometry != 0 {
        if features.count_decay95 && features.sse_cascade_geometry == 2 {
            ext5 |= EXT5_SSEGEOM;
        } else {
            return Err("only the canonical small-geometry SSE cascade plus decay0.95 is representable in grand-v6 containers; other geometries are raw research streams".into());
        }
    }
    if features.reanchor {
        ext5 |= EXT5_REANCHOR;
    }
    if features.cm2_confidence {
        ext5 |= EXT5_CM2CONF;
    }
    let mut extv8 = 0u8;
    if features.confrows_ppmd {
        extv8 |= EXTV8_CONFROWS_PPMD;
    }
    if features.sparsematch {
        extv8 |= EXTV8_SPARSEMATCH;
    }
    if features.record {
        extv8 |= EXTV8_RECORD;
    }
    if features.pos2lite == CANONICAL_POS2LITE_SPEC {
        extv8 |= EXTV8_POS2LITE;
    } else if features.pos2lite != 0 {
        return Err(format!(
            "pos2lite spec {} is not representable in grand-v10 containers; only canonical spec {} is",
            features.pos2lite, CANONICAL_POS2LITE_SPEC
        ));
    }
    if features.dmc {
        if features.dmc_node_bits != CANONICAL_DMC_NODE_BITS {
            return Err("noncanonical DMC graph geometry is raw-research-only and not representable in grand-v10 containers".into());
        }
        extv8 |= EXTV8_DMC;
    }
    if features.dmc_copy_gate {
        extv8 |= EXTV8_FUTURE_ESCAPE;
    }
    if features.numeric_lms || features.numeric_hand {
        if !(features.numeric_lms && features.numeric_hand) {
            return Err("single-family numeric ablations are raw-research-only; the grand-v10 container bit is the combined --numeric umbrella".into());
        }
        extv8 |= EXTV8_NUMERIC;
    }
    if features.subshadow == SUBSHADOW_CANONICAL {
        if features.copypost_mode != COPYPOST_FULL {
            return Err("substitution-shadow containers require canonical full copypost".into());
        }
        extv8 |= EXTV8_FUTURE_ESCAPE;
    } else if features.subshadow != SUBSHADOW_OFF {
        return Err("noncanonical substitution-shadow modes are raw-research-only".into());
    }
    match preproc {
        PreprocContainer::None => {}
        PreprocContainer::Pp41 => extv8 |= EXTV8_PP41,
        // E8E9 and STORE have no free byte10 bits in the canonical v10
        // registry.  They are selection metadata in chained byte16 bits
        // 0x04/0x40, with byte10 0x80 marking that the chained byte exists.
        PreprocContainer::E8e9 | PreprocContainer::Store => {}
    }
    let has_chained_bits = !chained_extension_bytes(features, preproc)?.is_empty();
    if has_chained_bits {
        extv8 |= EXTV8_FUTURE_ESCAPE;
    }
    if (extv8 & EXTV8_FUTURE_ESCAPE != 0) != has_chained_bits {
        return Err("internal chained-extension registry inconsistency".into());
    }
    if ext5 != 0 || extv8 != 0 {
        // In the version-5 registry container byte9 is physically present even
        // when every v5..v7 feature bit is zero, so the historical byte9-present
        // marker is mandatory there as well as in the older escaped form.
        extended |= EXT_V5_MORE;
    }
    if extended != 0 {
        if features.crown2 & !CROWN2_KNOWN != 0 {
            return Err(format!(
                "unrepresentable crown2 feature bits {}",
                features.crown2
            ));
        }
        if features.crown2 & CROWN2_WMATCHBIG != 0 && features.crown2 & CROWN2_WORDMATCH == 0 {
            return Err("extended bit 0x20 requires crown2 word-match bit 0x01".into());
        }
        // Version-3 extended header: bytes 6..7 are the unchanged grand
        // feature word, byte 8 is the extended feature byte.  Without the v5
        // escape, bytes 9..15 are the grand-v4 56-bit length.  With the v5
        // escape, byte 9 is the v5 extension byte and bytes 10..15 are a
        // 48-bit length.  A byte10 feature instead selects the version-5
        // registry container, whose byte10 feature registry is followed by a
        // 40-bit arithmetic-decoded length in bytes 11..15.  With PP41 that is
        // the transformed bundle length; otherwise it is the plaintext length.
        // Inputs at each representability boundary are rejected.
        let v5_more = extended & EXT_V5_MORE != 0;
        if extv8 != 0 {
            if len >= (1usize << 40) {
                return Err(
                    "arithmetic-decoded length does not fit in the version-5 registry 40-bit length field"
                        .into(),
                );
            }
        } else if v5_more {
            if len >= (1usize << 48) {
                return Err("input length does not fit in the v5 48-bit length field".into());
            }
        } else if len >= (1usize << 56) {
            return Err("input length does not fit in the version-3 56-bit length field".into());
        }
        out[4] = if extv8 != 0 {
            VERSION_REGISTRY
        } else {
            VERSION_CROWN2
        };
        out[5] = CODEC_FIXED_GRAND;
        let flags = feature_flags(zoo32, features)?;
        out[6] = flags as u8;
        out[7] = (flags >> 8) as u8;
        out[8] = extended;
        if extv8 != 0 {
            out[9] = ext5;
            out[10] = extv8;
            out[11..HEADER_LEN].copy_from_slice(&(len as u64).to_be_bytes()[3..]);
        } else if v5_more {
            out[9] = ext5;
            out[10..HEADER_LEN].copy_from_slice(&(len as u64).to_be_bytes()[2..]);
        } else {
            out[9..HEADER_LEN].copy_from_slice(&(len as u64).to_be_bytes()[1..]);
        }
    } else if features.any() {
        out[4] = VERSION_GRAND;
        out[5] = CODEC_FIXED_GRAND;
        let flags = if let Some(lv) = level {
            // Levels 7..9 use only canonical full-diet substrate choices and
            // therefore fit the pre-existing orthogonal feature word exactly.
            // Writing that older representation keeps level 9 bit-identical to
            // the canonical grand-v2 default.  Levels 1..6 need the explicit
            // numeric form because their reduced substrate shape has no
            // orthogonal flag encoding.
            if lv >= 7 {
                feature_flags(zoo32, features)?
            } else {
                LEVEL_FLAG | lv as u16
            }
        } else {
            feature_flags(zoo32, features)?
        };
        out[6] = flags as u8;
        out[7] = (flags >> 8) as u8;
        out[8..HEADER_LEN].copy_from_slice(&(len as u64).to_be_bytes());
    } else {
        // Bit-for-bit the final-merge container header.  In particular the
        // variant/extension byte is zero and the payload is the legacy model.
        out[4] = VERSION_LEGACY;
        out[5] = CODEC_FIXED_DIRECT;
        out[6] = if zoo32 { FLAG_ZOO32 as u8 } else { 0 };
        out[7] = 0;
        out[8..HEADER_LEN].copy_from_slice(&(len as u64).to_be_bytes());
    }
    Ok(out)
}

fn apply_ext5_features(x5: u8, features: &mut FixedFeatureOptions) -> Result<(), String> {
    if x5 & !EXT5_KNOWN != 0 {
        return Err(format!("unsupported grand-v5 extension byte 0x{x5:02x}"));
    }
    if x5 & EXT5_COPYPOST != 0 {
        features.copypost_mode = COPYPOST_FULL;
        features.copypost_ablate = CP_AB_NO_EVIDENCE;
    }
    features.preconditioner = x5 & EXT5_PRECOND != 0;
    if x5 & EXT5_TEXTPRIOR != 0 {
        features.text_prior_mode = CANONICAL_TEXT_PRIOR_MODE;
    }
    if x5 & EXT5_INFOMASS != 0 {
        features.info_mass = INFOMASS_PRESET36;
    }
    if x5 & EXT5_WIKICTX != 0 {
        features.wiki_mask = WIKI_ALL;
    }
    if x5 & EXT5_SSEGEOM != 0 {
        features.count_decay95 = true;
        features.sse_cascade_geometry = 2;
    }
    features.reanchor = x5 & EXT5_REANCHOR != 0;
    features.cm2_confidence = x5 & EXT5_CM2CONF != 0;
    if features.wiki_mask != 0 && features.crown2 & CROWN2_WORDMATCH != 0 {
        return Err("grand-v6 wikictx stream conflicts with crown2 word-match lanes".into());
    }
    Ok(())
}

fn parse_header_bytes(
    header: &[u8; HEADER_LEN],
) -> Result<(usize, bool, FixedFeatureOptions, PreprocContainer), String> {
    if &header[..4] != MAGIC {
        return Err("compressed file does not start with the PIPR magic".into());
    }
    let version = header[4];
    let codec = header[5];
    let byte6 = header[6];
    let byte7 = header[7];
    let zoo32: bool;
    let mut features = FixedFeatureOptions::legacy();

    match (version, codec) {
        (VERSION_LEGACY, CODEC_FIXED_DIRECT) => {
            if byte6 & !(FLAG_ZOO32 as u8) != 0 {
                return Err(format!(
                    "unsupported legacy codec flags {byte6}; experimental p26 text-flag files use a conflicting pre-integration slot layout and are not grand-v2 compatible"
                ));
            }
            zoo32 = byte6 & (FLAG_ZOO32 as u8) != 0;
            if byte7 == 0 {
                // Exact final-merge stream.
            } else if byte7 == 7 {
                // p19 compatibility: variant 7 was pure confidence-skip M128.
                features.conf_skip_margin = 128;
            } else if byte7 == 35 {
                // p19 compatibility: variant 35 was pure confidence-skip M64.
                features.conf_skip_margin = 64;
            } else {
                return Err(format!(
                    "unsupported legacy attack-variant/reserved header byte {byte7}"
                ));
            }
        }
        (VERSION_LEGACY, CODEC_FIXED_GRAND) => {
            // p21 compatibility: version-1/codec-2 meant SSE-only calibration
            // before p25 independently reused codec id 2 for version 2.
            if byte7 != 0 {
                return Err("nonzero reserved byte in legacy SSE header".into());
            }
            if byte6 & !(LEGACY_SSE_FLAG_ZOO32 | LEGACY_SSE_FLAG_SSE) != 0 {
                return Err(format!("unsupported legacy SSE codec flags {byte6}"));
            }
            zoo32 = byte6 & LEGACY_SSE_FLAG_ZOO32 != 0;
            features.sse = byte6 & LEGACY_SSE_FLAG_SSE != 0;
        }
        (VERSION_GRAND, CODEC_FIXED_GRAND) => {
            let flags = byte6 as u16 | ((byte7 as u16) << 8);
            if flags & LEVEL_FLAG != 0 {
                let level = flags & LEVEL_VALUE_MASK;
                let level = u8::try_from(level)
                    .ok()
                    .filter(|&lv| (1..=9).contains(&lv))
                    .ok_or_else(|| format!("unsupported compression level metadata {level}"))?;
                let (lz, lf) = level_features(level)?;
                zoo32 = lz;
                features = lf;
            } else {
                zoo32 = flags & FLAG_ZOO32 != 0;
                features = features_from_flags(flags)?;
            }
        }
        (VERSION_CROWN2, CODEC_FIXED_GRAND) => {
            let flags = byte6 as u16 | ((byte7 as u16) << 8);
            zoo32 = flags & FLAG_ZOO32 != 0;
            features = features_from_flags(flags)?;
            let xbyte = header[8];
            if xbyte & !EXT_KNOWN != 0 {
                return Err(format!(
                    "unsupported grand-v4 extended feature byte 0x{xbyte:02x}"
                ));
            }
            if xbyte & CROWN2_WMATCHBIG != 0 && xbyte & CROWN2_WORDMATCH == 0 {
                return Err("extended bit 0x20 without word-match bit 0x01".into());
            }
            features.crown2 = xbyte & CROWN2_KNOWN;
            features.diet2 = xbyte & EXT_DIET2 != 0;
            let mut lenbytes = [0u8; 8];
            if xbyte & EXT_V5_MORE != 0 {
                // The byte8 escape makes byte9 the grand-v5 extension byte and
                // shifts the streaming length field to bytes 10..15.  Both are
                // inside the fixed 16-byte prefix read by the CLI, so streaming
                // parse is exact and never buffers the arithmetic payload.
                let x5 = header[9];
                apply_ext5_features(x5, &mut features)?;
                lenbytes[2..].copy_from_slice(&header[10..HEADER_LEN]);
            } else {
                lenbytes[1..].copy_from_slice(&header[9..HEADER_LEN]);
            }
            let n64 = u64::from_be_bytes(lenbytes);
            let n = usize::try_from(n64).map_err(|_| "compressed length does not fit in usize")?;
            return Ok((n, zoo32, features, PreprocContainer::None));
        }
        (VERSION_REGISTRY, CODEC_FIXED_GRAND) => {
            let flags = byte6 as u16 | ((byte7 as u16) << 8);
            zoo32 = flags & FLAG_ZOO32 != 0;
            features = features_from_flags(flags)?;
            let xbyte = header[8];
            if xbyte & !EXT_KNOWN != 0 {
                return Err(format!(
                    "unsupported version-5 byte8 feature byte 0x{xbyte:02x}"
                ));
            }
            if xbyte & EXT_V5_MORE == 0 {
                return Err(
                    "version-5 registry container missing the mandatory byte9-present marker"
                        .into(),
                );
            }
            if xbyte & CROWN2_WMATCHBIG != 0 && xbyte & CROWN2_WORDMATCH == 0 {
                return Err("extended bit 0x20 without word-match bit 0x01".into());
            }
            features.crown2 = xbyte & CROWN2_KNOWN;
            features.diet2 = xbyte & EXT_DIET2 != 0;
            apply_ext5_features(header[9], &mut features)?;
            let xv8 = header[10];
            // Byte10 0x80 means that chained extension bytes physically follow
            // this fixed header.  They cannot fit in the 16-byte prefix, so
            // this base parser deliberately validates only the escape marker;
            // the streaming decoder reads/applies the chained byte before
            // arithmetic decoding.  All non-escape byte10 bits are allocated
            // in the central registry above.
            if xv8 & !(EXTV8_KNOWN | EXTV8_FUTURE_ESCAPE) != 0 {
                return Err(format!(
                    "unsupported grand-v8+ byte10 feature byte 0x{xv8:02x}"
                ));
            }
            features.confrows_ppmd = xv8 & EXTV8_CONFROWS_PPMD != 0;
            features.sparsematch = xv8 & EXTV8_SPARSEMATCH != 0;
            features.record = xv8 & EXTV8_RECORD != 0;
            features.pos2lite = if xv8 & EXTV8_POS2LITE != 0 {
                CANONICAL_POS2LITE_SPEC
            } else {
                0
            };
            features.dmc = xv8 & EXTV8_DMC != 0;
            if features.dmc {
                features.dmc_node_bits = CANONICAL_DMC_NODE_BITS;
            }
            features.dmc_copy_gate = false;
            if xv8 & EXTV8_NUMERIC != 0 {
                features.numeric_lms = true;
                features.numeric_hand = true;
            }
            let preproc = if xv8 & EXTV8_PP41 != 0 {
                PreprocContainer::Pp41
            } else {
                PreprocContainer::None
            };
            let mut lenbytes = [0u8; 8];
            lenbytes[3..].copy_from_slice(&header[11..HEADER_LEN]);
            let n64 = u64::from_be_bytes(lenbytes);
            let n = usize::try_from(n64).map_err(|_| "compressed length does not fit in usize")?;
            return Ok((n, zoo32, features, preproc));
        }
        (_, _) => {
            return Err(format!(
                "unsupported PIPR version/codec combination {version}/{codec}"
            ))
        }
    }

    let mut lenbytes = [0u8; 8];
    lenbytes.copy_from_slice(&header[8..HEADER_LEN]);
    let n64 = u64::from_be_bytes(lenbytes);
    let n = usize::try_from(n64).map_err(|_| "compressed length does not fit in usize")?;
    Ok((n, zoo32, features, PreprocContainer::None))
}

fn feature_string(features: FixedFeatureOptions) -> String {
    format!(
        "match={} align4={} align16={} sse={} textmask={} confskip={} ppmd={} crown2=0x{:02x} diet2={} copypost={} cpablate={} precond={} precondstride={} textprior={} infomass={} wikictx={} decay95={} ssegeom={} sseqbits={} ssestages={}/{}/{} reanchor={} cm2conf={} subshadow={} confrows_ppmd={} sparsematch={} record={} pos2lite={} dmc={} dmcgate={} dmcgeom={} synskel={} balancemask={} utf8mask={} u16res={} xray2dmask={} numcolmask={} domainkeymask={} osdbrow={} osdbrowmask={} saospecmask={} zipstructmask={} numeric_lms={} numeric_hand={} linemodel={} capstate={} gapjoint={} xword={} xmlattr={} typestream={} dietprofile={} mo={} mc={} mw={} sv={}",
        features.match_model,
        features.align4,
        features.align16,
        features.sse,
        features.text_mask,
        features.conf_skip_margin,
        features.ppmd,
        features.crown2,
        features.diet2,
        features.copypost_mode,
        features.copypost_ablate,
        features.preconditioner,
        features.precond_stride,
        features.text_prior_mode,
        features.info_mass,
        features.wiki_mask,
        features.count_decay95,
        features.sse_cascade_geometry,
        features.sse_cascade_qbits,
        features.sse_cascade_stage_bits[0],
        features.sse_cascade_stage_bits[1],
        features.sse_cascade_stage_bits[2],
        features.reanchor,
        features.cm2_confidence,
        features.subshadow,
        features.confrows_ppmd,
        features.sparsematch,
        features.record,
        features.pos2lite,
        features.dmc,
        features.dmc_copy_gate,
        features.dmc_node_bits,
        features.synskel_mode,
        features.balance_mask,
        features.utf8_mask,
        features.u16res,
        features.xray2d_mask,
        features.numcol_mask,
        features.domainkey_mask,
        features.osdbrow,
        features.osdbrow_mask,
        features.saospec_mask,
        features.zipstruct_mask,
        features.numeric_lms,
        features.numeric_hand,
        features.linemodel,
        features.capstate,
        features.gapjoint,
        features.xword,
        features.xmlattr_mask,
        features.typestream_mask,
        features.diet_profile.name(),
        features.match_orders,
        features.match_backward_cap,
        features.match_ways,
        features.sse_variant,
    )
}

fn codec_label(features: FixedFeatureOptions) -> &'static str {
    if features.copypost_mode != COPYPOST_OFF
        || features.preconditioner
        || features.precond_stride != 1
        || features.text_prior_mode != 0
        || features.info_mass != INFOMASS_OFF
        || features.wiki_mask != 0
        || features.count_decay95
        || features.sse_cascade_geometry != 0
        || features.reanchor
        || features.cm2_confidence
        || features.subshadow != SUBSHADOW_OFF
        || features.confrows_ppmd
        || features.sparsematch
        || features.record
        || features.pos2lite != 0
        || features.dmc
        || features.numeric_lms
        || features.numeric_hand
        || features.linemodel
        || features.capstate
        || features.gapjoint
        || features.xword
        || features.xmlattr_mask != 0
        || features.typestream_mask != 0
        || features.synskel_mode != SYNSKEL_OFF
        || features.balance_mask != BALANCE_OFF
        || features.utf8_mask != UTF8_OFF
        || features.u16res
        || features.xray2d_mask != XRAY2D_OFF
        || features.numcol_mask != NUMCOL_OFF
        || features.domainkey_mask != DOMAINKEY_OFF
        || features.osdbrow
        || features.saospec_mask != SAOSPEC_OFF
        || features.zipstruct_mask != ZIPSTRUCT_OFF
        || features.precond_stride != 1
        || features.sse_cascade_qbits != SSE_CASCADE_CANONICAL_QBITS
        || features.sse_cascade_stage_bits != SSE_CASCADE_PRESET_STAGE_BITS
    {
        if features.synskel_mode != SYNSKEL_OFF
            && features.balance_mask != BALANCE_OFF
            && features.utf8_mask != UTF8_OFF
            && features.sse_cascade_qbits == SSE13_QBITS
        {
            if features.xray2d_mask != XRAY2D_OFF
                && features.numcol_mask == NUMCOL_ALL
                && features.domainkey_mask == DOMAINKEY_ALL
                && features.osdbrow
                && features.saospec_mask == SAOSPEC_ALL
                && features.zipstruct_mask == ZIPSTRUCT_ALL
                && features.precond_stride == 4
            {
                "grandv15"
            } else if features.xray2d_mask != XRAY2D_OFF
                && features.numcol_mask == NUMCOL_ALL
                && features.domainkey_mask == DOMAINKEY_ALL
                && features.precond_stride == 4
            {
                "grandv14-ablated"
            } else if features.xray2d_mask != XRAY2D_OFF {
                "grandv13+u16res+xray2d"
            } else if features.u16res {
                "grandv13+u16res"
            } else {
                "grandv13"
            }
        } else if features.synskel_mode != SYNSKEL_OFF
            || features.balance_mask != BALANCE_OFF
            || features.utf8_mask != UTF8_OFF
            || features.u16res
            || features.numcol_mask != NUMCOL_OFF
            || features.osdbrow
            || features.saospec_mask != SAOSPEC_OFF
            || features.zipstruct_mask != ZIPSTRUCT_OFF
            || features.sse_cascade_qbits != SSE_CASCADE_CANONICAL_QBITS
            || features.sse_cascade_stage_bits != SSE_CASCADE_PRESET_STAGE_BITS
        {
            "grandv13-ablated"
        } else if features.linemodel
            && features.capstate
            && features.gapjoint
            && features.xword
            && features.xmlattr_mask != 0
            && features.typestream_mask != 0
        {
            "grandv12"
        } else if features.linemodel
            || features.capstate
            || features.gapjoint
            || features.xword
            || features.xmlattr_mask != 0
            || features.typestream_mask != 0
        {
            "grandv12-ablated"
        } else if features.numeric_lms || features.numeric_hand {
            if features.subshadow != SUBSHADOW_OFF || features.dmc_copy_gate {
                "grandv11+numeric"
            } else {
                "grandv10+numeric"
            }
        } else if features.subshadow != SUBSHADOW_OFF && features.dmc_copy_gate {
            "grandv11"
        } else if features.subshadow != SUBSHADOW_OFF {
            "grandv11-no-dmcgate"
        } else if features.dmc_copy_gate {
            "grandv11-no-subshadow"
        } else if features.pos2lite != 0 || features.dmc {
            "grandv10"
        } else if features.confrows_ppmd || features.sparsematch || features.record {
            "grandv8"
        } else if features.reanchor || features.cm2_confidence {
            "grandv7"
        } else if features.info_mass != INFOMASS_OFF
            || features.wiki_mask != 0
            || features.count_decay95
            || features.sse_cascade_geometry != 0
        {
            "grandv6"
        } else {
            "grandv5"
        }
    } else if features.diet2 {
        "grandv4+diet2"
    } else if features.crown2 != 0 {
        "grandv4+crown2"
    } else if features.ppmd {
        "grandv3+ppmd"
    } else if features.any() {
        "grandv2"
    } else {
        "legacy"
    }
}

fn looks_like_generic_text(data: &[u8]) -> bool {
    // Fixed-prefix deterministic classifier: at least 75% printable ASCII or
    // tab/LF/CR in up to the first 4 KiB.  The resulting model bit is
    // transmitted in the v5 extension byte, so the decoder reads metadata and
    // does not need to reproduce this classification.
    let sample = &data[..data.len().min(4096)];
    if sample.is_empty() {
        return false;
    }
    let printable = sample
        .iter()
        .filter(|&&b| (32..=126).contains(&b) || matches!(b, b'\t' | b'\n' | b'\r'))
        .count();
    printable * 4 >= sample.len() * 3
}

fn read_bounded_prefix<R: Read>(reader: &mut R, capacity: usize) -> io::Result<Vec<u8>> {
    let mut out = Vec::with_capacity(capacity);
    let mut buf = [0u8; 4096];
    while out.len() < capacity {
        let want = buf.len().min(capacity - out.len());
        match reader.read(&mut buf[..want]) {
            Ok(0) => break,
            Ok(n) => out.extend_from_slice(&buf[..n]),
            Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
            Err(err) => return Err(err),
        }
    }
    Ok(out)
}

fn normalized_path(path: &str) -> Option<PathBuf> {
    if let Ok(canonical) = fs::canonicalize(path) {
        return Some(canonical);
    }
    let path = Path::new(path);
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        env::current_dir().ok()?.join(path)
    };
    if let (Some(parent), Some(name)) = (absolute.parent(), absolute.file_name()) {
        if let Ok(parent) = fs::canonicalize(parent) {
            return Some(parent.join(name));
        }
    }
    Some(absolute)
}

fn paths_may_alias(input: &str, output: &str) -> bool {
    if input == output {
        return true;
    }
    if let (Some(a), Some(b)) = (normalized_path(input), normalized_path(output)) {
        if a == b {
            return true;
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if let (Ok(a), Ok(b)) = (fs::metadata(input), fs::metadata(output)) {
            // Canonical paths do not notice hard links.  Device+inode equality
            // does, which matters because creating the output would otherwise
            // truncate the still-unread input.
            if a.dev() == b.dev() && a.ino() == b.ino() {
                return true;
            }
        }
    }
    false
}

/// RAII cleanup for try-both side files.  The final container is written only
/// after both compressed candidates exist, so a failed encode never leaves a
/// truncated output; temporary candidates are removed on every normal error
/// path as well as success.
struct TempFileGuard {
    path: PathBuf,
}

impl TempFileGuard {
    fn byte_len(&self) -> io::Result<usize> {
        let len = fs::metadata(&self.path)?.len();
        usize::try_from(len).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "temporary file length does not fit in usize",
            )
        })
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

fn create_temp_file(output_path: &str, label: &str) -> Result<(File, TempFileGuard), String> {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    for attempt in 0..100u128 {
        let path = PathBuf::from(format!(
            "{}.pipr-tmp-{}-{}-{}",
            output_path,
            label,
            std::process::id(),
            nonce + attempt
        ));
        match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(file) => return Ok((file, TempFileGuard { path })),
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => {
                return Err(format!(
                    "cannot create temporary {} candidate {}: {err}",
                    label,
                    path.display()
                ))
            }
        }
    }
    Err(format!(
        "cannot allocate a unique temporary {} candidate path near {}",
        label, output_path
    ))
}

fn encode_candidate_to_temp<R: Read>(
    input: R,
    output_path: &str,
    label: &str,
    zoo32: bool,
    features: FixedFeatureOptions,
    history_len_hint: Option<usize>,
) -> Result<(TempFileGuard, usize, usize, String), String> {
    let (file, guard) = create_temp_file(output_path, label)?;
    let (input_bytes, report) = adaptive_encode_stream_with_feature_options_and_window(
        input,
        file,
        zoo32,
        features,
        None,
        history_len_hint,
    )
    .map_err(|e| format!("streaming encode failed for temporary {label} candidate: {e}"))?;
    let payload_len = guard.byte_len().map_err(|e| {
        format!(
            "cannot stat temporary {label} candidate {}: {e}",
            guard.path.display()
        )
    })?;
    Ok((guard, input_bytes, payload_len, report))
}

/// Streaming byte equality used by the E8E9 candidate deduplication
/// optimization.  If the length-preserving transform is byte-identity on an
/// input, compressing it again would be a bit-exact duplicate of the raw
/// candidate; skipping that duplicate is encode-time-only and cannot change
/// selection because ties prefer raw.
fn files_have_same_bytes(a: &str, b: &Path) -> Result<bool, String> {
    let meta_a = fs::metadata(a).map_err(|e| format!("cannot stat {a}: {e}"))?;
    let meta_b = fs::metadata(b).map_err(|e| format!("cannot stat {}: {e}", b.display()))?;
    if meta_a.len() != meta_b.len() {
        return Ok(false);
    }
    let mut fa = File::open(a).map_err(|e| format!("cannot reopen {a}: {e}"))?;
    let mut fb = File::open(b).map_err(|e| format!("cannot reopen {}: {e}", b.display()))?;
    let mut ba = [0u8; 64 * 1024];
    let mut bb = [0u8; 64 * 1024];
    loop {
        let na = fa
            .read(&mut ba)
            .map_err(|e| format!("cannot compare {a}: {e}"))?;
        let nb = fb
            .read(&mut bb)
            .map_err(|e| format!("cannot compare {}: {e}", b.display()))?;
        if na != nb || ba[..na] != bb[..nb] {
            return Ok(false);
        }
        if na == 0 {
            return Ok(true);
        }
    }
}

/// Completed raw arithmetic candidate.  The temporary payload file must stay
/// alive until the selection copy finishes; the guard therefore travels with
/// the outcome.
struct RawCandidate {
    guard: TempFileGuard,
    payload_len: usize,
    report: String,
}

struct Pp41Candidate {
    guard: TempFileGuard,
    bundle_len: usize,
    payload_len: usize,
    report: String,
}

struct E8e9Candidate {
    guard: Option<TempFileGuard>,
    identical: bool,
    payload_len: usize,
    report: Option<String>,
}

/// Encode the raw arithmetic candidate from a fresh streaming handle on the
/// input.  This is byte-exact with the historical sequential path, which fed
/// the encoder the already-open input handle (optionally chained behind the
/// 4 KiB auto-text-prior replay prefix): that chained reconstruction emits
/// exactly the input file's bytes, so reopening the same regular file yields
/// the identical byte stream.
fn encode_raw_candidate(
    input_path: &str,
    output_path: &str,
    zoo32: bool,
    features: FixedFeatureOptions,
    expected_len: usize,
) -> Result<RawCandidate, String> {
    let input = File::open(input_path)
        .map_err(|e| format!("cannot reopen {input_path} for the raw candidate: {e}"))?;
    let (guard, input_bytes, payload_len, report) = encode_candidate_to_temp(
        input,
        output_path,
        "raw",
        zoo32,
        features,
        Some(expected_len),
    )?;
    if input_bytes != expected_len {
        return Err(format!(
            "input {} changed while encoding: stat length {} but streamed {} bytes",
            input_path, expected_len, input_bytes
        ));
    }
    Ok(RawCandidate {
        guard,
        payload_len,
        report,
    })
}

/// Build the PP41 identifier-substitution bundle and encode it as a complete
/// arithmetic candidate.  This is the same work as the historical sequential
/// path: the transform is a global two-pass dictionary transform, so the input
/// is read fully, transformed, spooled, and the in-memory copies dropped before
/// the arithmetic encode streams the bundle back from its temporary file.
fn encode_pp41_candidate(
    input_path: &str,
    output_path: &str,
    zoo32: bool,
    features: FixedFeatureOptions,
    expected_len: usize,
) -> Result<Pp41Candidate, String> {
    let data = fs::read(input_path)
        .map_err(|e| format!("cannot reread {input_path} for PP41 transform: {e}"))?;
    if data.len() != expected_len {
        return Err(format!(
            "input {} changed while encoding: stat length {} but reread {} bytes",
            input_path,
            expected_len,
            data.len()
        ));
    }
    let bundle = pipr::preproc::transform_ident512(&data)
        .map_err(|e| format!("PP41 forward transform failed: {e}"))?;
    let bundle_len = bundle.len();
    drop(data);
    let (mut bundle_file, bundle_guard) = create_temp_file(output_path, "bundle")?;
    bundle_file
        .write_all(&bundle)
        .map_err(|e| format!("cannot write temporary PP41 bundle: {e}"))?;
    drop(bundle_file);
    drop(bundle);
    let (pp_guard, pp_input_bytes, pp_payload_len, pp_report) = {
        let bundle_input = File::open(&bundle_guard.path).map_err(|e| {
            format!(
                "cannot reopen temporary PP41 bundle {}: {e}",
                bundle_guard.path.display()
            )
        })?;
        encode_candidate_to_temp(
            bundle_input,
            output_path,
            "pp41",
            zoo32,
            features,
            Some(bundle_len),
        )?
    };
    if pp_input_bytes != bundle_len {
        return Err(format!(
            "internal PP41 bundle streaming mismatch: expected {bundle_len} but streamed {pp_input_bytes} bytes"
        ));
    }
    drop(bundle_guard);
    Ok(Pp41Candidate {
        guard: pp_guard,
        bundle_len,
        payload_len: pp_payload_len,
        report: pp_report,
    })
}

/// Run the length-preserving E8E9 forward transform and, unless the transform
/// is byte-identical to the input, encode the transformed stream as a complete
/// arithmetic candidate.  A byte-identical transform skips the encode exactly
/// as the historical sequential path did: its bitstream would equal the raw
/// candidate's while paying one extra chained-extension byte, so it can never
/// win the strict complete-container comparison.
fn encode_e8e9_candidate(
    input_path: &str,
    output_path: &str,
    zoo32: bool,
    features: FixedFeatureOptions,
    expected_len: usize,
) -> Result<E8e9Candidate, String> {
    let e8_input = File::open(input_path)
        .map_err(|e| format!("cannot reopen {input_path} for E8E9 transform: {e}"))?;
    let (mut e8_data_file, e8_data_guard) = create_temp_file(output_path, "e8e9-input")?;
    let e8_copied =
        pipr::e8e9::copy_transformed(e8_input, &mut e8_data_file, pipr::e8e9::Direction::Forward)
            .map_err(|e| format!("E8E9 forward transform failed: {e}"))?;
    if e8_copied != expected_len as u64 {
        return Err(format!(
            "input {} changed while encoding: stat length {} but E8E9 transformed {} bytes",
            input_path, expected_len, e8_copied
        ));
    }
    drop(e8_data_file);
    let identical = files_have_same_bytes(input_path, &e8_data_guard.path)?;
    if identical {
        return Ok(E8e9Candidate {
            guard: None,
            identical: true,
            payload_len: 0,
            report: None,
        });
    }
    let (guard, e8_input_bytes, payload_len, report) = {
        let e8_transformed_input = File::open(&e8_data_guard.path).map_err(|e| {
            format!(
                "cannot reopen temporary E8E9 input {}: {e}",
                e8_data_guard.path.display()
            )
        })?;
        encode_candidate_to_temp(
            e8_transformed_input,
            output_path,
            "e8e9",
            zoo32,
            features,
            Some(expected_len),
        )?
    };
    if e8_input_bytes != expected_len {
        return Err(format!(
            "internal E8E9 streaming mismatch: expected {expected_len} but streamed {e8_input_bytes} bytes"
        ));
    }
    drop(e8_data_guard);
    Ok(E8e9Candidate {
        guard: Some(guard),
        identical: false,
        payload_len,
        report: Some(report),
    })
}

/// Encode the arithmetic candidates.  They are independent complete encodings
/// of independent inputs (the raw bytes, the PP41 bundle, and optionally the
/// E8E9-transformed bytes): each constructs a fresh model instance, the codec
/// carries no shared mutable model state (immutable const tables, one
/// deterministically initialized `OnceLock` table, and write-only diagnostic
/// atomics are the only statics), and selection consumes only the resulting
/// lengths.  Execution order and concurrency therefore cannot influence the
/// emitted stream, which makes the parallel schedule bit-exact by construction.
///
/// `cand_threads == 1` is the exact historical sequential order raw, PP41,
/// E8E9.  `2`/`3` run a greedy work queue over scoped threads.  Candidates are
/// issued in canonical order and each worker pulls the next one as soon as it
/// frees, so at most `cand_threads` model instances exist concurrently.  The
/// main thread is always one worker.  Errors keep canonical candidate
/// precedence independent of completion order, and thread-spawn failure
/// degrades to fewer workers rather than failing the encode.
fn encode_candidates(
    input_path: &str,
    output_path: &str,
    zoo32: bool,
    features: FixedFeatureOptions,
    expected_len: usize,
    include_e8e9: bool,
    cand_threads: usize,
) -> Result<(RawCandidate, Pp41Candidate, Option<E8e9Candidate>), String> {
    if cand_threads <= 1 {
        let raw = encode_raw_candidate(input_path, output_path, zoo32, features, expected_len)?;
        let pp41 = encode_pp41_candidate(input_path, output_path, zoo32, features, expected_len)?;
        let e8e9 = if include_e8e9 {
            Some(encode_e8e9_candidate(
                input_path,
                output_path,
                zoo32,
                features,
                expected_len,
            )?)
        } else {
            None
        };
        return Ok((raw, pp41, e8e9));
    }

    // Candidate slots in canonical order: 0 = raw, 1 = PP41, 2 = E8E9.  The
    // queue carries each enabled index exactly once, and each result slot is
    // written exactly once before the worker loops terminate.
    enum Slot {
        Raw(Result<RawCandidate, String>),
        Pp41(Result<Pp41Candidate, String>),
        E8e9(Result<E8e9Candidate, String>),
    }

    let run_one = |index: u8| -> Slot {
        match index {
            0 => Slot::Raw(encode_raw_candidate(
                input_path,
                output_path,
                zoo32,
                features,
                expected_len,
            )),
            1 => Slot::Pp41(encode_pp41_candidate(
                input_path,
                output_path,
                zoo32,
                features,
                expected_len,
            )),
            _ => Slot::E8e9(encode_e8e9_candidate(
                input_path,
                output_path,
                zoo32,
                features,
                expected_len,
            )),
        }
    };

    let indices: Vec<u8> = if include_e8e9 {
        vec![0, 1, 2]
    } else {
        vec![0, 1]
    };
    let queue: std::sync::Mutex<std::collections::VecDeque<u8>> =
        std::sync::Mutex::new(indices.into());
    let results: std::sync::Mutex<Vec<Option<Slot>>> =
        std::sync::Mutex::new(vec![None, None, None]);

    // One worker loop shared by the main thread and every spawned worker:
    // pull the next unstarted candidate, run it without holding any lock, and
    // publish its outcome.  Workers exit when the queue is empty.
    let worker = || loop {
        let next = queue
            .lock()
            .expect("candidate queue lock poisoned")
            .pop_front();
        let Some(index) = next else { break };
        let outcome = run_one(index);
        results.lock().expect("candidate results lock poisoned")[index as usize] = Some(outcome);
    };

    std::thread::scope(|scope| {
        // cand_threads total workers including the main thread, so at most
        // cand_threads - 1 extra OS threads are needed.
        let mut handles = Vec::new();
        for ordinal in 1..cand_threads {
            let name = format!("pipr-cand-{ordinal}");
            match std::thread::Builder::new()
                .name(name)
                .spawn_scoped(scope, &worker)
            {
                Ok(handle) => handles.push(handle),
                // Thread creation failed: keep the remaining workers and let
                // the main thread absorb the work inline.
                Err(_) => break,
            }
        }
        worker();
        for handle in handles {
            // With panic=abort a panicking worker terminates the process
            // exactly as a sequential panic would; this join arm only exists
            // for unwind-configured builds, where a lost candidate result is
            // reported as an encode error rather than silently dropped.
            handle
                .join()
                .unwrap_or_else(|_| panic!("candidate worker thread panicked"));
        }
    });

    let mut slots = results
        .into_inner()
        .expect("candidate results lock poisoned");
    // Canonical error precedence matches the sequential schedule: raw first,
    // then PP41, then E8E9, independent of completion order.
    let raw = match slots[0].take().expect("raw candidate always executes") {
        Slot::Raw(result) => result?,
        _ => unreachable!("raw slot carries only the raw outcome"),
    };
    let pp41 = match slots[1].take().expect("PP41 candidate always executes") {
        Slot::Pp41(result) => result?,
        _ => unreachable!("PP41 slot carries only the PP41 outcome"),
    };
    let e8e9 = if include_e8e9 {
        Some(
            match slots[2].take().expect("E8E9 candidate always executes") {
                Slot::E8e9(result) => result?,
                _ => unreachable!("E8E9 slot carries only the E8E9 outcome"),
            },
        )
    } else {
        None
    };
    Ok((raw, pp41, e8e9))
}

fn run() -> Result<(), String> {
    let mut args = parse_args()?;
    if args.history_window.is_some() && !args.raw {
        return Err(
            "--match-window changes the model and is experimental; it requires --raw streams"
                .into(),
        );
    }
    if paths_may_alias(&args.input, &args.output) {
        return Err("input and output must be different files when streaming".into());
    }
    match args.mode.as_str() {
        "c" => {
            let input_meta = fs::metadata(&args.input)
                .map_err(|e| format!("cannot stat {}: {e}", args.input))?;
            if !args.raw && !input_meta.is_file() {
                return Err(
                    "self-describing container encoding requires a regular input file so its length is known; use --raw for streaming special files"
                        .into(),
                );
            }
            let expected_len = usize::try_from(input_meta.len())
                .map_err(|_| "input length does not fit in usize")?;
            let mut input =
                File::open(&args.input).map_err(|e| format!("cannot read {}: {e}", args.input))?;

            // Auto text-prior selection is encode-side input classification,
            // but never hidden state: the selected mode is transmitted as a
            // v5 extension bit.  Streaming reads only the fixed 4 KiB classifier
            // prefix and then replays that prefix ahead of the remaining file;
            // it does not buffer the input.  Raw streams remain explicitly
            // flag-controlled for reproducible ablations.
            let mut prefix = None;
            if !args.raw
                && args.auto_text_prior
                && !args.text_prior_explicit
                && args.features.text_prior_mode == 0
            {
                let p = read_bounded_prefix(&mut input, 4096)
                    .map_err(|e| format!("cannot read {}: {e}", args.input))?;
                if looks_like_generic_text(&p) {
                    args.features.text_prior_mode = CANONICAL_TEXT_PRIOR_MODE;
                }
                prefix = Some(p);
            }
            let input_stream: Box<dyn Read> = if let Some(prefix) = prefix {
                Box::new(io::Cursor::new(prefix).chain(input))
            } else {
                Box::new(input)
            };

            if !args.raw {
                // Validate the model-half of the chained registry before paying
                // for any arithmetic candidate.  The final byte can additionally
                // carry E8E9 selection metadata and is therefore recomputed after
                // preprocessing selection.
                let _ = chained_extension_bytes(args.features, PreprocContainer::None)?;
            }

            if args.parallel {
                // PIPRPARC is an explicitly opted-in outer container.  The nested
                // metadata is exactly the canonical registry image at arithmetic
                // length zero; only representation selection moves to per-chunk
                // outer-table opcodes.
                let model_meta =
                    canonical_length_zero_model_meta(args.zoo32, args.features, args.level)?;
                let (meta_zoo32, meta_features) = parse_canonical_model_meta(&model_meta)?;
                if meta_zoo32 != args.zoo32 || meta_features != args.features {
                    return Err("internal PIPRPARC model metadata roundtrip mismatch".into());
                }
                let memory_budget_bytes = args
                    .parallel_memory_mib
                    .map(|v| mib_to_bytes(v, "--parallel-memory-mib"))
                    .transpose()?;
                let worker_memory_bytes = args
                    .worker_memory_mib
                    .map(|v| mib_to_bytes(v, "--worker-memory-mib"))
                    .transpose()?;
                let user_reserve_bytes =
                    mib_to_bytes(args.parallel_reserve_mib, "--parallel-reserve-mib")?;
                let options = ParcEncodeOptions {
                    threads: args.parallel_threads,
                    chunk_policy: args.chunk_policy,
                    chunk_size: args.chunk_size,
                    candidate_policy: args.candidate_policy,
                    user_reserve_bytes,
                    worker_memory_bytes,
                    memory_budget_bytes,
                };
                let summary = pipr::chunked::encode_parc_container(
                    Path::new(&args.input),
                    Path::new(&args.output),
                    &model_meta,
                    args.zoo32,
                    args.features,
                    options,
                )?;
                eprintln!(
                    "codec={} zoo32={} {} piprparc=1 chunk_class=0x{:02x} chunk_policy={} candidate_policy={} chunks={} nominal_chunk={} workers={} requested_workers={} physical_cores={} memory_cap={} repr_raw={} repr_store={} repr_e8e9={} repr_pp41={} compressed={} payload={} bpb={:.6} seconds={:.3} mbps={:.3}",
                    codec_label(args.features),
                    args.zoo32,
                    feature_string(args.features),
                    summary.size_class,
                    args.chunk_policy.label(),
                    args.candidate_policy.label(),
                    summary.chunk_count,
                    summary.nominal_chunk_len,
                    summary.worker_plan.workers,
                    summary.worker_plan.requested,
                    summary.worker_plan.core_cap,
                    summary.worker_plan.memory_cap,
                    summary.representation_counts[0],
                    summary.representation_counts[1],
                    summary.representation_counts[2],
                    summary.representation_counts[3],
                    summary.container_bytes,
                    summary.payload_bytes,
                    if summary.total_input_len == 0 {
                        0.0
                    } else {
                        8.0 * summary.container_bytes as f64 / summary.total_input_len as f64
                    },
                    summary.wall_seconds,
                    if summary.wall_seconds > 0.0 {
                        summary.total_input_len as f64 / summary.wall_seconds / 1_000_000.0
                    } else {
                        0.0
                    },
                );
                return Ok(());
            }

            if !args.raw && args.preproc {
                // Reversible preprocessing selection is deliberately exhaustive
                // rather than heuristic: raw, PP41, and optionally E8E9
                // representations are independent candidates and the smallest
                // arithmetic payload is emitted.  Ties select raw, then PP41,
                // preserving the incumbent canonical stream in tie domains.
                // Consequently preprocessing can never regress compressed size
                // relative to the same model without preprocessing; its cost is
                // encoder time, temporary I/O, and transform memory only.
                // Validate the model feature encoding before paying for any candidate.
                let _ = header_bytes_with_preproc(
                    expected_len,
                    args.zoo32,
                    args.features,
                    args.level,
                    PreprocContainer::None,
                )?;
                let started = Instant::now();
                // The arithmetic candidates are independent complete encodings;
                // `encode_candidates` may overlap them on scoped threads without
                // any influence on their outputs.  The thread count is a pure
                // scheduling control: `--cand-threads` overrides, otherwise
                // inputs up to CAND_PARALLEL_MAX_INPUT overlap candidates and
                // larger inputs keep the exact historical sequential schedule
                // as a memory precaution (parallel candidates multiply peak memory).
                let cand_threads = args.cand_threads.unwrap_or_else(|| {
                    if expected_len <= CAND_PARALLEL_MAX_INPUT {
                        3
                    } else {
                        1
                    }
                });
                let (raw, pp41, e8) = encode_candidates(
                    &args.input,
                    &args.output,
                    args.zoo32,
                    args.features,
                    expected_len,
                    args.e8e9,
                    cand_threads,
                )?;
                let raw_guard = raw.guard;
                let raw_payload_len = raw.payload_len;
                let raw_report = raw.report;
                // The raw worker already verified exact input length; the log
                // denominator is therefore the same value the sequential path
                // returned after streaming the complete input.
                let input_bytes = expected_len;
                let pp_guard = pp41.guard;
                let bundle_len = pp41.bundle_len;
                let pp_payload_len = pp41.payload_len;
                let pp_report = pp41.report;

                // Byte-identical E8E9 transforms skip their encode inside the
                // candidate worker.  Their payload length equals raw's, but the
                // extra chained byte means they can never win; the strict
                // selection logic below nevertheless receives the same length
                // input as the historical sequential implementation.
                let mut e8e9_payload_len = None;
                let mut e8e9_candidate: Option<(TempFileGuard, usize, String)> = None;
                if let Some(e8) = e8 {
                    if e8.identical {
                        e8e9_payload_len = Some(raw_payload_len);
                    } else {
                        let guard = e8
                            .guard
                            .expect("non-identical E8E9 candidate carries a payload file");
                        let report = e8
                            .report
                            .expect("non-identical E8E9 candidate carries its encode report");
                        e8e9_payload_len = Some(e8.payload_len);
                        e8e9_candidate = Some((guard, e8.payload_len, report));
                    }
                }

                // Select by projected total container size, not arithmetic
                // payload alone.  In the canonical default the model passengers
                // already force one chained byte for every candidate, so this
                // reduces to the historical strict-payload comparison.  In
                // ablations with those passengers off, however, E8E9 itself
                // introduces that byte and must overcome it honestly.  Strict
                // inequalities preserve the required tie order raw, then PP41,
                // then E8E9.
                let chain_none_len =
                    chained_extension_bytes(args.features, PreprocContainer::None)?.len();
                let chain_pp41_len =
                    chained_extension_bytes(args.features, PreprocContainer::Pp41)?.len();
                let chain_e8e9_len =
                    chained_extension_bytes(args.features, PreprocContainer::E8e9)?.len();
                let chain_store_len =
                    chained_extension_bytes(args.features, PreprocContainer::Store)?.len();
                let chain_overhead = |preproc: PreprocContainer| -> usize {
                    match preproc {
                        PreprocContainer::None => chain_none_len,
                        PreprocContainer::Pp41 => chain_pp41_len,
                        PreprocContainer::E8e9 => chain_e8e9_len,
                        PreprocContainer::Store => chain_store_len,
                    }
                };
                let mut selection = PreprocContainer::None;
                let mut best_container_len = raw_payload_len + chain_overhead(selection);
                let pp_container_len = pp_payload_len + chain_overhead(PreprocContainer::Pp41);
                if pp_container_len < best_container_len {
                    selection = PreprocContainer::Pp41;
                    best_container_len = pp_container_len;
                }
                if let Some(e8_payload_len) = e8e9_payload_len {
                    let e8_container_len = e8_payload_len + chain_overhead(PreprocContainer::E8e9);
                    if e8_container_len < best_container_len {
                        selection = PreprocContainer::E8e9;
                        best_container_len = e8_container_len;
                    }
                }
                // STORE is the strict container-level robustness fallback: it is
                // selected only when the literal container is smaller than every
                // arithmetic-coded candidate.  Ties never select STORE.
                let store_container_len = expected_len + chain_overhead(PreprocContainer::Store);
                if store_container_len < best_container_len {
                    selection = PreprocContainer::Store;
                }
                let (payload_len, arithmetic_len, mixer_report, selected_path) = match selection {
                    PreprocContainer::Pp41 => (
                        pp_payload_len,
                        bundle_len,
                        pp_report,
                        pp_guard.path.as_path(),
                    ),
                    PreprocContainer::E8e9 => {
                        let (guard, e8_len, report) = e8e9_candidate
                            .as_ref()
                            .expect("selected E8E9 candidate must have been compressed");
                        (*e8_len, expected_len, report.clone(), guard.path.as_path())
                    }
                    PreprocContainer::Store => (
                        expected_len,
                        expected_len,
                        raw_report.clone(),
                        Path::new(&args.input),
                    ),
                    PreprocContainer::None => (
                        raw_payload_len,
                        expected_len,
                        raw_report,
                        raw_guard.path.as_path(),
                    ),
                };
                let header = header_bytes_with_preproc(
                    arithmetic_len,
                    args.zoo32,
                    args.features,
                    args.level,
                    selection,
                )?;
                let extension_bytes = chained_extension_bytes(args.features, selection)?;
                let mut output = File::create(&args.output)
                    .map_err(|e| format!("cannot create {}: {e}", args.output))?;
                output
                    .write_all(&header)
                    .map_err(|e| format!("cannot write {}: {e}", args.output))?;
                output
                    .write_all(&extension_bytes)
                    .map_err(|e| format!("cannot write {}: {e}", args.output))?;
                let mut selected = File::open(selected_path).map_err(|e| {
                    format!(
                        "cannot reopen selected compressed candidate {}: {e}",
                        selected_path.display()
                    )
                })?;
                let copied = io::copy(&mut selected, &mut output)
                    .map_err(|e| format!("cannot write {}: {e}", args.output))?;
                if copied != payload_len as u64 {
                    return Err(format!(
                        "selected compressed candidate changed while copying: expected {payload_len} bytes, copied {copied}"
                    ));
                }
                output
                    .flush()
                    .map_err(|e| format!("cannot write {}: {e}", args.output))?;
                let elapsed = started.elapsed().as_secs_f64();
                let output_len = HEADER_LEN + extension_bytes.len() + payload_len;
                let e8e9_payload_log = e8e9_payload_len.map(|v| v as i128).unwrap_or(-1);
                eprintln!(
                    "codec={} zoo32={} {} raw={} preproc={} candthreads={} compressed={} payload={} raw_payload={} pp41_bundle={} pp41_payload={} e8e9_payload={} bpb={:.6} seconds={:.3} mbps={:.3}",
                    codec_label(args.features),
                    args.zoo32,
                    feature_string(args.features),
                    args.raw,
                    selection.label(),
                    cand_threads,
                    output_len,
                    payload_len,
                    raw_payload_len,
                    bundle_len,
                    pp_payload_len,
                    e8e9_payload_log,
                    if input_bytes == 0 {
                        0.0
                    } else {
                        8.0 * output_len as f64 / input_bytes as f64
                    },
                    elapsed,
                    if elapsed > 0.0 {
                        input_bytes as f64 / elapsed / 1_000_000.0
                    } else {
                        0.0
                    },
                );
                eprintln!("mixer_memory {}", mixer_report);
            } else {
                let extension_bytes = if args.raw {
                    Vec::new()
                } else {
                    chained_extension_bytes(args.features, PreprocContainer::None)?
                };
                let header_len = if args.raw {
                    0
                } else {
                    HEADER_LEN + extension_bytes.len()
                };
                let mut output = File::create(&args.output)
                    .map_err(|e| format!("cannot create {}: {e}", args.output))?;
                if !args.raw {
                    let header = header_bytes_with_preproc(
                        expected_len,
                        args.zoo32,
                        args.features,
                        args.level,
                        PreprocContainer::None,
                    )?;
                    output
                        .write_all(&header)
                        .map_err(|e| format!("cannot write {}: {e}", args.output))?;
                    output
                        .write_all(&extension_bytes)
                        .map_err(|e| format!("cannot write {}: {e}", args.output))?;
                }
                let started = Instant::now();
                let (input_bytes, mixer_report) =
                    adaptive_encode_stream_with_feature_options_and_window_costdiag(
                        input_stream,
                        output,
                        args.zoo32,
                        args.features,
                        args.history_window,
                        input_meta.is_file().then_some(expected_len),
                        args.costdiag,
                    )
                    .map_err(|e| format!("streaming encode failed for {}: {e}", args.output))?;
                if input_meta.is_file() && input_bytes != expected_len {
                    return Err(format!(
                        "input {} changed while encoding: stat length {} but streamed {} bytes",
                        args.input, expected_len, input_bytes
                    ));
                }
                let elapsed = started.elapsed().as_secs_f64();
                let output_len = usize::try_from(
                    fs::metadata(&args.output)
                        .map_err(|e| format!("cannot stat {}: {e}", args.output))?
                        .len(),
                )
                .map_err(|_| "compressed length does not fit in usize")?;
                let payload_len = output_len.saturating_sub(header_len);
                eprintln!(
                    "codec={} zoo32={} {} raw={} compressed={} payload={} bpb={:.6} seconds={:.3} mbps={:.3}",
                    codec_label(args.features),
                    args.zoo32,
                    feature_string(args.features),
                    args.raw,
                    output_len,
                    payload_len,
                    if input_bytes == 0 {
                        0.0
                    } else {
                        8.0 * output_len as f64 / input_bytes as f64
                    },
                    elapsed,
                    if elapsed > 0.0 {
                        input_bytes as f64 / elapsed / 1_000_000.0
                    } else {
                        0.0
                    },
                );
                eprintln!("mixer_memory {}", mixer_report);
            }
        }
        "d" => {
            let input_meta = fs::metadata(&args.input)
                .map_err(|e| format!("cannot stat {}: {e}", args.input))?;
            let mut input =
                File::open(&args.input).map_err(|e| format!("cannot read {}: {e}", args.input))?;
            let input_len = usize::try_from(input_meta.len())
                .map_err(|_| "compressed length does not fit in usize")?;
            let (length, zoo32, features, payload_len, preproc_container) = if args.raw {
                let n = args.length.ok_or("raw decoding requires --length N")?;
                (
                    n,
                    args.zoo32,
                    args.features,
                    input_len,
                    PreprocContainer::None,
                )
            } else {
                let mut header = [0u8; HEADER_LEN];
                input.read_exact(&mut header).map_err(|e| {
                    format!(
                        "cannot read the 16-byte PIPR header from {}: {e}",
                        args.input
                    )
                })?;
                if &header[..8] == pipr::chunked::PARC_MAGIC {
                    // PIPRPARC is self-describing.  Decode it sequentially by
                    // default (preserving canonical CLI behavior); --parallel/N
                    // opts into independent worker scheduling.  --extract-chunk
                    // uses the front table for single-chunk random access either way.
                    let input_path = Path::new(&args.input);
                    let output_path = Path::new(&args.output);
                    let outer = pipr::chunked::parse_container_metadata(input_path)?;
                    let (parc_zoo32, parc_features) =
                        parse_canonical_model_meta(&outer.model_meta)?;
                    let memory_budget_bytes = args
                        .parallel_memory_mib
                        .map(|v| mib_to_bytes(v, "--parallel-memory-mib"))
                        .transpose()?;
                    let worker_memory_bytes = args
                        .worker_memory_mib
                        .map(|v| mib_to_bytes(v, "--worker-memory-mib"))
                        .transpose()?;
                    let user_reserve_bytes =
                        mib_to_bytes(args.parallel_reserve_mib, "--parallel-reserve-mib")?;
                    let threads = if args.parallel {
                        args.parallel_threads
                    } else {
                        Some(1)
                    };
                    let options = ParcDecodeOptions {
                        threads,
                        extract_chunk: args.extract_chunk,
                        user_reserve_bytes,
                        worker_memory_bytes,
                        memory_budget_bytes,
                    };
                    let summary = pipr::chunked::decode_parc_container(
                        input_path,
                        output_path,
                        parc_zoo32,
                        parc_features,
                        options,
                    )?;
                    eprintln!(
                        "decoded={} piprparc=1 chunks={} extracted_chunk={} workers={} requested_workers={} physical_cores={} memory_cap={} seconds={:.3} mbps={:.3}",
                        summary.decoded_len,
                        summary.chunk_count,
                        summary
                            .extracted_chunk
                            .map(|x| x as i128)
                            .unwrap_or(-1),
                        summary.worker_plan.workers,
                        summary.worker_plan.requested,
                        summary.worker_plan.core_cap,
                        summary.worker_plan.memory_cap,
                        summary.wall_seconds,
                        if summary.wall_seconds > 0.0 {
                            summary.decoded_len as f64 / summary.wall_seconds / 1_000_000.0
                        } else {
                            0.0
                        },
                    );
                    return Ok(());
                }
                if args.parallel || args.extract_chunk.is_some() {
                    return Err(
                        "--parallel/--extract-chunk decoding requires a PIPRPARC input container"
                            .into(),
                    );
                }
                let (n, zoo32, mut features, mut preproc) = parse_header_bytes(&header)?;
                let mut prefix_len = HEADER_LEN;
                if header_has_chained_extension(&header) {
                    let mut x = [0u8; 1];
                    input.read_exact(&mut x).map_err(|e| {
                        format!(
                            "cannot read the chained extension byte from {}: {e}",
                            args.input
                        )
                    })?;
                    let has_byte17 = x[0] & EXTC_MORE != 0;
                    let chained_preproc = if has_byte17 {
                        // The single-byte applier deliberately rejects a dangling
                        // further-chain marker.  Strip it here only because byte17 is
                        // physically present and is validated immediately below.  A
                        // byte16 value of exactly 0x80 is valid: it means that every
                        // feature bit lives in byte17.
                        let base = x[0] & !EXTC_MORE;
                        if base == 0 {
                            PreprocContainer::None
                        } else {
                            apply_chained_extension_byte(base, &mut features)?
                        }
                    } else {
                        apply_chained_extension_byte(x[0], &mut features)?
                    };
                    if chained_preproc != PreprocContainer::None {
                        if preproc == PreprocContainer::Pp41 {
                            return Err(
                                "conflicting preprocessing selection bits PP41 and chained E8E9/STORE"
                                    .into(),
                            );
                        }
                        preproc = chained_preproc;
                    }
                    prefix_len += 1;
                    if has_byte17 {
                        input.read_exact(&mut x).map_err(|e| {
                            format!(
                                "cannot read the second chained extension byte from {}: {e}",
                                args.input
                            )
                        })?;
                        if x[0] == 0 {
                            return Err("byte16 further-chain marker with an empty byte17".into());
                        }
                        let has_byte18 = x[0] & EXTC2_MORE != 0;
                        let base17 = x[0] & !EXTC2_MORE;
                        if base17 != 0 {
                            apply_second_chained_extension_byte(base17, &mut features)?;
                        }
                        prefix_len += 1;
                        if has_byte18 {
                            input.read_exact(&mut x).map_err(|e| {
                                format!(
                                    "cannot read the third chained extension byte from {}: {e}",
                                    args.input
                                )
                            })?;
                            apply_third_chained_extension_byte(x[0], &mut features)?;
                            prefix_len += 1;
                        }
                    }
                }
                (
                    n,
                    zoo32,
                    features,
                    input_len.saturating_sub(prefix_len),
                    preproc,
                )
            };
            let started = Instant::now();
            let decoded_len = match preproc_container {
                PreprocContainer::Pp41 => {
                    // The PP41 bundle places its dictionary after the transformed
                    // main stream, so inversion cannot start before arithmetic
                    // decoding finishes.  Keep the arithmetic decoder itself
                    // streaming, buffer only the decoded bundle, and create the
                    // output only after the inverse has been fully validated.
                    let mut bundle = Vec::with_capacity(length.min(64 * 1024 * 1024));
                    adaptive_decode_stream_with_feature_options_and_window(
                        input,
                        length,
                        zoo32,
                        features,
                        &mut bundle,
                        args.history_window,
                        Some(length),
                    )
                    .map_err(|e| format!("streaming decode failed for {}: {e}", args.output))?;
                    let decoded = pipr::preproc::inverse_bundle(&bundle)
                        .map_err(|e| format!("PP41 inverse transform failed: {e}"))?;
                    let mut output = File::create(&args.output)
                        .map_err(|e| format!("cannot create {}: {e}", args.output))?;
                    output
                        .write_all(&decoded)
                        .map_err(|e| format!("cannot write {}: {e}", args.output))?;
                    decoded.len()
                }
                PreprocContainer::E8e9 => {
                    // E8E9 is length-preserving, total, and needs only a four-byte
                    // lookahead.  Unlike PP41 there is no malformed bundle state,
                    // so inverse transformation can stream directly to the output.
                    let output = File::create(&args.output)
                        .map_err(|e| format!("cannot create {}: {e}", args.output))?;
                    let mut inverse_writer =
                        pipr::e8e9::TransformWriter::new(output, pipr::e8e9::Direction::Inverse);
                    adaptive_decode_stream_with_feature_options_and_window(
                        input,
                        length,
                        zoo32,
                        features,
                        &mut inverse_writer,
                        args.history_window,
                        Some(length),
                    )
                    .map_err(|e| format!("streaming decode failed for {}: {e}", args.output))?;
                    inverse_writer.finish().map_err(|e| {
                        format!("cannot finish E8E9 inverse output {}: {e}", args.output)
                    })?;
                    length
                }
                PreprocContainer::Store => {
                    let mut output = File::create(&args.output)
                        .map_err(|e| format!("cannot create {}: {e}", args.output))?;
                    let mut limited = input.take(length as u64);
                    let copied = io::copy(&mut limited, &mut output).map_err(|e| {
                        format!("cannot copy STORE payload to {}: {e}", args.output)
                    })?;
                    if copied != length as u64 {
                        return Err(format!(
                            "truncated STORE payload in {}: expected {length} bytes, got {copied}",
                            args.input
                        ));
                    }
                    output
                        .flush()
                        .map_err(|e| format!("cannot write {}: {e}", args.output))?;
                    length
                }
                PreprocContainer::None => {
                    let output = File::create(&args.output)
                        .map_err(|e| format!("cannot create {}: {e}", args.output))?;
                    adaptive_decode_stream_with_feature_options_and_window(
                        input,
                        length,
                        zoo32,
                        features,
                        output,
                        args.history_window,
                        Some(length),
                    )
                    .map_err(|e| format!("streaming decode failed for {}: {e}", args.output))?;
                    length
                }
            };
            let elapsed = started.elapsed().as_secs_f64();
            eprintln!(
                "decoded={} compressed_payload={} zoo32={} {} preproc={} seconds={:.3} mbps={:.3}",
                decoded_len,
                payload_len,
                zoo32,
                feature_string(features),
                preproc_container.label(),
                elapsed,
                if elapsed > 0.0 {
                    decoded_len as f64 / elapsed / 1_000_000.0
                } else {
                    0.0
                },
            );
        }
        _ => unreachable!(),
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("{msg}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v5_features() -> FixedFeatureOptions {
        let mut f = FixedFeatureOptions::grand_diet2();
        f.copypost_mode = COPYPOST_FULL;
        f.copypost_ablate = CP_AB_NO_EVIDENCE;
        f.preconditioner = true;
        f
    }

    #[test]
    fn v5_extension_header_roundtrip_is_self_describing() {
        let features = v5_features();
        let header = header_bytes(123_456, true, features, None).expect("v5 header");
        assert_eq!(header[4], VERSION_CROWN2);
        assert_eq!(header[5], CODEC_FIXED_GRAND);
        assert_eq!(
            header[8],
            EXT_V5_MORE
                | EXT_DIET2
                | (CROWN2_DBLIND | CROWN2_WORDIND | CROWN2_MIXER2L | CROWN2_DBLIND3)
        );
        assert_eq!(header[9], EXT5_COPYPOST | EXT5_PRECOND);
        assert_eq!(&header[10..16], &(123_456u64).to_be_bytes()[2..]);
        let (len, zoo32, decoded, preproc) = parse_header_bytes(&header).expect("parse v5 header");
        assert_eq!(len, 123_456);
        assert!(zoo32);
        assert_eq!(preproc, PreprocContainer::None);
        assert_eq!(decoded.copypost_mode, COPYPOST_FULL);
        assert_eq!(decoded.copypost_ablate, CP_AB_NO_EVIDENCE);
        assert!(decoded.preconditioner);
        assert_eq!(decoded.text_prior_mode, 0);
    }

    #[test]
    fn v6_extension_header_roundtrip_carries_all_passengers() {
        let mut features = v5_features();
        features.info_mass = INFOMASS_PRESET36;
        features.wiki_mask = WIKI_ALL;
        features.count_decay95 = true;
        features.sse_cascade_geometry = 2;
        let header = header_bytes(123_456, true, features, None).expect("v6 header");
        assert_eq!(header[8] & EXT_V5_MORE, EXT_V5_MORE);
        assert_eq!(
            header[9],
            EXT5_COPYPOST | EXT5_PRECOND | EXT5_INFOMASS | EXT5_WIKICTX | EXT5_SSEGEOM
        );
        let (_, _, decoded, preproc) = parse_header_bytes(&header).expect("parse v6 header");
        assert_eq!(preproc, PreprocContainer::None);
        assert_eq!(decoded.info_mass, INFOMASS_PRESET36);
        assert_eq!(decoded.wiki_mask, WIKI_ALL);
        assert!(decoded.count_decay95);
        assert_eq!(decoded.sse_cascade_geometry, 2);
    }

    #[test]
    fn v6_wikictx_and_crown2_wordmatch_are_mutually_exclusive() {
        let mut features = v5_features();
        features.wiki_mask = WIKI_ALL;
        features.crown2 |= CROWN2_WORDMATCH;
        assert!(header_bytes(8, true, features, None).is_err());
    }

    #[test]
    fn v4_extension_header_remains_unescaped_56bit_format() {
        let features = FixedFeatureOptions::grand_diet2();
        let header = header_bytes(123_456, true, features, None).expect("v4 header");
        assert_eq!(
            header[8],
            EXT_DIET2 | (CROWN2_DBLIND | CROWN2_WORDIND | CROWN2_MIXER2L | CROWN2_DBLIND3)
        );
        assert_eq!(header[8] & EXT_V5_MORE, 0);
        assert_eq!(&header[9..16], &(123_456u64).to_be_bytes()[1..]);
        let (len, _, decoded, preproc) = parse_header_bytes(&header).expect("parse v4 header");
        assert_eq!(preproc, PreprocContainer::None);
        assert_eq!(len, 123_456);
        assert_eq!(decoded.copypost_mode, COPYPOST_OFF);
        assert!(!decoded.preconditioner);
    }

    #[test]
    fn noncanonical_copypost_is_not_container_representable() {
        let mut features = FixedFeatureOptions::grand_diet2();
        features.copypost_mode = COPYPOST_SIMPLE;
        features.copypost_ablate = CP_AB_NO_EVIDENCE;
        assert!(header_bytes(8, true, features, None).is_err());
    }

    #[test]
    fn v7_extension_bits_roundtrip_and_byte9_is_full() {
        assert_eq!(EXT5_KNOWN, 0xff);
        let mut features = v5_features();
        features.reanchor = true;
        features.cm2_confidence = true;
        let header = header_bytes(123_456, true, features, None).expect("v7 header");
        assert_eq!(header[4], VERSION_CROWN2);
        assert_eq!(
            header[9],
            EXT5_COPYPOST | EXT5_PRECOND | EXT5_REANCHOR | EXT5_CM2CONF
        );
        let (_, _, decoded, preproc) = parse_header_bytes(&header).expect("parse v7 header");
        assert_eq!(preproc, PreprocContainer::None);
        assert!(decoded.reanchor);
        assert!(decoded.cm2_confidence);
    }

    #[test]
    fn v8_registry_header_roundtrip_uses_version5_byte10_and_40bit_length() {
        let mut features = v5_features();
        features.reanchor = true;
        features.cm2_confidence = true;
        features.confrows_ppmd = true;
        features.sparsematch = true;
        features.record = true;
        let header = header_bytes(123_456, true, features, None).expect("v8 header");
        assert_eq!(header[4], VERSION_REGISTRY);
        assert_eq!(header[5], CODEC_FIXED_GRAND);
        assert_eq!(header[8] & EXT_V5_MORE, EXT_V5_MORE);
        assert_eq!(
            header[9],
            EXT5_COPYPOST | EXT5_PRECOND | EXT5_REANCHOR | EXT5_CM2CONF
        );
        assert_eq!(
            header[10],
            EXTV8_CONFROWS_PPMD | EXTV8_SPARSEMATCH | EXTV8_RECORD
        );
        assert_eq!(&header[11..16], &(123_456u64).to_be_bytes()[3..]);
        let (len, zoo32, decoded, preproc) = parse_header_bytes(&header).expect("parse v8 header");
        assert_eq!(len, 123_456);
        assert!(zoo32);
        assert_eq!(preproc, PreprocContainer::None);
        assert!(decoded.confrows_ppmd);
        assert!(decoded.sparsematch);
        assert!(decoded.record);
    }

    #[test]
    fn pp41_byte10_header_roundtrip_carries_container_bit_not_model_state() {
        let mut features = v5_features();
        features.reanchor = true;
        features.cm2_confidence = true;
        features.confrows_ppmd = true;
        features.sparsematch = true;
        let header =
            header_bytes_with_preproc(123_456, true, features, None, PreprocContainer::Pp41)
                .expect("pp41 header");
        assert_eq!(header[4], VERSION_REGISTRY);
        assert_eq!(header[5], CODEC_FIXED_GRAND);
        assert_eq!(
            header[9],
            EXT5_COPYPOST | EXT5_PRECOND | EXT5_REANCHOR | EXT5_CM2CONF
        );
        assert_eq!(
            header[10],
            EXTV8_CONFROWS_PPMD | EXTV8_SPARSEMATCH | EXTV8_PP41
        );
        assert_eq!(&header[11..16], &(123_456u64).to_be_bytes()[3..]);
        let (len, zoo32, decoded, preproc) =
            parse_header_bytes(&header).expect("parse pp41 header");
        assert_eq!(len, 123_456);
        assert!(zoo32);
        assert_eq!(preproc, PreprocContainer::Pp41);
        assert!(decoded.confrows_ppmd);
        assert!(decoded.sparsematch);
        assert!(!decoded.record);
        assert!(
            header_bytes_with_preproc(8, true, features, Some(9), PreprocContainer::Pp41).is_err()
        );
    }

    #[test]
    fn pp41_bit_alone_selects_version5_registry_container() {
        let mut features = v5_features();
        features.reanchor = true;
        features.cm2_confidence = true;
        let header = header_bytes_with_preproc(8, true, features, None, PreprocContainer::Pp41)
            .expect("pp41-only header");
        assert_eq!(header[4], VERSION_REGISTRY);
        assert_eq!(header[10], EXTV8_PP41);
        let (_, _, decoded, preproc) = parse_header_bytes(&header).expect("parse pp41-only");
        assert_eq!(preproc, PreprocContainer::Pp41);
        assert!(!decoded.confrows_ppmd);
        assert!(!decoded.sparsematch);
    }

    #[test]
    fn grandv10_byte10_passenger_bits_roundtrip_and_chained_escape() {
        let mut features = v5_features();
        features.confrows_ppmd = true;
        features.pos2lite = CANONICAL_POS2LITE_SPEC;
        features.dmc = true;
        features.dmc_copy_gate = true;
        features.numeric_lms = true;
        features.numeric_hand = true;
        let header = header_bytes(8, true, features, None).expect("v10+dmcgate header");
        assert_eq!(
            header[10] & (EXTV8_POS2LITE | EXTV8_DMC | EXTV8_NUMERIC),
            EXTV8_POS2LITE | EXTV8_DMC | EXTV8_NUMERIC
        );
        assert_ne!(header[10] & EXTV8_FUTURE_ESCAPE, 0);
        assert!(header_has_chained_extension(&header));
        assert_eq!(
            chained_extension_bytes(features, PreprocContainer::None).unwrap(),
            vec![EXTC_DMC_COPY_GATE]
        );

        let (_, _, mut decoded, _) = parse_header_bytes(&header).expect("parse v10+dmcgate header");
        assert_eq!(decoded.pos2lite, CANONICAL_POS2LITE_SPEC);
        assert!(decoded.dmc);
        assert!(!decoded.dmc_copy_gate);
        assert_eq!(decoded.dmc_node_bits, CANONICAL_DMC_NODE_BITS);
        assert!(decoded.numeric_lms);
        assert!(decoded.numeric_hand);

        assert_eq!(
            apply_chained_extension_byte(EXTC_SUBSHADOW | EXTC_DMC_COPY_GATE, &mut decoded)
                .expect("apply combined chained byte"),
            PreprocContainer::None
        );
        assert_eq!(decoded.subshadow, SUBSHADOW_CANONICAL);
        assert!(decoded.dmc_copy_gate);
        assert!(apply_chained_extension_byte(0, &mut decoded).is_err());
        assert!(apply_chained_extension_byte(EXTC_MORE, &mut decoded).is_err());

        let mut both = features;
        both.subshadow = SUBSHADOW_CANONICAL;
        assert_eq!(
            chained_extension_bytes(both, PreprocContainer::None).unwrap(),
            vec![EXTC_SUBSHADOW | EXTC_DMC_COPY_GATE]
        );
        let both_header = header_bytes_with_preproc(8, true, both, None, PreprocContainer::None)
            .expect("combined chained header");
        assert_ne!(both_header[10] & EXTV8_FUTURE_ESCAPE, 0);

        let mut sub_only = features;
        sub_only.dmc_copy_gate = false;
        sub_only.subshadow = SUBSHADOW_CANONICAL;
        assert_eq!(
            chained_extension_bytes(sub_only, PreprocContainer::None).unwrap(),
            vec![EXTC_SUBSHADOW]
        );
        sub_only.copypost_mode = COPYPOST_OFF;
        assert!(
            header_bytes_with_preproc(8, true, sub_only, None, PreprocContainer::None).is_err()
        );

        let mut invalid_features = features;
        invalid_features.dmc = false;
        assert!(
            header_bytes(8, true, invalid_features, None).is_err(),
            "dmcgate without the DMC forest must reject"
        );
    }

    #[test]
    fn e8e9_selection_is_chained_byte_metadata_not_a_model_feature() {
        let mut features = v5_features();
        features.reanchor = true;
        features.cm2_confidence = true;
        features.confrows_ppmd = true;
        features.sparsematch = true;
        let header =
            header_bytes_with_preproc(123_456, true, features, None, PreprocContainer::E8e9)
                .expect("e8e9 header");
        assert_eq!(header[4], VERSION_REGISTRY);
        assert_eq!(header[10] & EXTV8_PP41, 0);
        assert_ne!(header[10] & EXTV8_FUTURE_ESCAPE, 0);
        assert_eq!(&header[11..16], &(123_456u64).to_be_bytes()[3..]);
        assert_eq!(
            chained_extension_bytes(features, PreprocContainer::E8e9).unwrap(),
            vec![EXTC_E8E9]
        );
        let (len, _, mut decoded, preproc) = parse_header_bytes(&header).expect("parse e8e9 base");
        assert_eq!(len, 123_456);
        assert_eq!(preproc, PreprocContainer::None);
        assert!(decoded.confrows_ppmd);
        assert!(decoded.sparsematch);
        assert_eq!(
            apply_chained_extension_byte(EXTC_E8E9, &mut decoded).unwrap(),
            PreprocContainer::E8e9
        );
        assert_eq!(decoded.subshadow, SUBSHADOW_OFF);
        assert!(!decoded.dmc_copy_gate);

        let mut v11 = features;
        v11.pos2lite = CANONICAL_POS2LITE_SPEC;
        v11.dmc = true;
        v11.subshadow = SUBSHADOW_CANONICAL;
        v11.dmc_copy_gate = true;
        assert_eq!(
            chained_extension_bytes(v11, PreprocContainer::E8e9).unwrap(),
            vec![EXTC_SUBSHADOW | EXTC_DMC_COPY_GATE | EXTC_E8E9]
        );
    }

    #[test]
    fn grandv12_text_passengers_use_umbrella_chained_bits() {
        let mut features = v5_features();
        features.confrows_ppmd = true;
        features.pos2lite = CANONICAL_POS2LITE_SPEC;
        features.dmc = true;
        features.linemodel = true;
        features.capstate = true;
        features.gapjoint = true;
        features.xword = true;
        features.xmlattr_mask = pipr::wikictx_experts::XMLATTR2_ALL;
        features.typestream_mask = pipr::wikictx_experts::TYPESTREAM2_ALL;
        assert_eq!(
            chained_extension_bytes(features, PreprocContainer::None).unwrap(),
            vec![EXTC_LINECAP | EXTC_GAPXWORD | EXTC_XMLTYPE]
        );
        let header = header_bytes(123_456, true, features, None).expect("v12 text header");
        assert_eq!(header[4], VERSION_REGISTRY);
        assert_ne!(header[10] & EXTV8_FUTURE_ESCAPE, 0);
        let (_, _, mut decoded, _) = parse_header_bytes(&header).expect("parse fixed base");
        assert!(!decoded.linemodel);
        assert!(!decoded.capstate);
        assert!(!decoded.gapjoint);
        assert!(!decoded.xword);
        assert_eq!(decoded.xmlattr_mask, 0);
        assert_eq!(decoded.typestream_mask, 0);
        assert_eq!(
            apply_chained_extension_byte(EXTC_LINECAP | EXTC_GAPXWORD | EXTC_XMLTYPE, &mut decoded)
                .expect("text byte16"),
            PreprocContainer::None
        );
        assert!(decoded.linemodel && decoded.capstate);
        assert!(decoded.gapjoint && decoded.xword);
        assert_eq!(decoded.xmlattr_mask, pipr::wikictx_experts::XMLATTR2_ALL);
        assert_eq!(
            decoded.typestream_mask,
            pipr::wikictx_experts::TYPESTREAM2_ALL
        );

        let mut partial = features;
        partial.capstate = false;
        assert!(chained_extension_bytes(partial, PreprocContainer::None).is_err());
        let mut partial_xml = features;
        partial_xml.typestream_mask = 0;
        assert!(chained_extension_bytes(partial_xml, PreprocContainer::None).is_err());
    }

    #[test]
    fn grandv13_byte17_passengers_and_sse_geometries_are_self_describing() {
        let mut features = v5_features();
        features.confrows_ppmd = true;
        features.pos2lite = CANONICAL_POS2LITE_SPEC;
        features.dmc = true;
        features.synskel_mode = SYNSKEL_CANONICAL;
        features.balance_mask = BALANCE_ALL;
        features.utf8_mask = UTF8_ALL;
        assert_eq!(
            chained_extension_bytes(features, PreprocContainer::None).unwrap(),
            vec![EXTC_MORE, EXTC2_SYNSKEL | EXTC2_BALANCE | EXTC2_UTF8]
        );
        let header = header_bytes(123_456, true, features, None).expect("v13 byte17 header");
        assert_eq!(header[4], VERSION_REGISTRY);
        assert_ne!(header[10] & EXTV8_FUTURE_ESCAPE, 0);
        let (_, _, mut decoded, _) = parse_header_bytes(&header).expect("parse v13 base");
        assert_eq!(decoded.synskel_mode, SYNSKEL_OFF);
        assert_eq!(decoded.balance_mask, BALANCE_OFF);
        assert_eq!(decoded.utf8_mask, UTF8_OFF);
        apply_second_chained_extension_byte(
            EXTC2_SYNSKEL | EXTC2_BALANCE | EXTC2_UTF8,
            &mut decoded,
        )
        .expect("v13 passenger byte17");
        assert_eq!(decoded.synskel_mode, SYNSKEL_CANONICAL);
        assert_eq!(decoded.balance_mask, BALANCE_ALL);
        assert_eq!(decoded.utf8_mask, UTF8_ALL);
        assert!(apply_second_chained_extension_byte(0, &mut decoded).is_err());
        assert!(apply_second_chained_extension_byte(EXTC2_MORE, &mut decoded).is_err());
        assert!(apply_second_chained_extension_byte(
            EXTC2_SSE_Q4HETERO | EXTC2_SSE_Q4UNIFORM,
            &mut decoded
        )
        .is_err());

        let mut hetero = features;
        hetero.count_decay95 = true;
        hetero.sse_cascade_geometry = 2;
        hetero.sse_cascade_qbits = SSE13_QBITS;
        hetero.sse_cascade_stage_bits = SSE13_HETERO_STAGE_BITS;
        assert_eq!(
            chained_extension_bytes(hetero, PreprocContainer::None).unwrap(),
            vec![
                EXTC_MORE,
                EXTC2_SYNSKEL | EXTC2_BALANCE | EXTC2_UTF8 | EXTC2_SSE_Q4HETERO
            ]
        );
        let mut uniform = hetero;
        uniform.sse_cascade_stage_bits = SSE13_UNIFORM_STAGE_BITS;
        assert_eq!(
            chained_extension_bytes(uniform, PreprocContainer::None).unwrap(),
            vec![
                EXTC_MORE,
                EXTC2_SYNSKEL | EXTC2_BALANCE | EXTC2_UTF8 | EXTC2_SSE_Q4UNIFORM
            ]
        );
        let mut invalid = hetero;
        invalid.sse_cascade_stage_bits = [13, 13, 13];
        assert!(chained_extension_bytes(invalid, PreprocContainer::None).is_err());
    }

    #[test]
    fn byte18_v14_passengers_are_self_describing() {
        let mut features = v5_features();
        features.confrows_ppmd = true;
        features.pos2lite = CANONICAL_POS2LITE_SPEC;
        features.dmc = true;
        features.synskel_mode = SYNSKEL_CANONICAL;
        features.balance_mask = BALANCE_ALL;
        features.utf8_mask = UTF8_ALL;
        features.u16res = true;
        features.xray2d_mask = XRAY2D_CANONICAL_MASK;
        features.numcol_mask = NUMCOL_ALL;
        features.domainkey_mask = DOMAINKEY_ALL;
        features.precond_stride = 4;
        let x2base = EXTC2_SYNSKEL | EXTC2_BALANCE | EXTC2_UTF8 | EXTC2_U16RES | EXTC2_XRAY2D;
        let x3 = EXTC3_NUMCOL | EXTC3_DOMAINKEY | EXTC3_PRECOND_STRIDE4;
        assert_eq!(
            chained_extension_bytes(features, PreprocContainer::None).unwrap(),
            vec![EXTC_MORE, x2base | EXTC2_MORE, x3]
        );
        let (_, _, mut decoded, _) =
            parse_header_bytes(&header_bytes(123_456, true, features, None).expect("v14 header"))
                .expect("parse v14 header");
        assert!(!decoded.u16res);
        assert_eq!(decoded.xray2d_mask, XRAY2D_OFF);
        assert_eq!(decoded.numcol_mask, NUMCOL_OFF);
        assert_eq!(decoded.domainkey_mask, DOMAINKEY_OFF);
        assert_eq!(decoded.precond_stride, 1);
        apply_second_chained_extension_byte(x2base, &mut decoded).expect("v14 byte17");
        apply_third_chained_extension_byte(x3, &mut decoded).expect("v14 byte18");
        assert!(decoded.u16res);
        assert_eq!(decoded.xray2d_mask, XRAY2D_CANONICAL_MASK);
        assert_eq!(decoded.numcol_mask, NUMCOL_ALL);
        assert_eq!(decoded.domainkey_mask, DOMAINKEY_ALL);
        assert_eq!(decoded.precond_stride, 4);
        let mut partial = features;
        partial.numcol_mask = 1;
        assert!(chained_extension_bytes(partial, PreprocContainer::None).is_err());
        let mut partial = features;
        partial.domainkey_mask = 1;
        assert!(chained_extension_bytes(partial, PreprocContainer::None).is_err());
        let mut rawstride = features;
        rawstride.precond_stride = 2;
        assert!(chained_extension_bytes(rawstride, PreprocContainer::None).is_err());
        let mut noprecond = features;
        noprecond.preconditioner = false;
        assert!(chained_extension_bytes(noprecond, PreprocContainer::None).is_err());
        assert!(apply_third_chained_extension_byte(0, &mut decoded).is_err());
        assert!(apply_third_chained_extension_byte(EXTC3_MORE, &mut decoded).is_err());
    }

    #[test]
    fn byte18_v15_structured_passengers_are_self_describing() {
        let mut features = v5_features();
        features.confrows_ppmd = true;
        features.record = true;
        features.pos2lite = CANONICAL_POS2LITE_SPEC;
        features.dmc = true;
        features.synskel_mode = SYNSKEL_CANONICAL;
        features.balance_mask = BALANCE_ALL;
        features.utf8_mask = UTF8_ALL;
        features.u16res = true;
        features.xray2d_mask = XRAY2D_CANONICAL_MASK;
        features.numcol_mask = NUMCOL_ALL;
        features.domainkey_mask = DOMAINKEY_ALL;
        features.osdbrow = true;
        features.osdbrow_mask = OSDBROW_CANONICAL_MASK;
        features.saospec_mask = SAOSPEC_ALL;
        features.zipstruct_mask = ZIPSTRUCT_ALL;
        features.precond_stride = 4;
        let x2base = EXTC2_SYNSKEL | EXTC2_BALANCE | EXTC2_UTF8 | EXTC2_U16RES | EXTC2_XRAY2D;
        let x3 = EXTC3_NUMCOL
            | EXTC3_DOMAINKEY
            | EXTC3_PRECOND_STRIDE4
            | EXTC3_OSDBROW
            | EXTC3_SAOSPEC
            | EXTC3_ZIPSTRUCT;
        assert_eq!(x3, 0x3f);
        assert_eq!(
            chained_extension_bytes(features, PreprocContainer::None).unwrap(),
            vec![EXTC_MORE, x2base | EXTC2_MORE, x3]
        );
        let (_, _, mut decoded, _) =
            parse_header_bytes(&header_bytes(123_456, true, features, None).expect("v15 header"))
                .expect("parse v15 header");
        assert!(!decoded.osdbrow);
        assert_eq!(decoded.osdbrow_mask, OSDBROW_CANONICAL_MASK);
        assert_eq!(decoded.saospec_mask, SAOSPEC_OFF);
        assert_eq!(decoded.zipstruct_mask, ZIPSTRUCT_OFF);
        apply_second_chained_extension_byte(x2base, &mut decoded).expect("v15 byte17");
        apply_third_chained_extension_byte(x3, &mut decoded).expect("v15 byte18");
        assert!(decoded.osdbrow);
        assert_eq!(decoded.osdbrow_mask, OSDBROW_CANONICAL_MASK);
        assert_eq!(decoded.saospec_mask, SAOSPEC_ALL);
        assert_eq!(decoded.zipstruct_mask, ZIPSTRUCT_ALL);

        let mut partial = features;
        partial.saospec_mask = 3;
        assert!(chained_extension_bytes(partial, PreprocContainer::None).is_err());
        let mut partial = features;
        partial.zipstruct_mask = 3;
        assert!(chained_extension_bytes(partial, PreprocContainer::None).is_err());
        let mut partial = features;
        partial.osdbrow_mask = 0xff;
        assert!(chained_extension_bytes(partial, PreprocContainer::None).is_err());
        let mut norecord = features;
        norecord.record = false;
        assert!(chained_extension_bytes(norecord, PreprocContainer::None).is_err());
        assert!(apply_third_chained_extension_byte(EXTC3_MORE, &mut decoded).is_err());
    }

    #[test]
    fn byte17_xray2d_bit_is_self_describing_and_requires_u16res() {
        let mut features = v5_features();
        features.confrows_ppmd = true;
        features.pos2lite = CANONICAL_POS2LITE_SPEC;
        features.dmc = true;
        features.synskel_mode = SYNSKEL_CANONICAL;
        features.balance_mask = BALANCE_ALL;
        features.utf8_mask = UTF8_ALL;
        features.u16res = true;
        features.xray2d_mask = XRAY2D_CANONICAL_MASK;
        let x2 = EXTC2_SYNSKEL | EXTC2_BALANCE | EXTC2_UTF8 | EXTC2_U16RES | EXTC2_XRAY2D;
        assert_eq!(
            chained_extension_bytes(features, PreprocContainer::None).unwrap(),
            vec![EXTC_MORE, x2]
        );
        let (_, _, mut decoded, _) = parse_header_bytes(
            &header_bytes(123_456, true, features, None).expect("xray2d header"),
        )
        .expect("parse xray2d header");
        assert_eq!(decoded.xray2d_mask, XRAY2D_OFF);
        apply_second_chained_extension_byte(x2, &mut decoded).expect("xray2d byte17");
        assert_eq!(decoded.xray2d_mask, XRAY2D_CANONICAL_MASK);
        assert!(apply_second_chained_extension_byte(EXTC2_XRAY2D, &mut decoded).is_err());
        let mut partial = features;
        partial.xray2d_mask = XRAY2D_CANONICAL_MASK - 1;
        assert!(chained_extension_bytes(partial, PreprocContainer::None).is_err());
    }

    #[test]
    fn store_selection_is_chained_literal_metadata() {
        let mut features = v5_features();
        features.reanchor = true;
        features.cm2_confidence = true;
        let header =
            header_bytes_with_preproc(123_456, true, features, None, PreprocContainer::Store)
                .expect("store header");
        assert_eq!(header[4], VERSION_REGISTRY);
        assert_eq!(header[10] & EXTV8_PP41, 0);
        assert_ne!(header[10] & EXTV8_FUTURE_ESCAPE, 0);
        assert_eq!(&header[11..16], &(123_456u64).to_be_bytes()[3..]);
        assert_eq!(
            chained_extension_bytes(features, PreprocContainer::Store).unwrap(),
            vec![EXTC_STORE]
        );
        let (len, _, mut decoded, preproc) = parse_header_bytes(&header).expect("parse store base");
        assert_eq!(len, 123_456);
        assert_eq!(preproc, PreprocContainer::None);
        assert_eq!(
            apply_chained_extension_byte(EXTC_STORE, &mut decoded).unwrap(),
            PreprocContainer::Store
        );
        assert!(
            apply_chained_extension_byte(EXTC_STORE | EXTC_E8E9, &mut decoded).is_err(),
            "STORE and E8E9 are mutually exclusive"
        );
    }

    #[test]
    fn v8_absent_byte10_features_retain_legacy_v7_wire_version() {
        let mut features = v5_features();
        features.reanchor = true;
        features.cm2_confidence = true;
        let header = header_bytes(8, true, features, None).expect("v7 header");
        assert_eq!(header[4], VERSION_CROWN2);
        assert_ne!(header[4], VERSION_REGISTRY);
    }

    #[test]
    fn v8_registry_length_boundary_is_40_bits() {
        let mut features = v5_features();
        features.confrows_ppmd = true;
        let max = (1usize << 40) - 1;
        let header = header_bytes(max, true, features, None).expect("max v8 length");
        let (len, _, _, _) = parse_header_bytes(&header).expect("parse max v8 length");
        assert_eq!(len, max);
        assert!(header_bytes(1usize << 40, true, features, None).is_err());
    }

    fn grandv12_like_features() -> FixedFeatureOptions {
        let mut features = v5_features();
        features.info_mass = INFOMASS_PRESET36;
        features.wiki_mask = WIKI_ALL;
        features.count_decay95 = true;
        features.sse_cascade_geometry = 2;
        features.reanchor = true;
        features.cm2_confidence = true;
        features.confrows_ppmd = true;
        features.sparsematch = true;
        features.record = true;
        features.pos2lite = CANONICAL_POS2LITE_SPEC;
        features.dmc = true;
        features.dmc_node_bits = CANONICAL_DMC_NODE_BITS;
        features.subshadow = SUBSHADOW_CANONICAL;
        features.dmc_copy_gate = true;
        features.numeric_lms = true;
        features.numeric_hand = true;
        features.linemodel = true;
        features.capstate = true;
        features.gapjoint = true;
        features.xword = true;
        features.xmlattr_mask = pipr::wikictx_experts::XMLATTR2_ALL;
        features.typestream_mask = pipr::wikictx_experts::TYPESTREAM2_ALL;
        features
    }

    #[test]
    fn parc_nested_model_metadata_is_exact_length_zero_and_representation_free() {
        let features = grandv12_like_features();
        let meta = canonical_length_zero_model_meta(true, features, None)
            .expect("build grand-v12 nested metadata");
        assert_eq!(
            meta.len(),
            17,
            "grand-v12-style chained registry must be M=17"
        );
        let (zoo32, decoded) = parse_canonical_model_meta(&meta).expect("valid nested metadata");
        assert!(zoo32);
        assert_eq!(decoded, features);

        // grand-v13 canonical metadata carries a second chained registry byte.
        // PIPRPARC must preserve the exact 18-byte canonical image and roundtrip
        // SYNSKEL/BALANCE/UTF8 plus the uniform q4 SSE geometry through byte17.
        let mut v13_features = features;
        v13_features.synskel_mode = SYNSKEL_CANONICAL;
        v13_features.balance_mask = BALANCE_ALL;
        v13_features.utf8_mask = UTF8_ALL;
        v13_features.sse_cascade_qbits = SSE13_QBITS;
        v13_features.sse_cascade_stage_bits = SSE13_UNIFORM_STAGE_BITS;
        let meta13 = canonical_length_zero_model_meta(true, v13_features, None)
            .expect("build grand-v13 nested metadata");
        assert_eq!(meta13.len(), 18, "grand-v13 chained registry must be M=18");
        assert_eq!(meta13[16] & EXTC_MORE, EXTC_MORE);
        assert_eq!(meta13[17] & EXTC2_SSE_Q4UNIFORM, EXTC2_SSE_Q4UNIFORM);
        let (zoo32_13, decoded13) =
            parse_canonical_model_meta(&meta13).expect("valid grand-v13 nested metadata");
        assert!(zoo32_13);
        assert_eq!(decoded13, v13_features);
        let err = parse_canonical_model_meta(&meta13[..17])
            .expect_err("truncated grand-v13 byte17 must reject");
        assert!(err.contains("truncated"), "unexpected error: {err}");

        // grand-v15 canonical metadata carries the full byte18 chain.  The
        // strict nested parser must strip both chain markers exactly like
        // canonical streaming decode and roundtrip the byte18 feature registry.
        let mut v15_features = v13_features;
        v15_features.u16res = true;
        v15_features.xray2d_mask = XRAY2D_CANONICAL_MASK;
        v15_features.numcol_mask = NUMCOL_ALL;
        v15_features.domainkey_mask = DOMAINKEY_ALL;
        v15_features.osdbrow = true;
        v15_features.osdbrow_mask = OSDBROW_CANONICAL_MASK;
        v15_features.saospec_mask = SAOSPEC_ALL;
        v15_features.zipstruct_mask = ZIPSTRUCT_ALL;
        v15_features.precond_stride = 4;
        let meta15 = canonical_length_zero_model_meta(true, v15_features, None)
            .expect("build grand-v15 nested metadata");
        assert_eq!(meta15.len(), 19, "grand-v15 chained registry must be M=19");
        assert_eq!(meta15[16] & EXTC_MORE, EXTC_MORE);
        assert_eq!(meta15[17] & EXTC2_MORE, EXTC2_MORE);
        assert_eq!(meta15[18], 0x3f);
        let (zoo32_15, decoded15) =
            parse_canonical_model_meta(&meta15).expect("valid grand-v15 nested metadata");
        assert!(zoo32_15);
        assert_eq!(decoded15, v15_features);
        let err = parse_canonical_model_meta(&meta15[..18])
            .expect_err("truncated grand-v15 byte18 must reject");
        assert!(err.contains("truncated"), "unexpected error: {err}");

        let mut nonzero_len = meta.clone();
        nonzero_len[15] = 1;
        let err = parse_canonical_model_meta(&nonzero_len)
            .expect_err("nonzero nested arithmetic length must reject");
        assert!(err.contains("length zero"), "unexpected error: {err}");

        let truncated = &meta[..16];
        let err = parse_canonical_model_meta(truncated)
            .expect_err("truncated chained registry must reject");
        assert!(err.contains("truncated"), "unexpected error: {err}");

        let mut trailing = meta.clone();
        trailing.push(0);
        let err = parse_canonical_model_meta(&trailing)
            .expect_err("trailing nested metadata must reject");
        assert!(err.contains("trailing bytes"), "unexpected error: {err}");

        let mut pp41 = meta.clone();
        pp41[10] |= EXTV8_PP41;
        let err = parse_canonical_model_meta(&pp41).expect_err("nested PP41 selection must reject");
        assert!(err.contains("PP41"), "unexpected error: {err}");

        let mut e8e9 = meta.clone();
        e8e9[16] |= EXTC_E8E9;
        let err = parse_canonical_model_meta(&e8e9).expect_err("nested E8E9 selection must reject");
        assert!(
            err.contains("E8E9") || err.contains("STORE"),
            "unexpected error: {err}"
        );

        let mut store = meta.clone();
        store[16] |= EXTC_STORE;
        let err =
            parse_canonical_model_meta(&store).expect_err("nested STORE selection must reject");
        assert!(
            err.contains("E8E9") || err.contains("STORE"),
            "unexpected error: {err}"
        );
    }
}
