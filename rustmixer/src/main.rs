use std::env;
use std::fs;
use std::fs::File;
use std::io::Write;
use std::process::ExitCode;
use std::time::Instant;

use pipr::fixed::{
    adaptive_decode_fixed_direct_with_feature_options,
    adaptive_encode_fixed_direct_with_report_feature_options, FixedFeatureOptions,
    CROWN2_ALL, CROWN2_DBLIND, CROWN2_DBLIND3, CROWN2_KNOWN, CROWN2_MIXER2L, CROWN2_WMATCHBIG,
    CROWN2_WORDIND, CROWN2_WORDMATCH,
};
use pipr::text_experts::TEXT_ALL;

const MAGIC: &[u8; 4] = b"PIPR";
const VERSION_LEGACY: u8 = 1;
const VERSION_GRAND: u8 = 2;
const VERSION_CROWN2: u8 = 3;
const CODEC_FIXED_DIRECT: u8 = 1;
const CODEC_FIXED_GRAND: u8 = 2;
const HEADER_LEN: usize = 16;

// Unified 16-bit feature flag word, stored little-endian in header bytes 6..7
// for version-2/codec-2 files.  Bits 0..3 deliberately retain the exact p25
// zoo32/match/align meanings, so p25 streams with byte7=0 decode under the
// unified layout.  Bits 5..11 are the p26 text ablation mask and bits 12..13
// are the validated p19 confidence-skip margin code.  Bit 14 is the grand-v3
// PPMD escape-cascade feature; bit 15 remains reserved-zero.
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
// grand-v4 extended header byte 8 bit: p33-diet2 geometry.  The stand-alone
// diet2 branch used feature-word bit 14, but grand-v3 had already assigned
// that bit to PPMD; version-3 streams therefore carry diet2 here instead.
const EXT_DIET2: u8 = 0x40;
const EXT_KNOWN: u8 = CROWN2_KNOWN | EXT_DIET2;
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

const USAGE: &str = "usage:\n  pipr c [--zoo32|--no-zoo32] [--match|--no-match] [--align|--no-align] [--align4|--no-align4] [--align16|--no-align16] [--sse|--no-sse] [--textmask N|--no-text] [--confskip 64|128|--no-confskip] [--ppmd|--no-ppmd] [--wordmatch|--dblind|--wordind|--mixer2l|--dblind3|--crown2|--no-crown2] [--diet2|--no-diet2] [--grand|--legacy] [--raw] <input> <output>\n  pipr d [same model options] [--raw --length N] <input> <output>\n\nDefault files are self-describing grand-v4 PIPR streams.  Streams without\nextended features remain version-2/codec-2 with a 16-bit feature word in\nheader bytes 6..7 and a 64-bit big-endian length; streams with crown2 or\ndiet2 extended features use version-3/codec-2, put the extension byte in\nheader byte 8, and use a 56-bit length in bytes 9..15.  The default\ncomposition enables grand-v3 (including PPMD), the validated crown2 indirect\nand multi-layer-mixer families, and diet2 memory geometry.  --no-crown2\n--no-diet2 reproduces canonical grand-v3; adding --no-ppmd reproduces\ncanonical grand-v2.  --legacy selects the exact version-1/codec-1\nfinal-merge bitstream.  --raw reads/writes only the arithmetic payload; raw\ndecoding requires --length and explicitly matching model flags.";

struct Args {
    mode: String,
    input: String,
    output: String,
    raw: bool,
    zoo32: bool,
    features: FixedFeatureOptions,
    length: Option<usize>,
}

fn parse_confskip(value: &str) -> Result<u16, String> {
    let parsed = value
        .parse::<u16>()
        .map_err(|_| "--confskip must be one of 0, 64, or 128".to_string())?;
    match parsed {
        0 | 64 | 128 => Ok(parsed),
        _ => Err("--confskip must be one of 0, 64, or 128".to_string()),
    }
}

fn parse_args() -> Result<Args, String> {
    let mut positional = Vec::new();
    let mut raw = false;
    let mut zoo32 = true;
    let mut features = FixedFeatureOptions::grand_diet2();
    let mut length = None;
    let mut it = env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--raw" => raw = true,
            "--zoo32" => zoo32 = true,
            "--no-zoo32" => zoo32 = false,
            "--match" => features.match_model = true,
            "--no-match" => features.match_model = false,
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
            "--legacy" => features = FixedFeatureOptions::legacy(),
            "--grand" => features = FixedFeatureOptions::grand_diet2(),
            "--length" => {
                let value = it.next().ok_or("--length requires a value")?;
                length = Some(
                    value
                        .parse::<usize>()
                        .map_err(|_| "--length must be a nonnegative integer")?,
                );
            }
            "--help" | "-h" => return Err(USAGE.to_string()),
            _ if arg.starts_with('-') => return Err(format!("unknown option {arg}\n{USAGE}")),
            _ => positional.push(arg),
        }
    }
    if positional.len() != 3 || (positional[0] != "c" && positional[0] != "d") {
        return Err(USAGE.to_string());
    }
    Ok(Args {
        mode: positional[0].clone(),
        input: positional[1].clone(),
        output: positional[2].clone(),
        raw,
        zoo32,
        features,
        length,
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
    })
}

fn header_bytes(
    len: usize,
    zoo32: bool,
    features: FixedFeatureOptions,
) -> Result<[u8; HEADER_LEN], String> {
    let mut out = [0u8; HEADER_LEN];
    out[..4].copy_from_slice(MAGIC);
    let extended = features.crown2 | if features.diet2 { EXT_DIET2 } else { 0 };
    if extended != 0 {
        if features.crown2 & !CROWN2_KNOWN != 0 {
            return Err(format!("unrepresentable crown2 feature bits {}", features.crown2));
        }
        if features.crown2 & CROWN2_WMATCHBIG != 0 && features.crown2 & CROWN2_WORDMATCH == 0 {
            return Err("extended bit 0x20 requires crown2 word-match bit 0x01".into());
        }
        // Version-3 extended header: bytes 6..7 are the unchanged grand
        // feature word, byte 8 is the extended feature byte, and the
        // uncompressed length is a 56-bit big-endian integer in bytes 9..15.
        // Inputs of 64 PiB or more are not representable in this format.
        if len >= (1usize << 56) {
            return Err("input length does not fit in the version-3 56-bit length field".into());
        }
        out[4] = VERSION_CROWN2;
        out[5] = CODEC_FIXED_GRAND;
        let flags = feature_flags(zoo32, features)?;
        out[6] = flags as u8;
        out[7] = (flags >> 8) as u8;
        out[8] = extended;
        out[9..HEADER_LEN].copy_from_slice(&(len as u64).to_be_bytes()[1..]);
    } else if features.any() {
        out[4] = VERSION_GRAND;
        out[5] = CODEC_FIXED_GRAND;
        let flags = feature_flags(zoo32, features)?;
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

fn parse_header(filebytes: &[u8]) -> Result<(usize, bool, FixedFeatureOptions, &[u8]), String> {
    if filebytes.len() < HEADER_LEN {
        return Err("compressed file is too short for the 16-byte PIPR header".into());
    }
    if &filebytes[..4] != MAGIC {
        return Err("compressed file does not start with the PIPR magic".into());
    }
    let version = filebytes[4];
    let codec = filebytes[5];
    let byte6 = filebytes[6];
    let byte7 = filebytes[7];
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
            zoo32 = flags & FLAG_ZOO32 != 0;
            features = features_from_flags(flags)?;
        }
        (VERSION_CROWN2, CODEC_FIXED_GRAND) => {
            let flags = byte6 as u16 | ((byte7 as u16) << 8);
            zoo32 = flags & FLAG_ZOO32 != 0;
            features = features_from_flags(flags)?;
            let xbyte = filebytes[8];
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
            lenbytes[1..].copy_from_slice(&filebytes[9..HEADER_LEN]);
            let n64 = u64::from_be_bytes(lenbytes);
            let n = usize::try_from(n64)
                .map_err(|_| "compressed length does not fit in usize")?;
            return Ok((n, zoo32, features, &filebytes[16..]));
        }
        (_, _) => {
            return Err(format!(
                "unsupported PIPR version/codec combination {version}/{codec}"
            ))
        }
    }

    let mut lenbytes = [0u8; 8];
    lenbytes.copy_from_slice(&filebytes[8..HEADER_LEN]);
    let n64 = u64::from_be_bytes(lenbytes);
    let n = usize::try_from(n64).map_err(|_| "compressed length does not fit in usize")?;
    Ok((n, zoo32, features, &filebytes[16..]))
}

fn feature_string(features: FixedFeatureOptions) -> String {
    format!(
        "match={} align4={} align16={} sse={} textmask={} confskip={} ppmd={} crown2=0x{:02x} diet2={}",
        features.match_model,
        features.align4,
        features.align16,
        features.sse,
        features.text_mask,
        features.conf_skip_margin,
        features.ppmd,
        features.crown2,
        features.diet2,
    )
}

fn run() -> Result<(), String> {
    let args = parse_args()?;
    match args.mode.as_str() {
        "c" => {
            let data =
                fs::read(&args.input).map_err(|e| format!("cannot read {}: {e}", args.input))?;
            let started = Instant::now();
            let (payload, mixer_report) = adaptive_encode_fixed_direct_with_report_feature_options(
                &data,
                args.zoo32,
                args.features,
            );
            let elapsed = started.elapsed().as_secs_f64();
            let header_len = if args.raw { 0 } else { HEADER_LEN };
            let output_len = payload.len() + header_len;
            // Write the small header and arithmetic payload directly as large
            // blocks rather than copying the payload into a second container.
            let mut output = File::create(&args.output)
                .map_err(|e| format!("cannot create {}: {e}", args.output))?;
            if !args.raw {
                let header = header_bytes(data.len(), args.zoo32, args.features)?;
                output
                    .write_all(&header)
                    .map_err(|e| format!("cannot write {}: {e}", args.output))?;
            }
            output
                .write_all(&payload)
                .map_err(|e| format!("cannot write {}: {e}", args.output))?;
            eprintln!(
                "codec=grandv4 zoo32={} {} raw={} compressed={} payload={} bpb={:.6} seconds={:.3} mbps={:.3}",
                args.zoo32,
                feature_string(args.features),
                args.raw,
                output_len,
                payload.len(),
                if data.is_empty() {
                    0.0
                } else {
                    8.0 * output_len as f64 / data.len() as f64
                },
                elapsed,
                if elapsed > 0.0 {
                    data.len() as f64 / elapsed / 1_000_000.0
                } else {
                    0.0
                },
            );
            eprintln!("mixer_memory {}", mixer_report);
        }
        "d" => {
            let filebytes =
                fs::read(&args.input).map_err(|e| format!("cannot read {}: {e}", args.input))?;
            let (length, zoo32, features, payload) = if args.raw {
                let n = args.length.ok_or("raw decoding requires --length N")?;
                (n, args.zoo32, args.features, filebytes.as_slice())
            } else {
                parse_header(&filebytes)?
            };
            let started = Instant::now();
            let decoded =
                adaptive_decode_fixed_direct_with_feature_options(payload, length, zoo32, features);
            let elapsed = started.elapsed().as_secs_f64();
            let mut output = File::create(&args.output)
                .map_err(|e| format!("cannot create {}: {e}", args.output))?;
            output
                .write_all(&decoded)
                .map_err(|e| format!("cannot write {}: {e}", args.output))?;
            eprintln!(
                "decoded={} compressed_payload={} zoo32={} {} seconds={:.3} mbps={:.3}",
                decoded.len(),
                payload.len(),
                zoo32,
                feature_string(features),
                elapsed,
                if elapsed > 0.0 {
                    decoded.len() as f64 / elapsed / 1_000_000.0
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
