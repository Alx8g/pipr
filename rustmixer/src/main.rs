use std::env;
use std::fs;
use std::fs::File;
use std::io::Write;
use std::process::ExitCode;
use std::time::Instant;

use pipr::diet_mixer::DietProfile;
use pipr::fixed::{
    adaptive_decode_fixed_direct_with_feature_options,
    adaptive_encode_fixed_direct_with_report_feature_options, FixedFeatureOptions,
};
use pipr::text_experts::TEXT_ALL;

const MAGIC: &[u8; 4] = b"PIPR";
const VERSION_LEGACY: u8 = 1;
const VERSION_GRAND: u8 = 2;
const CODEC_FIXED_DIRECT: u8 = 1;
const CODEC_FIXED_GRAND: u8 = 2;
const HEADER_LEN: usize = 16;

// Unified 16-bit feature flag word, stored little-endian in header bytes 6..7
// for version-2/codec-2 files.  Bits 0..3 deliberately retain the exact p25
// zoo32/match/align meanings, so p25 streams with byte7=0 decode under the
// unified layout.  Bits 5..11 are the p26 text ablation mask and bits 12..13
// are the validated p19 confidence-skip margin code.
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
// Bit 15 was reserved and zero in every grand-v2 stream.  It now marks an
// explicit numeric compression level; the low fifteen bits then carry the
// level number rather than independent feature flags.  Streams without the
// marker retain the exact legacy/grand feature-word layout, so all pre-level
// files decode unchanged.
const LEVEL_FLAG: u16 = 1 << 15;
const LEVEL_VALUE_MASK: u16 = !LEVEL_FLAG;
const KNOWN_FLAGS: u16 = FLAG_ZOO32
    | FLAG_MATCH
    | FLAG_ALIGN4
    | FLAG_ALIGN16
    | FLAG_SSE
    | TEXT_MASK_FLAGS
    | CONFSKIP_MASK_FLAGS;

// Compatibility namespace for p21's experimental version-1/codec-2 SSE-only
// files.  New grand-v2 files are never written in that ambiguous form.
const LEGACY_SSE_FLAG_ZOO32: u8 = 1;
const LEGACY_SSE_FLAG_SSE: u8 = 2;

const USAGE: &str = "usage:\n  pipr c [--level 1..9] [--zoo32|--no-zoo32] [--match|--no-match] [--align|--no-align] [--sse|--no-sse] [--textmask N|--no-text] [--confskip 64|128|--no-confskip] [--grand|--legacy] [--raw] <input> <output>\n  pipr d [same model options] [--raw --length N] <input> <output>\n\nDefault files are self-describing grand-v2 PIPR streams.  --level selects a\ncurated speed/ratio composition; reduced levels are stored in feature-word\nbit 15 plus a low-bit level number, so normal decode needs no model options.\nLevel 9 is the full grand-v2 composition and level 1 is the fastest Lean\npareto tier.  Manual grand feature compositions remain supported.  Reduced\nexperimental substrate overrides require either an exact --level or --raw;\nraw decoding also requires --length and explicitly matching model flags.";

struct Args {
    mode: String,
    input: String,
    output: String,
    raw: bool,
    zoo32: bool,
    features: FixedFeatureOptions,
    length: Option<usize>,
    level: Option<u8>,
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
            f = FixedFeatureOptions::grand();
            f.text_mask = 1;
            f.conf_skip_margin = 128;
        }
        // Exact full grand-v2 default composition.
        9 => {
            f = FixedFeatureOptions::grand();
        }
        _ => unreachable!(),
    }
    Ok((zoo32, f))
}

fn parse_args() -> Result<Args, String> {
    let mut positional = Vec::new();
    let mut raw = false;
    let mut zoo32 = true;
    let mut features = FixedFeatureOptions::grand();
    let mut length = None;
    let mut level = None;
    let mut it = env::args().skip(1);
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
            "--level" => {
                let value = it.next().ok_or("--level requires a value")?;
                let parsed = value
                    .parse::<u8>()
                    .map_err(|_| "--level must be an integer in 1..=9")?;
                let (lz, lf) = level_features(parsed)?;
                zoo32 = lz;
                features = lf;
                level = Some(parsed);
            }
            "--diet" => {
                let value = it.next().ok_or("--diet requires a value")?;
                features.diet_profile = parse_diet(&value)?;
            }
            "--legacy" => {
                features = FixedFeatureOptions::legacy();
                zoo32 = true;
                level = None;
            }
            "--grand" => {
                features = FixedFeatureOptions::grand();
                zoo32 = true;
                level = None;
            }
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
    if let Some(lv) = level {
        let (expect_zoo, expect_features) = level_features(lv)?;
        if zoo32 != expect_zoo || features != expect_features {
            return Err(
                "--level is a self-describing curated model and cannot be combined with feature overrides; use --raw for experimental custom substrates"
                    .into(),
            );
        }
    }
    Ok(Args {
        mode: positional[0].clone(),
        input: positional[1].clone(),
        output: positional[2].clone(),
        raw,
        zoo32,
        features,
        length,
        level,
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
        diet_profile: DietProfile::Full,
        match_orders: 7,
        match_backward_cap: 64,
        match_ways: 4,
        sse_variant: 0,
    })
}

fn header_bytes(
    len: usize,
    zoo32: bool,
    features: FixedFeatureOptions,
    level: Option<u8>,
) -> Result<[u8; HEADER_LEN], String> {
    let mut out = [0u8; HEADER_LEN];
    out[..4].copy_from_slice(MAGIC);
    if features.any() {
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
    } else {
        // Bit-for-bit the final-merge container header.  In particular the
        // variant/extension byte is zero and the payload is the legacy model.
        out[4] = VERSION_LEGACY;
        out[5] = CODEC_FIXED_DIRECT;
        out[6] = if zoo32 { FLAG_ZOO32 as u8 } else { 0 };
        out[7] = 0;
    }
    out[8..HEADER_LEN].copy_from_slice(&(len as u64).to_be_bytes());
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
        "match={} align4={} align16={} sse={} textmask={} confskip={} diet={} mo={} mc={} mw={} sv={}",
        features.match_model,
        features.align4,
        features.align16,
        features.sse,
        features.text_mask,
        features.conf_skip_margin,
        features.diet_profile.name(),
        features.match_orders,
        features.match_backward_cap,
        features.match_ways,
        features.sse_variant,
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
                let header = header_bytes(data.len(), args.zoo32, args.features, args.level)?;
                output
                    .write_all(&header)
                    .map_err(|e| format!("cannot write {}: {e}", args.output))?;
            }
            output
                .write_all(&payload)
                .map_err(|e| format!("cannot write {}: {e}", args.output))?;
            eprintln!(
                "codec=grandv2 zoo32={} {} raw={} compressed={} payload={} bpb={:.6} seconds={:.3} mbps={:.3}",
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
