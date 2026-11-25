use std::env;
use std::fs;
use std::process::ExitCode;
use std::time::Instant;

use pipr::fixed::{
    adaptive_decode_fixed_direct_with_feature_options,
    adaptive_encode_fixed_direct_with_report_feature_options, FixedFeatureOptions,
};

const MAGIC: &[u8; 4] = b"PIPR";
const VERSION_LEGACY: u8 = 1;
const VERSION_MATCH_MODEL: u8 = 2;
const CODEC_FIXED_DIRECT: u8 = 1;
const CODEC_FIXED_MATCH: u8 = 2;
const FLAG_ZOO32: u8 = 1;
const FLAG_MATCH: u8 = 2;
const FLAG_ALIGN4: u8 = 4;
const FLAG_ALIGN16: u8 = 8;
const HEADER_LEN: usize = 16;

const USAGE: &str = "usage:\n  pipr c [--zoo32|--no-zoo32] [--match|--no-match] [--align|--no-align] [--no-align4] [--no-align16] [--legacy] [--raw] <input> <output>\n  pipr d [--zoo32|--no-zoo32] [--match|--no-match] [--align|--no-align] [--no-align4] [--no-align16] [--legacy] [--raw --length N] <input> <output>\n\nDefault files are self-describing PIPR streams.  The default codec is version 2,\ncodec id 2: fixed-point memory-diet direct mixer plus causal order-4/6/8\nlong-range match experts and offset-mod-4/mod-16 positional bit experts.  --legacy selects\nthe version-1 codec-id-1 bitstream exactly.  --raw reads/writes only the\narithmetic payload; raw decoding requires --length and the correct model flags.\nSleeping power-of-two-quantized sparse order-32 remains enabled by default;\nuse --no-zoo32 for the memory-minimal ablation configuration.";

struct Args {
    mode: String,
    input: String,
    output: String,
    raw: bool,
    zoo32: bool,
    features: FixedFeatureOptions,
    length: Option<usize>,
}

fn parse_args() -> Result<Args, String> {
    let mut positional = Vec::new();
    let mut raw = false;
    let mut zoo32 = true;
    let mut features = FixedFeatureOptions::match_aligned();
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
            "--legacy" => features = FixedFeatureOptions::legacy(),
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

fn write_header(out: &mut Vec<u8>, len: usize, zoo32: bool, features: FixedFeatureOptions) {
    out.extend_from_slice(MAGIC);
    if features.any() {
        out.push(VERSION_MATCH_MODEL);
        out.push(CODEC_FIXED_MATCH);
    } else {
        out.push(VERSION_LEGACY);
        out.push(CODEC_FIXED_DIRECT);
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
    out.push(flags);
    out.push(0);
    out.extend_from_slice(&(len as u64).to_be_bytes());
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
    let flags = filebytes[6];
    let features = match (version, codec) {
        (VERSION_LEGACY, CODEC_FIXED_DIRECT) => {
            if flags & !FLAG_ZOO32 != 0 {
                return Err(format!("unsupported legacy codec flags {flags}"));
            }
            FixedFeatureOptions::legacy()
        }
        (VERSION_MATCH_MODEL, CODEC_FIXED_MATCH) => {
            if flags & !(FLAG_ZOO32 | FLAG_MATCH | FLAG_ALIGN4 | FLAG_ALIGN16) != 0 {
                return Err(format!("unsupported match-codec flags {flags}"));
            }
            FixedFeatureOptions {
                match_model: flags & FLAG_MATCH != 0,
                align4: flags & FLAG_ALIGN4 != 0,
                align16: flags & FLAG_ALIGN16 != 0,
            }
        }
        (_, _) => {
            return Err(format!(
                "unsupported PIPR version/codec combination {version}/{codec}"
            ))
        }
    };
    if filebytes[7] != 0 {
        return Err("nonzero reserved header byte".into());
    }
    let mut lenbytes = [0u8; 8];
    lenbytes.copy_from_slice(&filebytes[8..HEADER_LEN]);
    let n64 = u64::from_be_bytes(lenbytes);
    let n = usize::try_from(n64).map_err(|_| "compressed length does not fit in usize")?;
    Ok((n, flags & FLAG_ZOO32 != 0, features, &filebytes[16..]))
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
            let mut filebytes = Vec::new();
            if !args.raw {
                write_header(&mut filebytes, data.len(), args.zoo32, args.features);
            }
            filebytes.extend_from_slice(&payload);
            fs::write(&args.output, &filebytes)
                .map_err(|e| format!("cannot write {}: {e}", args.output))?;
            eprintln!(
                "codec=fixeddirect zoo32={} match={} align4={} align16={} raw={} compressed={} payload={} bpb={:.6} seconds={:.3} mbps={:.3}",
                args.zoo32,
                args.features.match_model,
                args.features.align4,
                args.features.align16,
                args.raw,
                filebytes.len(),
                payload.len(),
                if data.is_empty() {
                    0.0
                } else {
                    8.0 * filebytes.len() as f64 / data.len() as f64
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
            fs::write(&args.output, &decoded)
                .map_err(|e| format!("cannot write {}: {e}", args.output))?;
            eprintln!(
                "decoded={} compressed_payload={} zoo32={} match={} align4={} align16={} seconds={:.3} mbps={:.3}",
                decoded.len(),
                payload.len(),
                zoo32,
                features.match_model,
                features.align4,
                features.align16,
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
