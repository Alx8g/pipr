use std::env;
use std::fs;
use std::process::ExitCode;
use std::time::Instant;

use pipr::fixed::{
    adaptive_decode_fixed_direct_with_options, adaptive_encode_fixed_direct_with_report_options,
};

const MAGIC: &[u8; 4] = b"PIPR";
const VERSION: u8 = 1;
const CODEC_FIXED_DIRECT: u8 = 1;
const FLAG_ZOO32: u8 = 1;
const HEADER_LEN: usize = 16;

const USAGE: &str = "usage:\n  pipr c [--zoo32|--no-zoo32] [--raw] <input> <output>\n  pipr d [--zoo32|--no-zoo32] [--raw --length N] <input> <output>\n\nDefault files are self-describing: magic PIPR, version 1, codec 1\n(fixed-point memory-diet direct mixer), flags, and an 8-byte big-endian\nuncompressed length.  --raw reads/writes only the arithmetic payload; raw\ndecoding requires --length and the correct model flags.  Sleeping power-of-two-quantized sparse order-32\n(evidence: positive at both 1 MiB and 10 MiB) is enabled by default; use\n--no-zoo32 for the memory-minimal ablation configuration.";

struct Args {
    mode: String,
    input: String,
    output: String,
    raw: bool,
    zoo32: bool,
    length: Option<usize>,
}

fn parse_args() -> Result<Args, String> {
    let mut positional = Vec::new();
    let mut raw = false;
    let mut zoo32 = true;
    let mut length = None;
    let mut it = env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--raw" => raw = true,
            "--zoo32" => zoo32 = true,
            "--no-zoo32" => zoo32 = false,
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
        length,
    })
}

fn write_header(out: &mut Vec<u8>, len: usize, zoo32: bool) {
    out.extend_from_slice(MAGIC);
    out.push(VERSION);
    out.push(CODEC_FIXED_DIRECT);
    out.push(if zoo32 { FLAG_ZOO32 } else { 0 });
    out.push(0);
    out.extend_from_slice(&(len as u64).to_be_bytes());
}

fn parse_header(filebytes: &[u8]) -> Result<(usize, bool, &[u8]), String> {
    if filebytes.len() < HEADER_LEN {
        return Err("compressed file is too short for the 16-byte PIPR header".into());
    }
    if &filebytes[..4] != MAGIC {
        return Err("compressed file does not start with the PIPR magic".into());
    }
    if filebytes[4] != VERSION {
        return Err(format!("unsupported PIPR version {}", filebytes[4]));
    }
    if filebytes[5] != CODEC_FIXED_DIRECT {
        return Err(format!("unsupported codec id {}", filebytes[5]));
    }
    let flags = filebytes[6];
    if flags & !FLAG_ZOO32 != 0 {
        return Err(format!("unsupported codec flags {flags}"));
    }
    if filebytes[7] != 0 {
        return Err("nonzero reserved header byte".into());
    }
    let mut lenbytes = [0u8; 8];
    lenbytes.copy_from_slice(&filebytes[8..HEADER_LEN]);
    let n64 = u64::from_be_bytes(lenbytes);
    let n = usize::try_from(n64).map_err(|_| "compressed length does not fit in usize")?;
    Ok((n, flags & FLAG_ZOO32 != 0, &filebytes[16..]))
}

fn run() -> Result<(), String> {
    let args = parse_args()?;
    match args.mode.as_str() {
        "c" => {
            let data =
                fs::read(&args.input).map_err(|e| format!("cannot read {}: {e}", args.input))?;
            let started = Instant::now();
            let (payload, mixer_report) =
                adaptive_encode_fixed_direct_with_report_options(&data, args.zoo32);
            let elapsed = started.elapsed().as_secs_f64();
            let mut filebytes = Vec::new();
            if !args.raw {
                write_header(&mut filebytes, data.len(), args.zoo32);
            }
            filebytes.extend_from_slice(&payload);
            fs::write(&args.output, &filebytes)
                .map_err(|e| format!("cannot write {}: {e}", args.output))?;
            eprintln!(
                "codec=fixeddirect zoo32={} raw={} compressed={} payload={} bpb={:.6} seconds={:.3} mbps={:.3}",
                args.zoo32,
                data.len(),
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
            let (length, zoo32, payload) = if args.raw {
                let n = args.length.ok_or("raw decoding requires --length N")?;
                (n, args.zoo32, filebytes.as_slice())
            } else {
                parse_header(&filebytes)?
            };
            let started = Instant::now();
            let decoded = adaptive_decode_fixed_direct_with_options(payload, length, zoo32);
            let elapsed = started.elapsed().as_secs_f64();
            fs::write(&args.output, &decoded)
                .map_err(|e| format!("cannot write {}: {e}", args.output))?;
            eprintln!(
                "decoded={} compressed_payload={} zoo32={} seconds={:.3} mbps={:.3}",
                decoded.len(),
                payload.len(),
                zoo32,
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
