use std::env;
use std::fs;
use std::process::ExitCode;

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() != 3 || (args[0] != "forward" && args[0] != "inverse") {
        return Err("usage: pp41_transform forward|inverse <input> <output>".into());
    }
    let data = fs::read(&args[1]).map_err(|e| format!("cannot read {}: {e}", args[1]))?;
    let out = if args[0] == "forward" {
        pipr::preproc::transform_ident512(&data).map_err(|e| e.to_string())?
    } else {
        pipr::preproc::inverse_bundle(&data).map_err(|e| e.to_string())?
    };
    fs::write(&args[2], out).map_err(|e| format!("cannot write {}: {e}", args[2]))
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
