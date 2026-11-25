use std::env;
use std::fs;
use std::process::ExitCode;

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() != 3 || (args[0] != "forward" && args[0] != "inverse") {
        return Err("usage: e8e9_transform forward|inverse <input> <output>".into());
    }
    let mut data = fs::read(&args[1]).map_err(|e| format!("cannot read {}: {e}", args[1]))?;
    if args[0] == "forward" {
        pipr::e8e9::forward_in_place(&mut data);
    } else {
        pipr::e8e9::inverse_in_place(&mut data);
    }
    fs::write(&args[2], data).map_err(|e| format!("cannot write {}: {e}", args[2]))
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
