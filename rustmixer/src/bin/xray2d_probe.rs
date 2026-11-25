use pipr::u16res_experts::{U16ResExperts, XRAY2D_CANONICAL_MASK};

fn main() -> Result<(), String> {
    let path = std::env::args()
        .nth(1)
        .ok_or("usage: xray2d_probe <input>")?;
    let data = std::fs::read(&path).map_err(|e| format!("cannot read {path}: {e}"))?;
    let mut x = U16ResExperts::with_raster_mask(XRAY2D_CANONICAL_MASK);
    for (pos, &byte) in data.iter().enumerate() {
        x.update_byte(byte, pos);
    }
    println!("{}", x.report());
    Ok(())
}
