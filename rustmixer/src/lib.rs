//! Bit-compatible Rust port of pipr's Python adaptive byte-context mixer.
//!
//! The standalone raw compressed stream produced by [`adaptive_encode`] is
//! byte-for-byte compatible with the historical Python reference at its
//! documented total.  The hybrid codec path uses the explicit `total` argument
//! supplied through `ffi.rs` (2^24 in integrated pipr) and reproduces the
//! Python external-expert mixer and quantizer bitwise.

pub mod coder;
pub mod experts;
pub mod ffi;
pub mod mixer;
pub mod quant;
pub mod simd;

pub use mixer::{
    adaptive_decode, adaptive_decode_with_total, adaptive_encode, adaptive_encode_with_total,
    Mixer, FREQ_TOTAL,
};
