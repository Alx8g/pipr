//! Bit-compatible Rust port of pipr's Python adaptive byte-context mixer.
//!
//! The standalone raw compressed stream produced by [`adaptive_encode`] is
//! byte-for-byte compatible with the historical Python reference at its
//! documented total.  The hybrid codec path uses the explicit `total` argument
//! supplied through `ffi.rs` (2^24 in integrated pipr) and reproduces the
//! Python external-expert mixer and quantizer bitwise.

pub mod balance_experts;
pub mod chunked;
pub mod coder;
pub mod crown2_experts;
pub mod diet_experts;
pub mod diet_mixer;
pub mod dmc_experts;
pub mod domainkey_experts;
pub mod e8e9;
pub mod experts;
pub mod ffi;
pub mod ffi_fixed;
pub mod fixed;
pub mod gapxword_experts;
pub mod history;
pub mod linecap_experts;
pub mod mixer;
pub mod numcol_experts;
pub mod numeric_experts;
pub mod osdbrow_experts;
pub mod ppmd_expert;
pub mod precond;
pub mod preproc;
pub mod quant;
pub mod record_experts;
pub mod simd;
pub mod synskel_experts;
pub mod text_experts;
pub mod u16res_experts;
pub mod utf8_experts;
pub mod wikictx_experts;
pub mod zipstruct_experts;

pub use fixed::{
    adaptive_decode_fixed_direct, adaptive_encode_fixed_direct, DirectFixedPointByteMixer,
};
pub use mixer::{
    adaptive_decode, adaptive_decode_with_total, adaptive_encode, adaptive_encode_with_total,
    Mixer, FREQ_TOTAL,
};
