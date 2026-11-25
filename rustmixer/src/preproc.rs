//! PP41 reversible identifier-substitution preprocessing.
//!
//! The compressed payload of a PP41 container is a self-describing bundle:
//!
//! ```text
//! "PP41" | method uvarint | original_len uvarint | main_len uvarint |
//! main   | section_count uvarint | (len uvarint | section bytes)*
//! ```
//!
//! Method 2 is identifier substitution with a frequency dictionary in section
//! zero.  Methods 7 and 9 are retained only for decoder compatibility with the
//! p23/p41 transform vocabulary; the canonical encoder never emits them.
//!
//! Identifier tokenization reproduces Python's Unicode regex
//! `(?u)(?:[^\W\d_]|_)[\w']*`.  Python's `\w` is `str.isalnum()` plus
//! underscore (not the larger Unicode word property used by many regex
//! engines), so the exact category-L/N ranges are tabulated below.

use std::collections::HashMap;
use std::error::Error;
use std::fmt;

include!("pp41_unicode_tables.rs");

pub const PP41_MAGIC: &[u8; 4] = b"PP41";
pub const METHOD_IDENT_STATIC: usize = 2;
pub const METHOD_LZ_SPLIT: usize = 7;
pub const METHOD_IDENT_LZ_SPLIT: usize = 9;
pub const IDENT_CAP: usize = 512;

const DIRECT_TOKENS: &[u8] = &[
    1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27,
    28, 29, 30, 127,
];
const EXT_TOKEN: u8 = 31;
const ESC_TOKEN: u8 = 0;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreprocError(pub String);

impl fmt::Display for PreprocError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl Error for PreprocError {}

type PResult<T> = Result<T, PreprocError>;

fn err<T>(msg: impl Into<String>) -> PResult<T> {
    Err(PreprocError(msg.into()))
}

pub fn write_uvarint(mut value: usize, out: &mut Vec<u8>) {
    while value >= 0x80 {
        out.push(((value & 0x7f) as u8) | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

pub fn read_uvarint(buf: &[u8], mut pos: usize) -> PResult<(usize, usize)> {
    let start = pos;
    let mut value = 0u128;
    let mut shift = 0u32;
    loop {
        if pos >= buf.len() {
            return err(format!("truncated uvarint at byte {start}"));
        }
        let byte = buf[pos];
        pos += 1;
        value |= ((byte & 0x7f) as u128) << shift;
        if byte & 0x80 == 0 {
            if value > usize::MAX as u128 {
                return err(format!("oversized uvarint at byte {start}"));
            }
            return Ok((value as usize, pos));
        }
        shift += 7;
        if shift > 63 {
            return err(format!("oversized uvarint at byte {start}"));
        }
    }
}

fn escaped_byte(b: u8) -> bool {
    b <= 9 || (11..=31).contains(&b) || b == 127
}

fn escape_literal_into(data: &[u8], out: &mut Vec<u8>) {
    if !data.iter().copied().any(escaped_byte) {
        out.extend_from_slice(data);
        return;
    }
    for &b in data {
        if escaped_byte(b) {
            out.push(ESC_TOKEN);
        }
        out.push(b);
    }
}

pub fn pack_bundle(
    method: usize,
    original_len: usize,
    main: &[u8],
    sections: &[&[u8]],
) -> PResult<Vec<u8>> {
    if !matches!(
        method,
        METHOD_IDENT_STATIC | METHOD_LZ_SPLIT | METHOD_IDENT_LZ_SPLIT
    ) {
        return err(format!("unknown PP41 method {method}"));
    }
    let mut out = Vec::with_capacity(16 + main.len());
    out.extend_from_slice(PP41_MAGIC);
    write_uvarint(method, &mut out);
    write_uvarint(original_len, &mut out);
    write_uvarint(main.len(), &mut out);
    out.extend_from_slice(main);
    write_uvarint(sections.len(), &mut out);
    for section in sections {
        write_uvarint(section.len(), &mut out);
        out.extend_from_slice(section);
    }
    Ok(out)
}

/// Parse a bundle without copying its main stream or side sections.  This
/// matters at large-input scale: decode already owns the arithmetic-decoded
/// bundle, and copying the main stream would transiently duplicate most of it.
pub fn unpack_bundle<'a>(bundle: &'a [u8]) -> PResult<(usize, usize, &'a [u8], Vec<&'a [u8]>)> {
    if bundle.len() < PP41_MAGIC.len() + 3 || !bundle.starts_with(PP41_MAGIC) {
        return err("not a PP41 preprocessing bundle");
    }
    let mut pos = PP41_MAGIC.len();
    let (method, next) = read_uvarint(bundle, pos)?;
    pos = next;
    if !matches!(
        method,
        METHOD_IDENT_STATIC | METHOD_LZ_SPLIT | METHOD_IDENT_LZ_SPLIT
    ) {
        return err(format!("unknown PP41 method {method}"));
    }
    let (original_len, next) = read_uvarint(bundle, pos)?;
    pos = next;
    let (main_len, next) = read_uvarint(bundle, pos)?;
    pos = next;
    if main_len > bundle.len().saturating_sub(pos) {
        return err("truncated transformed main stream");
    }
    let main = &bundle[pos..pos + main_len];
    pos += main_len;
    let (section_count, next) = read_uvarint(bundle, pos)?;
    pos = next;
    let mut sections = Vec::with_capacity(section_count.min(16));
    for _ in 0..section_count {
        let (slen, next) = read_uvarint(bundle, pos)?;
        pos = next;
        if slen > bundle.len().saturating_sub(pos) {
            return err("truncated bundle side section");
        }
        sections.push(&bundle[pos..pos + slen]);
        pos += slen;
    }
    if pos != bundle.len() {
        return err(format!("trailing bytes in bundle: {}", bundle.len() - pos));
    }
    Ok((method, original_len, main, sections))
}

fn in_ranges(cp: u32, ranges: &[(u32, u32)]) -> bool {
    let mut lo = 0usize;
    let mut hi = ranges.len();
    while lo < hi {
        let mid = (lo + hi) / 2;
        let (start, end) = ranges[mid];
        if cp < start {
            hi = mid;
        } else if cp > end {
            lo = mid + 1;
        } else {
            return true;
        }
    }
    false
}

fn is_py_word(c: char) -> bool {
    in_ranges(c as u32, PY_WORD_RANGES)
}

fn is_py_decimal(c: char) -> bool {
    in_ranges(c as u32, PY_DECIMAL_RANGES)
}

fn is_ident_start(c: char) -> bool {
    c == '_' || (is_py_word(c) && !is_py_decimal(c))
}

fn is_ident_body(c: char) -> bool {
    c == '\'' || is_py_word(c)
}

fn for_each_identifier(text: &str, mut visit: impl FnMut(usize, usize)) {
    let mut pos = 0usize;
    while pos < text.len() {
        let ch = text[pos..].chars().next().expect("char boundary");
        if is_ident_start(ch) {
            let start = pos;
            pos += ch.len_utf8();
            while pos < text.len() {
                let body = text[pos..].chars().next().expect("char boundary");
                if !is_ident_body(body) {
                    break;
                }
                pos += body.len_utf8();
            }
            visit(start, pos);
        } else {
            pos += ch.len_utf8();
        }
    }
}

fn pack_dictionary(entries: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    write_uvarint(entries.len(), &mut out);
    for entry in entries {
        write_uvarint(entry.len(), &mut out);
        out.extend_from_slice(entry);
    }
    out
}

fn unpack_dictionary(section: &[u8]) -> PResult<Vec<Vec<u8>>> {
    let (count, mut pos) = read_uvarint(section, 0)?;
    let mut entries = Vec::with_capacity(count.min(4096));
    for _ in 0..count {
        let (size, next) = read_uvarint(section, pos)?;
        pos = next;
        if size > section.len().saturating_sub(pos) {
            return err("truncated substitution dictionary entry");
        }
        entries.push(section[pos..pos + size].to_vec());
        pos += size;
    }
    if pos != section.len() {
        return err("trailing bytes in substitution dictionary");
    }
    Ok(entries)
}

fn greedy_sort(items: &mut [(Vec<u8>, usize)], subtract_len: usize) {
    items.sort_by(|(ta, ca), (tb, cb)| {
        let sa = ca.saturating_mul(ta.len().saturating_sub(subtract_len));
        let sb = cb.saturating_mul(tb.len().saturating_sub(subtract_len));
        sb.cmp(&sa)
            .then_with(|| cb.cmp(ca))
            .then_with(|| ta.cmp(tb))
    });
}

fn rank_tokens_greedy(counts: &HashMap<Vec<u8>, usize>, max_entries: usize) -> Vec<Vec<u8>> {
    let mut direct_ranked: Vec<(Vec<u8>, usize)> = counts
        .iter()
        .map(|(token, count)| (token.clone(), *count))
        .collect();
    greedy_sort(&mut direct_ranked, 1);
    let direct: Vec<Vec<u8>> = direct_ranked
        .iter()
        .take(DIRECT_TOKENS.len())
        .map(|(token, _)| token.clone())
        .collect();
    let mut extended_ranked: Vec<(Vec<u8>, usize)> = counts
        .iter()
        .filter(|(token, _)| !direct.iter().any(|d| d == *token))
        .map(|(token, count)| (token.clone(), *count))
        .collect();
    greedy_sort(&mut extended_ranked, 2);
    let mut ranked = direct;
    ranked.extend(extended_ranked.into_iter().map(|(token, _)| token));
    ranked.truncate(max_entries);
    ranked
}

fn write_substitution_ref(index: usize, out: &mut Vec<u8>) {
    if index < DIRECT_TOKENS.len() {
        out.push(DIRECT_TOKENS[index]);
    } else {
        out.push(EXT_TOKEN);
        write_uvarint(index - DIRECT_TOKENS.len(), out);
    }
}

/// Forward identifier substitution, greedy cap-512 PP41 canonical form.
pub fn transform_ident512(data: &[u8]) -> PResult<Vec<u8>> {
    transform_ident_static(data, IDENT_CAP)
}

pub fn transform_ident_static(data: &[u8], max_entries: usize) -> PResult<Vec<u8>> {
    let Ok(text) = std::str::from_utf8(data) else {
        // Outside the text domain remain exactly reversible with escaped
        // literals and an empty dictionary.
        let mut main = Vec::with_capacity(data.len());
        escape_literal_into(data, &mut main);
        let dictionary = pack_dictionary(&[]);
        return pack_bundle(METHOD_IDENT_STATIC, data.len(), &main, &[&dictionary]);
    };

    let mut counts: HashMap<Vec<u8>, usize> = HashMap::new();
    for_each_identifier(text, |start, end| {
        let token = &data[start..end];
        if token.len() >= 2 {
            *counts.entry(token.to_vec()).or_insert(0) += 1;
        }
    });
    let dictionary_entries = rank_tokens_greedy(&counts, max_entries);
    let mut ids = HashMap::with_capacity(dictionary_entries.len());
    for (index, token) in dictionary_entries.iter().enumerate() {
        ids.insert(token.as_slice(), index);
    }

    let mut main = Vec::with_capacity(data.len() / 2 + 16);
    let mut cursor = 0usize;
    for_each_identifier(text, |start, end| {
        escape_literal_into(&data[cursor..start], &mut main);
        let token = &data[start..end];
        if token.len() >= 2 {
            if let Some(&index) = ids.get(token) {
                write_substitution_ref(index, &mut main);
            } else {
                escape_literal_into(token, &mut main);
            }
        } else {
            escape_literal_into(token, &mut main);
        }
        cursor = end;
    });
    escape_literal_into(&data[cursor..], &mut main);
    let dictionary = pack_dictionary(&dictionary_entries);
    pack_bundle(METHOD_IDENT_STATIC, data.len(), &main, &[&dictionary])
}

fn decode_substitution_stream(main: &[u8], dictionary: &[Vec<u8>]) -> PResult<Vec<u8>> {
    let mut direct_map = [usize::MAX; 256];
    for (index, &token) in DIRECT_TOKENS.iter().enumerate() {
        direct_map[token as usize] = index;
    }
    let mut out = Vec::with_capacity(main.len());
    let mut pos = 0usize;
    while pos < main.len() {
        let b = main[pos];
        if b == ESC_TOKEN {
            pos += 1;
            if pos >= main.len() {
                return err("truncated escaped literal in substitution stream");
            }
            out.push(main[pos]);
            pos += 1;
        } else if direct_map[b as usize] != usize::MAX {
            let index = direct_map[b as usize];
            let Some(entry) = dictionary.get(index) else {
                return err(format!("direct dictionary reference {index} out of range"));
            };
            out.extend_from_slice(entry);
            pos += 1;
        } else if b == EXT_TOKEN {
            let (rel_index, next) = read_uvarint(main, pos + 1)?;
            pos = next;
            let Some(index) = rel_index.checked_add(DIRECT_TOKENS.len()) else {
                return err("extended dictionary reference index overflow");
            };
            let Some(entry) = dictionary.get(index) else {
                return err(format!(
                    "extended dictionary reference {index} out of range"
                ));
            };
            out.extend_from_slice(entry);
        } else {
            out.push(b);
            pos += 1;
        }
    }
    Ok(out)
}

pub fn inverse_ident_static(main: &[u8], sections: &[&[u8]]) -> PResult<Vec<u8>> {
    if sections.len() != 1 {
        return err("ident-static expects exactly one dictionary section");
    }
    let dictionary = unpack_dictionary(sections[0])?;
    decode_substitution_stream(main, &dictionary)
}

pub fn inverse_lz_split(main: &[u8], sections: &[&[u8]]) -> PResult<Vec<u8>> {
    if sections.len() != 1 {
        return err("lz-split expects exactly one command section");
    }
    let commands = sections[0];
    let (count, mut pos) = read_uvarint(commands, 0)?;
    let (min_match, next) = read_uvarint(commands, pos)?;
    pos = next;
    let (tail_len, next) = read_uvarint(commands, pos)?;
    pos = next;
    let mut literal_pos = 0usize;
    let mut out = Vec::with_capacity(main.len());
    for _ in 0..count {
        if pos >= commands.len() {
            return err("truncated LZ split command");
        }
        let kind = commands[pos];
        pos += 1;
        let (length0, next) = read_uvarint(commands, pos)?;
        pos = next;
        if kind == 0 {
            if length0 > main.len().saturating_sub(literal_pos) {
                return err("LZ split literal command overruns literal stream");
            }
            out.extend_from_slice(&main[literal_pos..literal_pos + length0]);
            literal_pos += length0;
        } else if kind == 1 {
            let length = length0
                .checked_add(min_match)
                .ok_or_else(|| PreprocError("split LZ length overflow".into()))?;
            let (distance, next) = read_uvarint(commands, pos)?;
            pos = next;
            if distance == 0 || distance > out.len() {
                return err(format!(
                    "invalid split LZ distance {distance} with output history {}",
                    out.len()
                ));
            }
            let Some(copy_len) = length.checked_sub(tail_len) else {
                return err("split LZ literal tail consumes the entire match");
            };
            if copy_len == 0 {
                return err("split LZ literal tail consumes the entire match");
            }
            for _ in 0..copy_len {
                let b = out[out.len() - distance];
                out.push(b);
            }
            if tail_len != 0 {
                if tail_len > main.len().saturating_sub(literal_pos) {
                    return err("split LZ match tail overruns literal stream");
                }
                out.extend_from_slice(&main[literal_pos..literal_pos + tail_len]);
                literal_pos += tail_len;
            }
        } else {
            return err(format!("bad split LZ command kind {kind}"));
        }
    }
    if pos != commands.len() {
        return err("trailing bytes in split LZ command stream");
    }
    if literal_pos != main.len() {
        return err(format!(
            "split LZ literal stream has {} unconsumed bytes",
            main.len() - literal_pos
        ));
    }
    Ok(out)
}

pub fn inverse_ident_lz_split(main: &[u8], sections: &[&[u8]]) -> PResult<Vec<u8>> {
    if sections.len() != 2 {
        return err("ident-lz-split expects dictionary and command sections");
    }
    let ident_main = inverse_lz_split(main, &sections[1..2])?;
    inverse_ident_static(&ident_main, &sections[0..1])
}

/// Decode a complete PP41 bundle and verify its transmitted post-inverse
/// length.  Corrupt or inconsistent bundles are data errors, never partial
/// output.
pub fn inverse_bundle(bundle: &[u8]) -> PResult<Vec<u8>> {
    let (method, original_len, main, sections) = unpack_bundle(bundle)?;
    let restored = match method {
        METHOD_IDENT_STATIC => inverse_ident_static(main, &sections)?,
        METHOD_LZ_SPLIT => inverse_lz_split(main, &sections)?,
        METHOD_IDENT_LZ_SPLIT => inverse_ident_lz_split(main, &sections)?,
        _ => unreachable!(),
    };
    if restored.len() != original_len {
        return err(format!(
            "inverse length mismatch: got {}, header expected {original_len}",
            restored.len()
        ));
    }
    Ok(restored)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roundtrip(data: &[u8]) {
        let bundle = transform_ident512(data).expect("forward");
        let restored = inverse_bundle(&bundle).expect("inverse");
        assert_eq!(restored, data);
    }

    #[test]
    fn identifier_roundtrips_text_unicode_and_escapes() {
        roundtrip(b"def foo foo foo\nbar alpha alpha\n");
        roundtrip("ℝ ℝ ττ μν μν α² ²x _123 abc' abc'".as_bytes());
        roundtrip(b"a\x00b\x01c\x1fd\x7fe\n");
        roundtrip(b"");
        roundtrip(b"x");
    }

    #[test]
    fn non_utf8_roundtrips_as_escaped_literals() {
        let data = [0xff, 0, 1, 10, 31, 127, 128, b'a', 0xfe];
        roundtrip(&data);
    }

    #[test]
    fn malformed_reference_is_rejected() {
        let dictionary = pack_dictionary(&[]);
        let sections: [&[u8]; 1] = [&dictionary];
        let err = inverse_ident_static(&[1], &sections).unwrap_err();
        assert!(err.0.contains("out of range"));
        let err = inverse_ident_static(&[EXT_TOKEN], &sections).unwrap_err();
        assert!(err.0.contains("truncated uvarint"));
    }

    #[test]
    fn lz_split_inverse_reconstructs_and_rejects_bad_distance() {
        // original abcabcabc = literal abc, then a length-6 distance-3 copy.
        let main = b"abc";
        let mut commands = Vec::new();
        write_uvarint(2, &mut commands); // command count
        write_uvarint(3, &mut commands); // min_match
        write_uvarint(0, &mut commands); // tail_len
        commands.push(0);
        write_uvarint(3, &mut commands); // literal abc
        commands.push(1);
        write_uvarint(3, &mut commands); // length 3+min_match = 6
        write_uvarint(3, &mut commands); // distance 3
        let bundle = pack_bundle(METHOD_LZ_SPLIT, 9, main, &[&commands]).expect("pack");
        assert_eq!(inverse_bundle(&bundle).expect("inverse"), b"abcabcabc");

        commands[4] = 0; // literal length zero; the next byte is now a bad match kind position variant
        let corrupt = pack_bundle(METHOD_LZ_SPLIT, 9, main, &[&commands]).expect("pack corrupt");
        assert!(inverse_bundle(&corrupt).is_err());
    }

    #[test]
    fn malformed_bundles_are_rejected_without_panics() {
        assert!(inverse_bundle(b"").is_err());
        assert!(inverse_bundle(b"PP41").is_err());
        let mut unknown = Vec::new();
        unknown.extend_from_slice(PP41_MAGIC);
        write_uvarint(99, &mut unknown);
        unknown.extend_from_slice(&[0, 0, 0]);
        assert!(inverse_bundle(&unknown).is_err());

        let bundle = transform_ident512(b"alpha alpha alpha").expect("forward");
        let mut trailing = bundle.clone();
        trailing.push(0);
        assert!(inverse_bundle(&trailing).is_err());
        let truncated = &bundle[..bundle.len() - 1];
        assert!(inverse_bundle(truncated).is_err());
    }

    #[test]
    fn truncations_and_single_byte_mutations_do_not_panic() {
        let bundle =
            transform_ident512(b"alpha alpha beta beta gamma gamma alpha beta").expect("forward");
        for end in 0..bundle.len() {
            let _ = inverse_bundle(&bundle[..end]);
        }
        for pos in 0..bundle.len() {
            let mut mutated = bundle.clone();
            mutated[pos] ^= 0x80;
            let _ = inverse_bundle(&mutated);
        }
    }

    #[test]
    fn unicode_combining_mark_breaks_python_word_tokens() {
        // Python re \w does not include combining marks.  Thus e<acute>foo is
        // two identifier pieces separated by a non-word mark, not one token.
        let text = "e\u{301}foo e\u{301}foo";
        let mut spans = Vec::new();
        for_each_identifier(text, |s, e| spans.push((s, e)));
        let tokens: Vec<&str> = spans.iter().map(|&(s, e)| &text[s..e]).collect();
        assert_eq!(tokens, vec!["e", "foo", "e", "foo"]);
    }
}
