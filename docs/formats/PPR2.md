# PPR2 archive container

PPR2 is the unencrypted pipr archive container. A `.pipr` file is either a PPR2 archive or a [PPRX](PPRX.md) encrypted wrapper whose plaintext is a complete PPR2 archive.

PPR2 is self describing. It carries the compressed payload length, the uncompressed payload digest, the backend dispatch identifier, optional reversible filter metadata, optional filename metadata, and enough information for a decoder to reject unknown versions before interpreting the payload.

## Byte layout

The fixed header is 78 bytes. All fixed width integer fields in this header are little endian.

| Offset | Size | Field | Meaning |
|---:|---:|---|---|
| 0 | 4 | magic | ASCII `PPR2` |
| 4 | 1 | container version | 1, 2, or 3 |
| 5 | 1 | flags | flag bits defined below |
| 6 | 8 | raw size | byte length of the raw untransformed payload |
| 14 | 32 | raw SHA-256 | SHA-256 of the raw untransformed payload |
| 46 | 4 | raw CRC-32 | CRC-32 of the raw untransformed payload, little endian |
| 50 | 8 | filtered size | byte length of the filtered payload before backend compression and before any store lane split |
| 58 | 8 | filter metadata size | byte length of the filter metadata region |
| 66 | 8 | backend payload size | byte length of the compressed backend payload region |
| 74 | 4 | header CRC-32 | CRC-32 defined below, little endian |

After the fixed header, the layout is:

1. Optional filename metadata, present only when flag bit 6 is set.
2. `filter metadata size` bytes of filter metadata.
3. `backend payload size` bytes of backend payload.
4. When the store lane flag is set, the rest of the file is the uncompressed store lane. No explicit length field exists for this trailing region.

When the store lane flag is clear, the archive must end exactly after the backend payload. Trailing bytes are invalid. When it is set, all trailing bytes are part of the solid payload and are covered indirectly by the raw payload digest.

## Flags

Bit numbers count from zero in the low bit.

| Bit | Name | Meaning |
|---:|---|---|
| 0 | solid | The raw payload is a [PSLD](PSLD.md) stream. When clear, the raw payload is the original single input byte string. |
| 1 | filters | Reversible filters were applied before backend compression. Filter metadata must be present. |
| 2-3 | backend low bits | Low two bits of the backend identifier. |
| 4 | store lane | A trailing uncompressed lane follows the backend payload. Valid only in version 2 or later, only for a solid archive, and only when bit 1 is clear. |
| 5 | backend extension bit | High bit of the backend identifier. |
| 6 | filename metadata | A stored input name follows the fixed header. Valid only in version 3. |
| 7 | reserved | Must be zero. |

The backend identifier is:

```text
backend = ((flags >> 2) & 0x03) | ((flags & 0x20) ? 0x04 : 0)
```

Identifiers 0 through 5 are assigned. Identifiers 6 and 7 are reserved and current readers reject them.

| Identifier | Dispatch name | Payload family |
|---:|---|---|
| 0 | fast | `EZ` version 4 block archive |
| 1 | balanced | Fusion `PIPR` stream versions 4 through 8, or `PTCM` version 2 when its own magic is present |
| 2 | ultra | Fusion `PIPR` stream versions 4 through 8, or `PTCM` version 2 when its own magic is present |
| 3 | turbo | FastCM `PIPR` stream versions 4 through 6, or `PCM1` version 2 or 3 when that magic is present |
| 4 | swift | `LCM1` version 7 stream |
| 5 | hutter | `H50A` version 1 stream |

A backend identifier is a dispatch contract, not a complete codec version number. The payload starts with its own codec framing where applicable. Current decoder implementations may dispatch more than one historical codec stream under the same identifier, as shown above. Existing identifiers must never be reassigned.

## Container versions

Version 1 is the base layout.

Version 2 adds the split store lane representation. Backend identifiers 4 and 5 also use flag bit 5, but that extension bit is not tied to a container version in current writers or readers: it can validly appear in versions 1, 2, or 3.

Version 3 adds filename metadata. Flag bit 6 is invalid in versions 1 and 2.

Versions are cumulative. For example, version 3 may use both a store lane and filename metadata.

## Filename metadata

When flag bit 6 is set, the filename region starts at offset 78:

| Field | Size | Meaning |
|---|---:|---|
| name length | 1 | byte length, 1 through 255 |
| name bytes | name length | UTF-8 input leaf name |

The name must be valid UTF-8. It must not be empty, `.`, or `..`. It must not contain NUL or `/`. It is a leaf name, not a path.

The stored name is metadata for choosing a default output name. It does not prove anything about the original file. Implementations that write it to a filesystem must still treat it as untrusted input.

The current native and browser validators implement the rules above. They do not yet reject `\` or drive style names such as `C:name` because Windows is not a supported target today. Portable writers should avoid both. This is recorded as a known hardening gap in the [threat model](../threat-model.md).

## Header CRC-32

The header CRC-32 covers:

1. Header bytes 0 through 73, ending immediately before the CRC field.
2. When filename metadata is present, the one byte name length followed by the name bytes.

It does not cover the CRC bytes themselves, filter metadata, backend payload, or store lane. This order means the filename region is covered by the framing check even though it physically follows the CRC field.

The CRC is a framing check, not a security authentication mechanism. An attacker who can modify an unencrypted archive can recompute every unencrypted checksum.

## Payload reconstruction and verification

A decoder must follow this order:

1. Parse and validate the fixed and variable header.
2. Decode exactly `backend payload size` bytes with the selected backend.
3. When the store lane flag is clear, require the decoded byte length to equal `filtered size`.
4. When the store lane flag is set, let `stored lane size` be the number of bytes after the backend payload. Require the decoded byte length to equal `filtered size - stored lane size`, then append the trailing lane bytes.
5. When flag bit 1 is set, invert the reversible transforms using the filter metadata.
6. Require the resulting raw payload length to equal `raw size`.
7. Require the CRC-32 and SHA-256 of the raw payload to match the header.
8. If the solid flag is set, parse the raw payload as PSLD before exposing entries or extracting files.

Verification failure at any stage means the whole archive fails. A decoder must not return partial plaintext as a successful result.

## Filter metadata

Filter metadata is empty unless flag bit 1 is set. If the flag is clear, `filter metadata size` must be zero and `filtered size` must equal `raw size`. If the flag is set, the metadata size must be nonzero and `filtered size` is the byte length after the forward transform.

Two forms occur:

* Exactly four bytes `WRTF`: the backend input was produced by the learned dictionary text transform in `native/pipr_wrt.hpp`.
* A `PFIL` envelope: composable reversible filter operations from `native/pipr_filters.hpp`.

The `PFIL` envelope is:

| Field | Encoding | Meaning |
|---|---|---|
| magic | 4 bytes | ASCII `PFIL` |
| metadata version | uvar | currently 1 |
| original size | uvar | byte length after all inverse operations |
| operation count | uvar | at most 1024 in the reference decoder |
| operations | repeated | `operation id` as uvar, `payload length` as uvar, then payload bytes |

Inverse operations are applied in reverse order. Operation identifiers currently assigned are:

| ID | Operation |
|---:|---|
| 1 | base64 expansion |
| 2 | executable branch transform |
| 3 | WAV transform |
| 4 | RGB image transform |
| 5 | CSV structure transform |
| 6 | JPEG recompression expansion |
| 7 | JSON structure transform |
| 8 | base64 expansion version 2 |
| 9 | WAV transform version 2 |
| 10 | raw image transform |
| 11 | embedded JPEG expansion |
| 12 | audio transform version 3 |
| 13 | hexadecimal expansion |
| 14 | raw image transform version 2 |
| 15 | embedded Flate rewrap |
| 16 | GIF transform |

Operation payload formats are currently reference implementation formats. They are part of the compatibility surface once emitted by a released encoder, so they cannot be redefined silently.

Solid archives can also carry per file `PFIL` metadata inside PSLD. That metadata does not set the outer PPR2 filters flag because it is part of the PSLD raw payload representation.

## Size and validation rules

A reader must reject an archive when:

* It is shorter than 78 bytes or its magic is not `PPR2`.
* Its version is not 1, 2, or 3.
* Reserved or version inappropriate flag bits are set.
* Its backend identifier is greater than 5.
* Filename metadata is malformed, unsafe, truncated, or covered by a mismatched header CRC.
* Filter metadata presence and the filters flag disagree.
* The store lane flag is used without a solid unfiltered archive.
* Any component length does not fit in memory or causes integer overflow.
* The file length is inconsistent with the component lengths.
* Backend output length, inverse filter output length, raw length, CRC-32, or SHA-256 does not match.

The reference implementation is memory resident. These rules validate structural consistency, but they do not make decoding a huge archive cheap. Resource limits remain the caller's responsibility.

## Producer notes

Current encoders are deterministic for the small fast mode golden vectors in the native test suite, including across thread counts. That is a regression property of those vectors, not a general promise that every input and mode has byte identical output forever.

An encoder may change compression choices without a format break when every frozen decoder can still decode the emitted payload. It must not change the meaning of an existing field, flag, backend identifier, transform operation, or validation rule.
