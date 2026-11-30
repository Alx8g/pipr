# pipr archive format specifications

This directory is the public format reference for pipr archives.

* [PPR2](PPR2.md): the unencrypted archive container.
* [PSLD](PSLD.md): the solid payload that represents files and directories inside a solid PPR2 archive.
* [PPRX](PPRX.md): the encrypted wrapper around a complete PPR2 archive.
* [Compatibility and freeze policy](../compatibility.md): versioning, rollout, and stability rules.

These documents describe the container formats implemented by the native command line tool and the browser extractor. They are written for independent reviewers, integrators, and future implementers.

## Common encodings

Unless a document says otherwise:

* Fixed width integer fields are unsigned and little endian.
* `uvar` is an unsigned base 128 variable length integer. Seven payload bits are stored in each byte, least significant group first. The high bit means another byte follows. A value uses at most ten bytes, and the tenth byte must be at most 1. Writers must use the shortest form. Current readers accept some non shortest forms for compatibility, but new writers must not emit them.
* SHA-256 means the 32 byte digest defined by FIPS 180-4.
* CRC-32 means the reflected IEEE 802.3 CRC used by zlib, with initial value `0xffffffff` and final xor `0xffffffff`.
* All lengths are byte lengths, not character counts.
* Unknown versions, unknown type identifiers, set reserved bits, bytes not defined by the applicable layout, inconsistent lengths, and arithmetic overflow are hard parse errors. A reader must not guess or partially decode them.

## Scope and current codec status

PPR2, PSLD, and PPRX are stable public envelopes. The compression backend payloads inside PPR2 are self identifying implementation formats. Their complete bit level algorithms are large and are currently specified by the reference source in `native/`, not restated here. The public contract is that a backend identifier never changes meaning, decoders keep accepting every frozen backend payload they accepted before, and incompatible codec changes require a new identifier or container version.

The same rule applies to reversible filter operation payloads. Their envelope and operation registry are public here; the operation payload details remain reference implementation formats until a separate codec specification is written.

This means the documents are sufficient to inspect, validate, encrypt, decrypt, and parse archives structurally. Full independent reimplementation of every compressor is not yet practical without reading the reference decoder source. That limitation is explicit rather than hidden.
