# PSLD solid payload format

PSLD is the binary representation used for a multi file or directory archive inside PPR2. It is not normally a standalone file format. When PPR2 flag bit 0 is set, the PPR2 raw payload is exactly one PSLD stream.

The stream contains a manifest followed by concatenated file payload bytes. The manifest records portable relative paths, permission bits, modification times, original file sizes, per file CRC-32 values, optional deduplication references, and optional per file reversible filter metadata.

## Stream layout

The stream begins with an eight byte header:

| Offset | Size | Field | Meaning |
|---:|---:|---|---|
| 0 | 4 | magic | ASCII `PSLD` |
| 4 | 1 | version | 1 or 2 |
| 5 | 1 | flags | must be zero |
| 6 | 1 | reserved | must be zero |
| 7 | 1 | reserved | must be zero |

Then two `uvar` values follow:

| Field | Meaning |
|---|---|
| entry count | number of manifest entries |
| data size | total byte length of the payload area after the manifest |

Each manifest entry follows. After the final entry, the payload area occupies exactly `data size` bytes and must end at the end of the stream. There are no trailing bytes.

## Entry type byte

Every entry starts with one type byte.

| Bits | Meaning |
|---|---|
| 0-1 | base type: 1 for file, 2 for directory |
| 2 | deduplication reference, `0x04`; valid only for a version 2 file |
| 3-5 | reserved; must be zero |
| 6 | per file filter metadata present, `0x40`; valid only for a version 2 file |
| 7 | store lane assignment, `0x80`; valid only for a version 2 file |

In version 1 every bit outside bits 0 and 1 must be zero. Base type 0 and base type 3 are invalid.

Deduplicated entries cannot have filter metadata or lane 1. The current format permits either filter metadata or a lane assignment on other file entries, including both together.

## Common entry fields

After the type byte, every entry uses this field order:

| Field | Encoding | Meaning |
|---|---|---|
| path length | uvar | 1 through 4096 bytes |
| mode | uvar | permission bits only, at most octal `0777` |
| modification seconds | uvar | signed Unix seconds encoded with zigzag |
| modification nanoseconds | uvar | 0 through 999999999 |
| original size | uvar | original file byte length; zero for directories |
| CRC-32 | 4 bytes little endian | CRC-32 of original file bytes; zero for directories |
| path bytes | path length bytes | relative path byte string |

Signed seconds use zigzag encoding. In the encoding formula, the left shift is taken modulo 2^64 and the right shift is the arithmetic sign extending shift on a 64 bit signed value:

```text
encoded = (seconds << 1) ^ (seconds >> 63)
```

Decoding is:

```text
seconds = (encoded >> 1) ^ -(encoded & 1)
```

Directories must have original size zero, CRC-32 zero, no lane assignment, no deduplication flag, and no filter metadata. Their modification times and permission bits may be nonzero.

File `original size` and CRC-32 always describe the file after inversion of any per file filter, not the stored representation.

## Paths

A path is a byte string using `/` as the separator. It must:

* Be 1 through 4096 bytes long.
* Not contain NUL.
* Not begin with `/`.
* Not contain `\`.
* Not contain an empty component.
* Not contain a component equal to `.` or `..`.

A path need not be valid UTF-8 in the current native parser. New portable writers should use UTF-8 so names survive cross platform transfer. The browser extractor currently rejects solid paths that are not valid UTF-8.

The path rules do not explicitly reject a leading drive style component such as `C:` in the current native implementation. Windows is not currently a published target. Portable writers must not emit drive style paths, and this gap is listed in the [threat model](../threat-model.md).

Duplicate paths are invalid. A file path is also invalid when it is a prefix of another file or directory path, because no filesystem object can be both a file and a directory.

Symlinks, hard links, device nodes, sockets, ownership, ACLs, extended attributes, resource forks, and sparse file layout are not represented. Mode contains only permission bits, not a file type.

## File payload tails

### Deduplicated file entries

When bit 2 is set, these extra fields follow the path:

| Field | Encoding | Meaning |
|---|---|---|
| canonical index | uvar | manifest index of an earlier file entry |
| original SHA-256 | 32 bytes | SHA-256 of the original file bytes |

A deduplicated entry stores no payload bytes. Its canonical index must refer to a manifest entry before it. That target must be a non deduplicated file with the same original size and CRC-32. The entry itself must represent at least 64 bytes. Chains through another deduplicated entry are invalid.

A reader must reconstruct the canonical original bytes, verify the SHA-256 in the deduplicated entry, and then reuse those bytes. CRC verification still uses the entry's own CRC-32 field.

### Filtered file entries

When bit 6 is set, these extra fields follow the path:

| Field | Encoding | Meaning |
|---|---|---|
| stored size delta | uvar | zigzag signed value of `stored size - original size` |
| metadata length | uvar | nonzero byte length |
| filter metadata | metadata length bytes | per file reversible filter metadata |

The stored size can be larger or smaller than the original size. It is computed by applying the signed delta to the original size. Overflow and negative results are invalid. The metadata uses the `PFIL` operation envelope documented in [PPR2](PPR2.md).

Unfiltered files in version 1 or version 2 have stored size equal to original size and carry no tail.

## Payload lanes and offsets

File data offsets are implicit rather than serialized.

Every non deduplicated file belongs to lane 0 unless type bit 7 is set, in which case it belongs to lane 1. While reading manifest entries in order, a reader keeps one cursor per lane. Each file's lane relative offset is the current cursor for its lane, and the cursor then advances by that file's stored size.

After all entries are read, the physical payload area is:

1. All lane 0 bytes, in lane 0 manifest order.
2. All lane 1 bytes, in lane 1 manifest order.

Therefore a lane 1 file's absolute data offset is its lane relative offset plus the total length of lane 0. Lane 0 is the compressible lane. Lane 1 is the bypass or store lane. The split exists so PPR2 can compress lane 0 and append lane 1 without a second compression pass.

Deduplicated entries contribute zero bytes to both lanes.

The sum of lane 0 and lane 1 stored sizes must equal `data size`. Every file extent must lie inside the payload area. For a filtered entry, the stored bytes are inverted before use. For an unfiltered entry, the stored bytes are the original file bytes.

## Manifest limits and validation

A reader must reject a stream when:

* It is shorter than eight bytes, the magic is unknown, the version is unsupported, or any header flag or reserved byte is nonzero.
* The entry count is greater than 1,000,000 or greater than `stream size / 8`.
* Any uvar is truncated, too long, or causes overflow.
* A path fails the path rules.
* A mode is greater than octal `0777` or a nanoseconds value is greater than 999999999.
* A directory carries file data metadata.
* A deduplication or filter tail is malformed or appears in the wrong version.
* The deduplication target is not a prior canonical file or its size or CRC-32 does not match.
* A deduplicated entry is smaller than 64 bytes.
* A per file filter record has empty metadata or an impossible stored size.
* Payload size, lane sizes, or output sizes overflow.
* The physical payload length does not exactly equal `data size`.
* Duplicate or conflicting paths exist.
* Any per file CRC-32 or deduplication SHA-256 does not match.

The parser also applies a decompression amplification guard: the sum of original file sizes must not exceed `data size * 1024 + 16 MiB`, except that near `UINT64_MAX` the limit saturates rather than overflowing. This primarily limits malicious deduplication fanout. It is not a small memory guarantee.

## Entry ordering used by current writers

The format does not require a reader to depend on manifest ordering beyond deduplication references. Current native writers produce deterministic ordering:

1. Explicit directories sorted lexicographically.
2. Files sorted by lowercase ASCII extension, reversed lowercase ASCII basename, size, then path.

Current browser creation also sorts files by extension, reversed lowercase basename, size, then path, and emits version 1 manifests. Native packing emits version 2 when it needs deduplication, per file filtering, or lane assignment; otherwise it emits version 1.

Writers should keep deterministic ordering because it improves reproducibility and compressor context. Readers must accept every valid ordering that satisfies deduplication references.

## Extraction behavior required by the reference implementation

Format parsing and filesystem extraction are separate layers. The reference extractor:

* Verifies every file CRC-32 and deduplication SHA-256 before writing any file.
* Refuses symlink destinations and symlinks inside the output path.
* Refuses to overwrite existing files.
* Creates files with exclusive creation and initially restrictive permissions.
* Restores permission bits and modification times after writing.
* Restores directory metadata after child entries.

This behavior is a security property of the implementation, not something the byte format can enforce by itself. Independent extractors should implement equivalent filesystem race protection.
