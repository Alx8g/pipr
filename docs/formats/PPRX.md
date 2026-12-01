# PPRX encrypted container

PPRX is the encrypted wrapper for pipr archives. It encrypts a complete PPR2 archive, including filenames, sizes, timestamps, manifest data, compression metadata, and payload bytes. The plaintext length remains visible through the container length, subject to compression effects.

Version 2 is the current writer format. It uses independent 2 MiB AES GCM chunks. Version 1 is a legacy one shot format that readers must continue to accept.

A file with the `.pipr` extension is a PPRX file when it starts with ASCII `PPRX`; otherwise it is normally a PPR2 file. The outer file extension does not change.

## Layout

The fixed header is 48 bytes. Unlike PPR2, its one multibyte integer field is big endian.

| Offset | Size | Field | Required value or meaning |
|---:|---:|---|---|
| 0 | 4 | magic | ASCII `PPRX` |
| 4 | 1 | version | 1 or 2 |
| 5 | 1 | KDF identifier | 1, scrypt |
| 6 | 1 | cipher identifier | 1, AES-256-GCM |
| 7 | 1 | chunk size | zero for version 1, 21 for version 2, meaning 2 MiB chunks |
| 8 | 1 | scrypt `log2(N)` | 17 |
| 9 | 1 | scrypt `r` | 8 |
| 10 | 1 | scrypt `p` | 1 |
| 11 | 1 | reserved | zero |
| 12 | 16 | salt | random salt |
| 28 | 12 | nonce | random AES-GCM nonce |
| 40 | 8 | plaintext length | big endian unsigned length of the inner PPR2 archive |

The bytes after the header depend on the version. Version 1 uses one ciphertext and one tag. Version 2 uses independently tagged chunks in index order. Both versions encode enough length information for readers to require one exact physical size. Any other size is invalid.

## Key derivation and encryption

The password is an opaque byte string. Browser implementations encode the entered text as UTF-8 before key derivation. Native command line implementations use the bytes supplied by their password input path. Unicode normalization is not applied by the format.

Derive a 32 byte key as:

```text
key = scrypt(password, salt, N = 2^17, r = 8, p = 1, output length = 32)
```

The scrypt memory requirement is about 128 MiB per derivation. This cost is deliberate password guessing resistance, not a proof that a weak password is safe.

## Version 2 chunk construction

Version 2 encrypts the plaintext archive in chunks of exactly 2 MiB, except that the final chunk may be shorter. An empty plaintext still has one final empty chunk. For chunk index `i`, the nonce is the 12 byte base nonce with the final eight bytes XORed with the unsigned big endian chunk index. The first four nonce bytes are unchanged.

Every chunk uses 80 bytes of additional data: the 48 byte header, ASCII `PPRX2CHK`, the chunk index as unsigned big endian u64, the chunk plaintext length as unsigned big endian u64, and a u32 flag word in which bit zero is set only on the final chunk. The remaining four bytes are zero. Each chunk has its own 16 byte tag and chunks appear in index order. The total file size is therefore `48 + plaintext size + 16 * chunk count`.

This binds every chunk to the header, position, length, and final chunk status. Reordered, duplicated, inserted, removed, or truncated chunks fail authentication. Readers must not release plaintext after a chunk failure.

## Version 1 legacy construction

Version 1 byte 7 is zero. It encrypts the complete inner archive as one AES GCM message. The 48 byte header is the complete additional data, the base nonce is used directly, and one tag follows the ciphertext. New writers must not emit version 1, but readers must continue to accept it.

Encrypt the complete PPR2 archive with AES-256-GCM:

* Key: the 32 byte scrypt output.
* Nonce: the 12 byte nonce at header offset 28.
* Additional authenticated data: all 48 header bytes exactly as stored.
* Tag length: 128 bits, serialized as 16 bytes after the ciphertext.

Because the header is authenticated, changing the version, parameters, salt, nonce, or plaintext length is detected as authentication failure. Changing ciphertext or the tag is also detected.

Encoders must generate salt and nonce with a cryptographically secure random number generator. Each encryption gets fresh values. The format does not provide password verification metadata outside the AEAD tag.

## Decryption rules

A decoder must:

1. Require at least 64 bytes and the `PPRX` magic.
2. Require every fixed parameter byte to match the table above.
3. Require the plaintext length to fit available implementation limits and the encoded chunk count to match the physical size exactly.
4. Require a nonempty password.
5. Derive the key with the serialized scrypt parameters.
6. Version 1: authenticate and decrypt in one AEAD operation using the full header as additional data. Version 2: authenticate and decrypt each chunk with its derived nonce and full chunk additional data.
7. Treat authentication failure as failure of the whole archive and erase or discard any plaintext buffer.
8. Parse the plaintext as a complete PPR2 archive only after authentication succeeds.

Current readers support only the exact parameter set in the table. Unknown versions, KDFs, ciphers, parameter values, or reserved bytes are hard errors.

## Security properties and limits

PPRX provides confidentiality and integrity only up to the strength of the password, correct implementation, platform randomness, and endpoint security. It does not provide sender identity, signatures, forward secrecy, key rotation, multi recipient keys, or protection after plaintext is extracted.

The ciphertext length is public. Because compression happens before encryption, total length can also reveal information about plaintext compressibility. Filenames and metadata are hidden, but length and timing side channels are not.

Version 2 supports streaming encryption and chunkwise decryption with bounded plaintext chunk buffers. Some implementations still stage the authenticated inner archive before decompression. They must wipe or discard staged plaintext after any authentication or decode failure. Version 1 remains memory resident because its single tag covers the complete plaintext.

Further implementation limitations, including unaudited portable cryptography and incomplete key erasure guarantees, are documented in the [threat model](../threat-model.md).
