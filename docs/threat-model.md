# pipr threat model and security notes

This document describes what pipr is designed to protect, what it does not protect, and the limitations that are currently known. It is a security engineering document, not a certification or audit result.

pipr's security boundary is intentionally small: a sender creates a compressed archive locally, optionally encrypts it into PPRX, and a recipient extracts it locally. Unencrypted PPR2 is an integrity checked container, not an authenticated or confidential container.

## Assets

The assets are:

* File contents.
* Filenames, directory structure, permissions, and timestamps when encrypted.
* Passwords and derived keys.
* The integrity of extracted output.
* The availability and stability of the recipient's machine while parsing untrusted archives.
* The integrity of the extractor program itself.

## Adversaries and attack scenarios

pipr considers these adversaries:

1. A network observer or storage provider who can read, copy, or modify an archive but does not know the password.
2. A sender who gives the recipient a malformed or hostile archive.
3. A sender who knows the archive password and attempts recipient exploitation through malformed plaintext structure.
4. A web host, content delivery network, browser extension, or script supply chain attacker who can alter browser extractor code.
5. A local observer who can inspect memory, swap, crash dumps, temporary files, or process state.
6. A filesystem attacker who can create symlinks or race extraction in a shared output directory.

pipr does not defend against every one of these equally. The sections below state the actual boundary.

## Security goals

### Confidentiality

PPRX is intended to hide archive contents and metadata from a passive observer who does not know the password. It uses scrypt and AES-256-GCM as described in the [PPRX specification](formats/PPRX.md).

PPR2 without PPRX provides no confidentiality.

### Integrity and corruption detection

PPRX version 2 authenticates every 2 MiB plaintext chunk using AES-GCM. Header parameters, chunk index, chunk length, and final chunk status are additional authenticated data. Legacy PPRX version 1 authenticates the complete plaintext in one AEAD message. A recipient should either receive the complete original plaintext or receive an error.

PPR2 detects accidental corruption using CRC-32 and SHA-256. Because those values are unauthenticated, an attacker who can alter a PPR2 archive can alter the payload and recompute both values. Unencrypted archives therefore need a trusted transport or an external authenticity mechanism.

### Safe rejection of malformed input

Archive parsers are expected to validate lengths, versions, reserved bits, checksums, output sizes, manifest consistency, and path shape before use. Invalid input must fail closed. Extraction verifies payload checksums before writing files.

### Extraction path safety

The native extractor is designed to reject absolute paths, parent traversal, empty components, backslash separators, duplicate and conflicting paths, symlink destinations, symlinked output ancestors, and overwrite attempts. It uses exclusive file creation and restrictive initial permissions.

The browser extractor applies the same style of archive path validation before exposing entries in the user interface.

### Local processing in the browser

The browser extractor runs parsing, decryption, decompression, creation, and encryption locally in JavaScript and WebAssembly. It does not intentionally upload archive data or passwords. Its content security policy restricts network connections and object embedding.

## Trust boundaries

### Password entry and key material

A password crosses from the user interface or terminal into process memory, then into scrypt. The derived key exists in memory during encryption or decryption. Plaintext exists in memory as one contiguous archive or payload in current implementations.

Correct secrecy depends on the endpoint. Malware, a compromised browser, a hostile extension, memory inspection, swap capture, or physical access can defeat file encryption.

### Browser code supply chain

Using the hosted browser extractor means trusting the hosting provider, DNS, TLS certificate ecosystem, deploy pipeline, browser, device, and every script actually served. The page's CSP reduces accidental network exfiltration and third party execution, but it cannot stop a compromised host from serving different JavaScript.

Self hosting reduces dependence on the upstream host. It does not remove browser or endpoint trust. The strongest local assurance is running code you built and verified yourself.

### Native binary supply chain

Native binaries depend on the build machine, compiler, dependencies, GitHub Actions, release hosting, and user verification. Release checksums help detect accidental corruption and some substitution after publication, but unsigned checksums beside binaries do not prove origin by themselves.

### Output filesystem

Extraction writes attacker controlled names and bytes into a chosen output directory. Path validation and no overwrite rules reduce risk. They cannot make extraction safe inside a directory controlled by another active attacker or into sensitive locations such as startup directories or shell configuration paths.

Recipients should extract untrusted archives into a new empty directory.

## Explicit non goals

pipr currently does not provide:

* Sender authentication, digital signatures, or proof of who created an archive.
* Forward secrecy, post compromise security, key rotation, revocation, or multi recipient keys.
* Deniability properties.
* Padding that hides plaintext length or compressibility.
* Protection of extracted plaintext after successful extraction.
* Protection from weak, reused, intercepted, or socially engineered passwords.
* Password strength scoring or secure password exchange.
* Streaming authenticated decryption with incremental release semantics.
* A sandbox around decompression, decryption, or extraction.
* Side channel resistance guarantees across cache, timing, power, memory allocation, compression length, or filesystem behavior.
* Protection against malicious browser extensions, compromised operating systems, screenshots, clipboard monitoring, or physical access.
* Automatic secure deletion of extracted files, original archives, browser memory, swap, crash dumps, or shell history.

## Known implementation limitations

These are current facts. They must not be read as theoretical possibilities only.

### No independent security audit

The format and implementation have not had a completed independent cryptography or memory safety audit. Do not describe pipr as audited, formally verified, or security grade. Internal tests and review are not substitutes for third party review.

### Handwritten portable cryptography

On Linux and other non Apple native platforms, the release build uses handwritten portable scrypt and AES-256-GCM implementations in this repository. The browser uses WebCrypto for AES-GCM plus WebAssembly scrypt. Apple platforms use platform cryptography for AES-GCM where wired.

The portable AES implementation uses data dependent S-box table lookups. It therefore does not provide a constant time guarantee against cache or timing side channels on the local machine. Tag comparison is written as constant time equality, but the cipher core is not constant time.

### Browser and memory resource limits

Encryption and browser archive construction are streaming for current PPRX version 2 archives. scrypt uses about 128 MiB for one derivation. Browser archive construction reads, compresses, and encrypts large input in blocks without assembling the complete inner archive in JavaScript. Browser extraction of streamed fast archives decrypts and decompresses bounded blocks and assembles download output as a chunked Blob. Browser creation limits input to 1 GiB and 4096 files, encrypted or unencrypted. Browser streaming extraction limits file payload data to 1 GiB with a bounded allowance for manifest and container overhead.

Archive forms outside that streaming fast path use the memory resident browser decoder. That decoder rejects archives, raw payloads, filtered payloads, or solid outputs above 256 MiB, and rejects solid archives above 8192 entries. These limits are enforced before deliberate large allocations where the format exposes the sizes. Compressed data can still require substantial CPU before authentication and integrity checks complete. WebAssembly memory is configured up to 1 GiB.

Very large valid archives can consume substantial CPU, memory, or disk. Malformed archive geometry is validated, but resource exhaustion is still possible within those limits. Use operating system resource limits for high risk batch extraction.

### Incomplete secret erasure

The scrypt implementation wipes some temporary buffers. That is not a whole system secret erasure guarantee.

The native password input path can retain copies in terminal or C library buffers outside pipr's control. Browser password entry is converted into mutable bytes and transferred to the worker where practical, and those byte buffers are wiped after use. JavaScript strings are immutable and garbage collected, so browsers cannot guarantee erasure of typed passwords or WebCrypto `CryptoKey` material. WASM memory, swap, crash dumps, and allocator reuse may retain plaintext or keys. Encryption does not erase existing plaintext files.

### Compression length leakage

Compression occurs before encryption. The resulting ciphertext length can reveal information about plaintext compressibility and approximate size. Filenames and metadata are encrypted, but length is not padded and timing is not hidden.

### Password based integrity is not sender identity

AES-GCM proves that ciphertext is intact for someone holding the correct key. Since the key derives from a shared password, it does not prove which password holder created or modified the archive. Anyone with the password can produce an equally valid archive.

### ZIP transcoding exposes metadata

The `--plaintext-zip` conversion path exists to make unencrypted ZIP files. ZIP output intentionally exposes names and archive metadata. Conversion also processes plaintext on the local machine. Do not treat ZIP output as encrypted merely because the input was PPRX.

### Cross platform path validation

PPR2 stored names and PSLD member paths reject absolute paths, parent traversal, empty components, NUL, ASCII control bytes, DEL, invalid UTF-8, backslash separators, drive style components such as `C:` or nested `C:`, Windows trailing dots or spaces, Windows punctuation that is invalid in filenames, and Windows reserved device names. Solid manifests also reject paths that differ only by ASCII letter case. They reject a file path that blocks a descendant path even when the spelling differs only by ASCII letter case. These checks apply in native C++ and browser validation on every platform. The native Windows executable also opens files through wide character paths, uses binary standard streams, and refuses symlink or junction reparse points when reading and writing archive data. Windows ZIP transcoding is not yet supported.

### Parser duplication

PPR2, PSLD, and backend validation exist in both C++ and browser JavaScript/WebAssembly paths. The implementations are tested against shared behavior, but duplicated parsers can drift. A difference can become a security or interoperability issue even when each parser is internally consistent.

### Release provenance

Release artifacts include SHA-256 checksums. They are not yet accompanied by a project controlled signing key, reproducible build proof, or complete software bill of materials. Consumers who need stronger provenance should build from reviewed source and compare behavior with the test suite.

### Browser hosting caveats

The hosted extractor does not intentionally receive file contents or passwords. A hosting provider can still see ordinary service metadata such as asset requests, IP addresses, and timing. A service worker can cache extractor assets for offline use. Clearing site data or updating the service worker is part of controlling a self hosted deployment.

## Guidance for users

* Use a long unique password and send it through a separate trusted channel.
* Prefer encrypted archives whenever content or metadata is sensitive.
* Treat unencrypted PPR2 as packaging only, not authenticity.
* Extract unfamiliar archives into a new empty directory.
* Do not extract into home directories, startup folders, web roots, or directories containing important files.
* Keep the original encrypted archive until extracted data is verified.
* For higher assurance, self host or locally build the extractor rather than relying on a hosted page.
* Do not paste passwords into untrusted terminals, chat systems, shell command lines, or shared notes.
* Use operating system memory, CPU, disk, and execution limits when batch processing hostile archives.

## Guidance for integrators

* Treat every archive as hostile input even when the sender is trusted.
* Never emit plaintext from a PPRX chunk whose tag verification fails, and never emit partial plaintext after any later chunk failure.
* Validate again at filesystem use time; archive format validation is not a filesystem race defense.
* Use restrictive initial file permissions and do not follow symlinks.
* Keep password entry, key storage, plaintext caching, and logging separated. Never log passwords, keys, plaintext, or full archive contents.
* Do not expose browser extraction as a server side upload API. The privacy model depends on local processing.
* Pin dependencies and independently verify release artifacts where your threat model requires it.

## Reporting

See [SECURITY.md](../SECURITY.md) for vulnerability reporting and supported version policy.
