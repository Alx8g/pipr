# Format compatibility and freeze policy

This policy governs changes to pipr's public archive formats. It exists so a recipient can keep opening old archives and so a sender can tell exactly which contract a file uses.

The frozen public baseline is:

| Format | Frozen versions | Role |
|---|---|---|
| PPR2 | 1, 2, 3 | unencrypted archive container |
| PSLD | 1, 2 | solid file and directory payload |
| PPRX | 1, 2 | encrypted archive wrapper |

The detailed byte layouts are in [formats](formats/README.md).

## Hard compatibility promises

1. A supported decoder must accept every valid archive in the frozen baseline that it previously accepted, unless a critical security vulnerability requires a documented safety exception.
2. Existing container version numbers, backend identifiers, manifest versions, KDF identifiers, cipher identifiers, operation identifiers, flags, and reserved values must never be reassigned.
3. Unknown versions, identifiers, flags, reserved bits, malformed lengths, and bytes not defined by the applicable layout must remain hard errors. Silent extension by reusing unused bits is forbidden.
4. Authentication and integrity failure must remain whole archive failure. A decoder must not present unauthenticated plaintext as a successful extraction.
5. Encrypted format changes must be atomic at the container level. A future incompatible encrypted container requires a new PPRX version, KDF identifier, cipher identifier, or some combination of those public identifiers.

## Encoder and decoder rollout

A format compatible encoder improvement is allowed when it emits bytes that every frozen decoder can already decode. Compression choices, performance, memory use, and deterministic output may change in that case.

A format incompatible change must be rolled out in this order:

1. Specify the new bytes and assign a new public version or identifier.
2. Add decoder support and hostile input tests.
3. Release decoder support before or with encoder support.
4. Enable encoder emission only after the compatibility behavior is documented.
5. Keep decoding every frozen version.

Decoders may expose newer implementation limits, such as memory caps, but must report them as resource failures rather than silently changing archive meaning.

## What may change without a version bump

These are implementation details when the emitted archive remains valid under the frozen specification:

* Which valid backend an automatic mode chooses.
* Compression ratio and speed.
* Thread count and work partitioning, when the bitstream remains valid.
* Which valid reversible transforms an encoder chooses.
* Whether a writer emits PPR2 version 1, 2, or 3 for features already present.
* Error text, progress reporting, user interface, and command line ergonomics.

The following do require a versioned format decision:

* Reinterpreting a stored field or flag.
* Changing a backend payload in a way old decoders cannot decode.
* Adding new filename or manifest metadata.
* New transform operation identifiers or new lane semantics.
* New scrypt parameters, cipher, nonce size, tag size, or authentication structure.

## Golden and compatibility testing

The native test suite contains byte exact PPR2 version 3 golden vectors, forward decode checks, re-encode checks for selected fast mode inputs, hostile filename fixtures, hostile PSLD fixtures, mutation fuzzing, and encrypted container round trips.

This is a useful baseline, not yet the complete compatibility corpus called for by the format program. Before depending on long term archival stability, the project should maintain a committed corpus covering:

* PPR2 versions 1, 2, and 3.
* PSLD versions 1 and 2.
* Every backend identifier currently accepted.
* Filtered and unfiltered single files.
* Solid archives with deduplication, store lanes, and per file filters.
* Encrypted and unencrypted archives.
* Valid boundary cases and invalid hostile cases.
* Native and browser decoder results for the same files.

Any format pull request must update the specification, tests, and this policy together. If a change cannot be tested across both native and browser decoders, it is not ready to become part of the frozen surface.

## Deprecation policy

Compression modes and user interface labels can be deprecated without changing format compatibility. Format decode support is different: frozen versions remain readable even when writers stop emitting them.

If a critical vulnerability makes decoding a frozen form unsafe, the project may refuse that form only after documenting:

* The exact affected versions and payloads.
* Why safe parsing is not possible.
* What migration path users have.
* Whether a conversion tool can preserve data.

A security exception must never silently become a general compatibility break.

## Current stability caveats

The public envelope specifications are now explicit, but complete codec payload specifications are not yet independent documents. The bitstreams accepted by released decoders remain part of the compatibility surface; independent implementers currently need to read the reference decoder source for those details.

The project is pre 1.0 and does not yet claim long term archival assurance equivalent to mature formats. The freeze policy is the mechanism for reaching that state, not proof that it has already been reached.
