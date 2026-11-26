# pipr p171 release candidate notes

`p171-release` is a byte-preserving grand-v15 release candidate.  It adds the validated exact-speed implementation, opt-in PIPRPARC parallel chunked containers, PARCAND encode scheduling, and the exact lazy sparse OSDB histogram representation.  Canonical v15 compressed bytes, registry bytes, lane geometry, and decode behavior are preserved; see `RELEASE_CANDIDATE_RESULTS.md` for measurements and validation.

Canonical streams remain self-describing grand-v15 (`byte16=0xbb`, `byte17=0xf7`, `byte18=0x3f`).  `--parallel`/PIPRPARC is opt-in and writes a distinct outer format; ordinary canonical single-stream operation is unchanged.
