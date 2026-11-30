# Security policy

pipr is pre 1.0 software and has not completed an independent security audit. The maintainer still treats parsing, extraction, encryption, and browser privacy reports as security relevant.

The threat model, explicit non goals, and known limitations are documented in [docs/threat-model.md](docs/threat-model.md).

## Supported versions

Security fixes are applied to the `main` branch and released in the newest available release. Only the newest release is treated as supported. There is currently no long term support branch or backport commitment.

Because the project is pre 1.0, upgrading may include behavior and format policy changes. Frozen archive decoding rules are described in [docs/compatibility.md](docs/compatibility.md).

## Reporting a vulnerability

Preferred: use GitHub's private vulnerability reporting flow for this repository when it is available.

If private reporting is unavailable, open a public issue titled `Security contact request` with no vulnerability details. Say only that you need a private channel and include a way to reach you. Do not include reproduction steps, proof of concept archives, passwords, file contents, screenshots of secrets, or affected user data in the public issue.

Once a private channel exists, include:

* Affected release or commit.
* Platform and build type, such as native Linux, native macOS, hosted browser extractor, or self hosted browser extractor.
* Archive type and version, such as PPR2, PSLD, or PPRX.
* What an attacker controls and what security property failed.
* Minimal reproduction steps or a minimized test archive.
* Impact and any proposed mitigation, if known.
* Whether the report is already public anywhere.

There is currently no bug bounty and no guaranteed response time. The maintainer will aim to acknowledge actionable reports within seven days, but this is an independent project rather than a staffed security response team.

## Disclosure expectations

Please give the maintainer a reasonable opportunity to investigate and prepare a fix before public disclosure. If a vulnerability is actively exploited or already public, say so in the private report so disclosure can be coordinated appropriately.

Do not access, modify, or destroy other people's data while testing. Use minimized synthetic archives where possible.

## Security relevant scope

In scope:

* Reading or altering encrypted archive contents without the password.
* Failure of PPRX authentication or acceptance of corrupted plaintext.
* Archive parser crashes, memory corruption, or inconsistent validation.
* Extraction outside the chosen output directory, overwrite of existing files, symlink following, or unsafe permission restoration.
* Accidental network transmission of archive contents or passwords by the browser extractor.
* Differences between documented format validation and actual validation that create a security issue.
* Supply chain weaknesses in pipr controlled build or release configuration.

Out of scope when already documented in the threat model:

* Weak, reused, intercepted, or disclosed passwords.
* Plaintext exposure after successful extraction.
* Malicious browser extensions, compromised operating systems, physical access, screenshots, or clipboard monitoring.
* Malicious or compromised web hosting serving altered extractor code.
* Deliberate plaintext exposure in `--plaintext-zip` output.
* Resource use proportional to a very large but valid archive, unless validation bounds are bypassed.
* General browser, compiler, operating system, dependency, or hosting provider vulnerabilities outside pipr's control.

Reports outside this list can still be useful. When in doubt, report privately rather than testing the boundary in public.
