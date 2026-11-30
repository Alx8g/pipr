# pipr project notes

## User preferences

- Avoid em dashes and hyphens in user-facing prose whenever possible. Use plain sentences, slashes, or reworded compounds instead.
- Keep the app visually minimal. Do not add explanatory narration or extra chrome without explicit approval.

## Verification

- Main package build: `make dmg`
- Native verification: `make test` and `make test-aesgcm`
- Web verification: `make test-web` when Node and Emscripten are available
- Important artifacts: `pipr`, `build/pipr.app`, `build/pipr-macos-arm64.dmg`
- Stable test baseline before current prototype work: commit `c5a4bf3`, integration suite `246/246` passing.
- Product decision: preserve compression speed even when the DMG is slightly above 1 MB. Do not use globally slower size optimization merely to cross that threshold.
- Product decision: keep progress inside the existing squircle. Do not add menu bar or Dock progress chrome.
- Product decision: integrate Finder Services for compression and extraction.
- Product decision: integrate metadata-only Quick Look previews.
- Product decision: do not add archive preview or selective extraction to the main app; keep extraction simple.
- Product decision: encrypted pipr archives are a core feature. Prefer encrypted filenames and metadata where practical.
- Product decision: no paid Apple Developer account is currently available. Near term prototypes must not depend on Developer ID signing or notarization.
- Product decision: skip the recipient website for now.
- Product decision: prototype native sharing, recipient note copying, and an extraction focused interface.
- Product decision: pursue web compatible normal archives plus browser rescue extraction. Smallest may remain native experimental compression.
- Product decision: implement true archive snapshot transcoding rather than recompressing mutable original inputs.
- Product decision: use the MIT license for the format and decoder.
