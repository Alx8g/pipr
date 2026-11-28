# pipr project notes

## User preferences

- Avoid em dashes and hyphens in user-facing prose whenever possible. Use plain sentences, slashes, or reworded compounds instead.
- Keep the app visually minimal. Do not add explanatory narration or extra chrome without explicit approval.

## Verification

- Main package build: `make dmg`
- Important artifacts: `pipr`, `build/pipr.app`, `build/pipr-mvp.dmg`
- Stable test baseline before current prototype work: commit `c5a4bf3`, integration suite `246/246` passing.
