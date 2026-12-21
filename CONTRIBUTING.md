# Contributing

A useful first contribution is an independent reproduction on another machine. Follow the README and report the Python and package versions, CSV checksum, number of normalized compositions and both random forest MAEs. Include the command and first error if installation or fetching fails. Omit local usernames, raw data and private paths.

## Small, testable contributions

- **Validate the download.** Fetch the original archive and mirror to different paths. Check both digests and the first differing record if the normalized files disagree. Never remove the checksum test to make the download pass.
- **Audit unusual labels.** Trace the two Cu–S labels back to source evidence. Cite measurements, conditions and structural information where available. Preserve original labels in the baseline.
- **Study sensitivity.** Preselect five split seeds, regenerate both protocols per seed and report the full range of paired differences. Include every seed and the number of matched rows.
- **Test a feature group.** Compare elemental fractions alone against the full descriptors on identical folds. Keep model settings fixed and report MAE for all and positive targets separately.

## Review checklist

Run `ruff check .`, `ruff format --check .` and `python -m pytest -q`. Without cached data the integration test skips. Offline tests use artificial labels solely for software checks. For a scientific change, describe the hypothesis, identify training-only steps, compare the same held-out rows, include a failure case and provide a command that reproduces the result. Keep data and run directories out of version control.

For a release, verify a wheel in a clean environment, run the full benchmark, review the data terms, document changes to scores and record known limitations. Track real reproduction reports and fixes through issues, reviews and release notes.
