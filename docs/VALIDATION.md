# Validation of the original V2 and sanitized release

## Original V2 evidence (19 December 2026)

- Python 3.12.16 on Linux; Chromium 143 browser interaction test; seven original application routes loaded, seventeen automated app tests passed, and 29 authored fictional fixtures gave individual/bulk status and warning parity. Three real browser-generated PDF exports were inspected. Earlier user-run Windows smoke testing was a different release.
- The frozen research model and original data were not changed; all 3,146 saved held-out labels reappeared, with zero matching cleaned-description groups across partitions.
- Original static figures and prior genuine V2 screenshots retained, re-encoded without image metadata. The selected images show the original homepage (identifying footer cropped), empty screening form, a fictional example explanation, original held-out evaluation and original exploration. They are not screenshots of the current sanitized UI and do not show original held-out records.

## Fresh isolated tests of this sanitized original-release candidate (27 December 2026 PKT)

The test copy was isolated and supplied with the four exact authorized private input files using the new restore helper; those files are not included in the deliverable.

| Check | Actual result |
|---|---|
| Install original pinned versions / pip check, Python 3.12.16 Linux virtual environment | PASS; all original versions matched |
| Missing authorized input gate in clean source tree | PASS; exits with status 3 and lists the four withheld files rather than substituting a model |
| Restore helper | PASS; verified full original archive and four member digests, wrote four missing files, second run wrote zero |
| Check/prediction preflight | PASS; sample A no flag −0.698072, sample B flagged +0.744391 |
| Frozen model replay | PASS; 3,146/3,146 exact saved-label matches, zero identical cleaned-description overlap, max absolute score drift 2.22e−16, same metrics and confusion matrix |
| Streamlit AppTest | PASS; 7/7 original routes, built-in fictional screening and session-history check, mapped two-row fictional CSV parsed and scored |
| Original launcher via `--no-browser` | PASS; localhost home HTTP 200 and health HTTP 200 (`ok`), then controlled shutdown |
| Sanitized original notebook (Mode A) | PASS; 15/15 code cells executed using in-process Python 3.12 IPython and pinned V2 requirements, 0 errors, no retraining; captured outputs not saved |
| Notebook separate TCP kernel | BLOCKED by sandbox's network-interface permission, before kernel ready; in-process notebook cell execution above succeeded. This was not a hosted Colab run |
| Python/notebook syntax | PASS; all Python and notebook code cells compile |
| Privacy | PASS for reviewed contents and metadata; names, IDs, instructor and university references absent, original outputs removed, no corpus/row membership/row scores/model binary shipped; reviewed images have no metadata. Sharing-rights verification is separate |
| Native Windows | Not freshly tested; original batch scripts inspected and retained, earlier Windows smoke-check and original V2 Linux test remain distinct |

Fresh machine-readable sanitized evidence:
- [Exact frozen replay](../evidence/sanitized-frozen-parity.json)
- [Seven routes and screening/bulk checks](../evidence/sanitized-apptest-validation.json)
- [Local launcher](../evidence/sanitized-launcher-validation.json)
- [Sanitized notebook checks](../evidence/sanitized-notebook-validation.json)

To repeat the scoped route test using your own authorized exact local input files and pinned environment: `python tests/test_original_routes.py`. Install optional notebook tools with `python -m pip install -r requirements-notebook.txt`; select the same Python 3.12 environment in a notebook editor. Do not run the original app against unfamiliar serialized weights.

The project owner separately confirmed team and academic portfolio-sharing permission; these privacy and runtime checks do not independently establish dataset or model redistribution rights, accessibility compliance, other operating systems or current fraud-detection performance. No new training, real-employer decision, payment or public deployment occurred.
