# Research repository rules

- Project01, BASS and DeepTrace selected code/configuration and technical documentation publication to this repository was approved by the user on 2026-12-08, reporting company permission. Do not repeat that authorization question for this scope. See docs/publication_scope.md.
- Business images, generated derivatives, internal weights/checkpoints, credentials, company endpoints, raw historical Runs and the unrelated Region-Decision codebase remain excluded. Public models/data must be downloaded under their own terms.
- Keep the verified generator mathematics, BASS formulas/normalization/geometry and localization losses unchanged except explicitly documented compatibility fixes. Portable entry points and configuration are separate from numeric cores.
- No internal NISP or business Detector service is bundled. Explicit numeric editing and imported SHA-bound source observations must be labeled accurately. Missing observations/models are BLOCKED/N/A, never successful mock output.
- Use public-only source-grouped splits; fit normalization on Train, select checkpoints on Validation, never tune on final unseen-generator or cross-dataset Test. Weak maps and teacher/ROI outputs are not independent pixel truth.
- Default to a configured single GPU and serial jobs. Never kill other tasks or hardcode company device UUIDs. GPU, downloads, package installs and real model inference are not implicit in validation commands.
- Every Run preserves input/config/code/weight identity, geometry, channel availability, prediction/error states and actual metrics. Exclusive outputs and explicit resume checks prevent overwriting historical results.
- Report synthetic fixture tests, CPU code execution, real model smoke and target-RTX5090 validation separately. Do not claim target hardware validation from syntax/import checks.
