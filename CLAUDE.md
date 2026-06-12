# Aivan-Identify

This repo is type **CLI-based sibling** per `~/dev/Aivan-Studios_ADR.md`. `[Universal]` sections of
the standard apply. `[App]` sections do NOT apply (no HTTP surface, no frontend, no job substrate,
no REST contract). `[Boundary]` sections are not active today: Aivan-Identify is **self-contained**
and does not invoke or get invoked by another repo at runtime (it *ports* code from
`Aivan-Dataset-Prepper` rather than importing it — see "Relationship to ADP" below).

## What it does

Sorts a `target` folder of photos by *who is in them*. For each photo it detects every face,
computes an L2-normalized ArcFace (InsightFace antelopev2) identity embedding, and estimates head
pose (6DRepNet yaw/pitch) to bin the embedding. It clusters faces into people using per-pose-bin
identity embeddings and a single tunable L2-distance threshold, then **symlinks** each photo into
`sort/<person_id>/` — group photos link into every matched person's folder. Faceless photos land in
`sort/_unsorted/`. CLI-only today; a front end may come later.

## Operating envelope (§6)

- **Concurrency:** single concurrent run per host.
- **Host:** single host (the operator's workstation).
- **Tenancy:** single operator, internal-only.
- **OS / runtime:** WSL2 (Ubuntu) on Windows. Python 3.12.
- **Hard dependencies:** NVIDIA GPU + CUDA (InsightFace `CUDAExecutionProvider`, 6DRepNet/torch).
  On first run, InsightFace (antelopev2) and SixDRepNet may download model weights (network needed
  once, then cached in `~/.insightface` and torch's hub cache).
- **Network:** local-only after first-run weight download. No external sockets opened at runtime.

## What binds this repo

- **§0 Maintainability bar** — P1 SoT (silent-drift), P2 no-silent-failures, the carve-outs, the
  disqualifications.
- **§1 Code organization** — no mechanical porting from `Aivan-Dataset-Prepper`; port-time
  disposition tables required in commit bodies (`modules/face_id.py`, `modules/pose_estimate.py`
  are ports). Layered entry-point structure: thin `run_identify.py` → in-script runner →
  per-concern modules.
- **§3 Filesystem layout** — this CLAUDE.md is SoT for the output shape: `sort/<person_id>/` holds
  symlinks; `sort/_unsorted/` holds faceless photos. `<person_id>` is `person_NNN`, numbered by
  descending photo count.

## What does NOT bind this repo

- §2 (backend/substrate/REST), §4 (frontend), §5.1–5.2 (App pytest/vitest hierarchies).
- §2.7–2.9 / §5.3–5.4 `[Boundary]` rules are dormant: Aivan-Identify is self-contained. If it ever
  invokes ADP as a subprocess (or vice versa), those sections activate and this file is amended.

## Relationship to ADP (§0 P1 drift note)

The head-pose **bin vocabulary** (9 yaw × 7 pitch labels) and the InsightFace embedder config now
exist in both ADP and here — an accepted parallel-definition, because the operator chose
independence (own `.venv`, no runtime ADP dependency). Mitigation: `tests/test_drift.py` imports
ADP's `modules/face/pose_estimate.py` via the `AIVAN_DP_REPO` env var and asserts bin parity,
skipping cleanly when the var is unset. If the bins drift, that test fails loudly when both repos
are present.

## Concrete implementation choices

- **Lint:** Ruff with `E`, `F`, `BLE`, `B` at error level (config in `pyproject.toml`). Bare
  `except` / `except Exception:` are forbidden in committed code (§0 P2).
- **Test runner:** pytest (config in `pyproject.toml`).
- **Sort action:** symlink only (`--link-mode symlink`). Copy/move may be added later.
- **Match threshold:** `--match-threshold` is the max L2 distance between L2-normalized embeddings
  for "same person" (default 1.10 ≈ cosine 0.40). For unit vectors `||a-b||² = 2(1 - cos)`.
- **Dependency pinning:** runtime deps in `requirements.txt` (ported subset of ADP's pins, 1:1 with
  the operator's WSL venv); dev deps in `requirements-dev.txt`. `pyproject.toml` owns metadata + tool
  config only.

## Repo state

Initial build. CLI MVP: `run_identify.py TARGET_DIR SORT_DIR [--match-threshold ...]`.
