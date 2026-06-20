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
`sort/_unsorted/`. It can also **emit a reusable identity profile** (`--emit-profile`) — a JSON
roster of per-pose-bin centroids that Aivan-Dataset-Prepper consumes to find that person in video
(see "Identity-profile emit" below). CLI-only today; a front end may come later.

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
- §2.7–2.9 / §5.3–5.4 `[Boundary]` rules are dormant: Aivan-Identify is self-contained. The
  identity-profile emit is a **uni-directional file handoff** (we write JSON, ADP reads it) — not a
  runtime invocation — so the subprocess `[Boundary]` rules stay dormant. If either repo ever invokes
  the other as a subprocess, those sections activate and this file is amended.

## Identity-profile emit (ADP contract)

Aivan-Identify is the **producer and schema owner** of the per-person *identity profile*: a JSON
roster of per-pose-bin L2-normalized ArcFace centroids (`modules/identity_profile.py`, schema v1).
ADP **consumes** profiles (`run_identify_clips.py --match-profile`) to extract a known person's clips
from video; the brief is `Aivan-Dataset-Prepper/docs/coordination/identity-profile-emit.md`. The
contract is uni-directional and file-based: we write, ADP reads + fail-loud validates the header
(`embedder`/`embedding_dim`/`normalization`/`pose_vocab`/`schema_version`). We are **write-only** (no
reader here).

**Parity is guarded by a golden fixture**, not an import: `tests/fixtures/identity_profile_v1.json`
is byte-identical to ADP's copy, and `tests/test_identity_profile.py` asserts our serializer
reproduces it exactly. If either repo's serializer drifts, the fixture test fails on both sides.

## Relationship to ADP (§0 P1 drift note)

Several definitions are now **parallel-defined** in both ADP and here — accepted, because the operator
chose independence (own `.venv`, no runtime ADP dependency), each guarded so drift fails loudly:

- The head-pose **bin vocabulary** (9 yaw × 7 pitch labels) and the InsightFace embedder config.
  Mitigation: `tests/test_drift.py` imports ADP's `modules/face/pose_estimate.py` via the
  `AIVAN_DP_REPO` env var and asserts bin parity, skipping cleanly when the var is unset.
- The **identity-profile schema** + serializer (`modules/identity_profile.py`'s `PersonProfile` /
  `write_profiles`, mirroring ADP's `modules/identity/profile.py`) and the **atomic-write** helper
  (`modules/atomic_write.py`, mirroring ADP's). Mitigation: the byte-identical golden fixture above —
  our `write_profiles` must keep reproducing it (same key order, `n = raw count or 1`, indent-2 JSON).

If any of these drift, the corresponding test fails loudly when both repos are present.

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

CLI: `run_identify.py TARGET_DIR SORT_DIR [--match-threshold ...] [--emit-profile PATH
[--profile-name NAME] [--include-raw]]`. Clustering is two-pass (greedy + agglomerative merge) with a
co-occurrence veto (two faces in one frame are different people). Profile emit is producer-side of the
ADP contract.
