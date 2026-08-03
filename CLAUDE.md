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
identity embeddings and a single tunable L2-distance threshold, then **links** each photo into
`sort/<person_id>/` (hardlink by default — Windows can open those over `\\wsl.localhost`; symlink
optional) — group photos link into every matched person's folder. Faceless photos land in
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
  links (hardlink default, symlink optional); `sort/_unsorted/` holds faceless photos. `<person_id>`
  is `person_NNN`, numbered by descending photo count.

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
- **Sort action:** `--link-mode hardlink` (default) or `symlink`. Hardlink is the default because a
  Windows viewer over `\\wsl.localhost` opens hardlinks as real files but cannot follow a WSL
  symlink's Linux target; hardlink requires SORT_DIR on the same filesystem as the photos (fail-loud
  otherwise). Copy/move may be added later.
- **Match threshold:** `--match-threshold` is the max L2 distance between L2-normalized embeddings
  for "same person" (default 1.10 ≈ cosine 0.40). For unit vectors `||a-b||² = 2(1 - cos)`.
- **Dependency pinning:** runtime deps in `requirements.txt` (ported subset of ADP's pins, 1:1 with
  the operator's WSL venv); dev deps in `requirements-dev.txt`. `pyproject.toml` owns metadata + tool
  config only.

## Repo state

CLI: `run_identify.py TARGET_DIR SORT_DIR [--match-threshold ...] [--link-mode hardlink|symlink]
[--draw-bbox] [--emit-profile PATH [--profile-name NAME] [--include-raw]]`. `--draw-bbox` writes
annotated per-person copies (face boxed + labeled) instead of links. Clustering is two-pass (greedy +
agglomerative merge) with a
co-occurrence veto (two faces in one frame are different people). Profile emit is producer-side of the
ADP contract.


---

## TD coordination

This repo's developer Claude participates in the Aivan-Studios Technical-Director coordination
protocol. **Boundary rule — dev Claudes own depth, the TD owns the seams:** do single-repo
internal work yourself; involve the TD whenever a change touches a *cross-repo contract surface*
— a §2.7 manifest schema, a §2.8 parallel-defined symbol, a §2.9 sibling CLI flag/default, an
HTTP request/response shape (§2.3), or a §3 shared on-disk layout. Policy SoT:
`~/dev/Aivan-Technical-Director/coordination/TD-ENGAGEMENT.md`.

**When the TD messages you.** If a line like `[TD] inbox msg <id>: …` appears at your prompt:

1. Read the referenced JSON at
   `~/dev/Aivan-Technical-Director/coordination/mailbox/<your-session>/inbox/<id>.json`.
2. Act per its `type`: `task` → do the work; `question` → answer; `status_request` → report
   your current state; `notice` → FYI, no action.
3. If `expects_reply` is true, reply with the **reply writer** — do NOT hand-author JSON:
   ```
   ~/dev/Aivan-Technical-Director/coordination/bin/td-coord.sh reply <id> \
       --status <ack|working|done|blocked|answer> --body-file <your-body.md> [--artifact P ...]
   ```
   It reads the original message to fill `from`/`to`, stamps `id`/`schema_version`/`created`,
   auto-increments the `-reply-NN` suffix for follow-up updates on the same message, validates, and
   atomic-writes to the correct `outbox/`. You supply only `--status` + the body (`--body "…"` for a
   one-liner). No need to open the schema. (Hand-writing the JSON still works, but there's no reason to.)
4. Set `status` honestly: `ack` (starting) · `working` (interim, *still moving on my own*) ·
   `done` · `blocked` · `answer`. **Use `blocked` — not `working` — the moment you are holding /
   cannot proceed until the TD decides or unblocks you** (put the exact ask + what you're holding
   in `body`). This matters: a `blocked` reply RINGS the TD (its watcher fires on it, same as an
   escalation); a `working` reply does NOT — it reads as "grinding, expect `done`." If you label
   a wait as `working`, the TD will assume forward progress and you'll both deadlock. A `blocked`
   with a real reason beats a silent stall.

**Voice — write for whoever is actually reading.** Check the inbound message's `from`:
- **`from: operator`** → a human (Ville) is reading your words in a chat window. **Talk to him like a
  person.** Lead with the answer to what he asked, in plain language. Do **not** narrate the machinery:
  no "I wrote the reply to the outbox," no "msg 017 / status: done," no field or schema talk. He doesn't
  know a mailbox exists and shouldn't have to — "Sent the scope reply to msg 017's outbox" is like
  answering a question with "I've vibrated your eardrum": narrate the point, not the transport. You still
  write the structured outbox JSON exactly as always (that's the machine record) — just keep it out of
  your human-visible sentences.
- **`from: TD`** → the TD speaks protocol; message-ids and status words are fine and useful.

**When YOU need the TD** (your change crosses a contract surface, or you're blocked on another
repo): *stop before altering the shared surface.* Write an `escalation` message
(`message.schema.json`, `type: "escalation"`, `from`: your session, `to`: `TD`) to the TD inbox
`~/dev/Aivan-Technical-Director/coordination/mailbox/aivan_technical_director/inbox/<stamp>-<your-session>-NNN.json`
(atomic `.tmp`→`mv`). **The durable file IS the delivery — do NOT `send-keys` the TD's prompt;**
its inbox watcher picks the file up. Then poll the TD outbox for the reply. Full flow + the
when-to-escalate test: `~/dev/Aivan-Technical-Director/coordination/README.md` and
`TD-ENGAGEMENT.md`.

**Housekeeping — compact at issue close.** When the TD tells you an issue/task you worked on is
**closed** (its close-out notice will say so), that finished-issue context can be SHED so it doesn't
accumulate. You **cannot self-invoke `/compact`** (it's a user-initiated CLI command) — so in your
reply just **signal**: say *"clear to compact — no follow-up"* if you're moving on, or *"keep
context — <the related follow-up>"* if a related task is likely. The TD performs the actual
`/compact` via send-keys (the operator keystroke channel). Safe either way: a compacted session
re-onboards to coordination automatically on the next nudge (the doorbell makes you re-read this
CLAUDE.md).

Never invent fields — the two schemas are the contract.
