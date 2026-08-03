#!/usr/bin/env python3
"""Aivan-Identify — sort photos by who is in them.

Entry point (thin shim per §1 layered structure): parse args, load models once,
run the per-photo pipeline, cluster, symlink into per-person folders, summarize.

    python run_identify.py TARGET_DIR SORT_DIR [--match-threshold 1.10]

For each photo: detect every face + its ArcFace identity embedding (InsightFace
antelopev2), estimate head pose (6DRepNet) to bin the embedding, then cluster
faces into people by an L2-distance threshold over the L2-normalized embeddings.
Each photo is symlinked into SORT_DIR/<person_id>/ for every person it contains;
faceless photos go to SORT_DIR/_unsorted/.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

import cv2

# Resolve `modules.*` imports regardless of CWD (defensive — the script dir is
# normally already on sys.path[0]).
_REPO_ROOT = Path(__file__).resolve().parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from modules.face_id import detect_and_embed_all, make_face_id_embedder  # noqa: E402
from modules.pose_estimate import (  # noqa: E402
    PITCH_UNKNOWN,
    YAW_UNKNOWN,
    make_head_pose_model,
    predict_head_pose,
)
from modules.identity_profile import (  # noqa: E402
    build_person_profiles,
    write_profiles,
)
from modules.overlay import draw_people  # noqa: E402
from modules.profiler import FaceObservation, cluster_observations  # noqa: E402
from modules.scan import scan_images  # noqa: E402
from modules.sorter import link_people, link_unsorted  # noqa: E402

_DEFAULT_MATCH_THRESHOLD = 1.10  # ≈ cosine 0.40 for unit vectors
_DEFAULT_PAD_FRAC = 0.40  # matches ADP's FACE_POSE_PAD_FRAC_ROI


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Sort photos into per-person folders by face identity.",
    )
    ap.add_argument("target_dir", type=Path, help="Folder of photos to sort.")
    ap.add_argument(
        "sort_dir",
        type=Path,
        help="Output folder; per-person subdirs are created here.",
    )
    ap.add_argument(
        "--match-threshold",
        type=float,
        default=_DEFAULT_MATCH_THRESHOLD,
        help=(
            "Max L2 distance between L2-normalized embeddings for 'same person' "
            f"(default {_DEFAULT_MATCH_THRESHOLD} ≈ cosine 0.40; lower = "
            "stricter). For unit vectors ||a-b||^2 = 2(1 - cos)."
        ),
    )
    ap.add_argument(
        "--pad-frac",
        type=float,
        default=_DEFAULT_PAD_FRAC,
        help=(
            "Bbox-centered square padding for the head-pose crop "
            f"(default {_DEFAULT_PAD_FRAC})."
        ),
    )
    ap.add_argument(
        "--min-face-px",
        type=int,
        default=0,
        help=(
            "Ignore faces whose bbox long side is below this many pixels "
            "(default 0 = keep all)."
        ),
    )
    ap.add_argument(
        "--link-mode",
        choices=("hardlink", "symlink"),
        default="hardlink",
        help=(
            "How to place photos into the sort folder (default hardlink). "
            "hardlink: real-file directory entries Windows can open over "
            "\\\\wsl.localhost (needs SORT_DIR on the same filesystem as the "
            "photos). symlink: cross-filesystem, but a Windows viewer cannot "
            "follow the Linux target."
        ),
    )
    ap.add_argument(
        "--draw-bbox",
        action="store_true",
        help=(
            "Instead of linking the original photo, write an annotated COPY into "
            "each person's folder with that person's face boxed and labeled "
            "person_NNN (a group photo gets a per-person box in each folder). "
            "Slower and writes full-size copies; faceless photos still link to "
            "_unsorted/."
        ),
    )
    ap.add_argument(
        "--emit-profile",
        type=Path,
        default=None,
        metavar="PATH",
        help=(
            "Also write a reusable identity-profile roster (JSON) to PATH for "
            "Aivan-Dataset-Prepper to match against. With --profile-name, emits "
            "just the dominant person under that name; otherwise every clustered "
            "person as person_NNN."
        ),
    )
    ap.add_argument(
        "--profile-name",
        default=None,
        metavar="NAME",
        help=(
            "Name for the emitted profile when the input is one person's photos: "
            "the most-photographed identity is written as NAME (others dropped). "
            "Only meaningful with --emit-profile."
        ),
    )
    ap.add_argument(
        "--include-raw",
        action="store_true",
        help=(
            "In the emitted profile, include each pose bin's raw embedding "
            "distribution (larger file), not just its centroid. "
            "Only meaningful with --emit-profile."
        ),
    )
    return ap


def main() -> None:
    args = _build_parser().parse_args()

    # Scan first so a bad target path fails before the (slow) model load.
    images = scan_images(args.target_dir)
    if not images:
        print(f"No images found under {args.target_dir}", file=sys.stderr)
        raise SystemExit(1)
    print(f"[scan] {len(images)} image(s) under {args.target_dir}", file=sys.stderr)

    # Eager, fail-fast model load (§0 P1 heavy-resource discipline): provider /
    # weight problems crash here, before any photo is touched.
    print("[load] face_id_embedder (InsightFace antelopev2)…", file=sys.stderr)
    embedder = make_face_id_embedder()
    print("[load] head_pose (6DRepNet)…", file=sys.stderr)
    pose_model = make_head_pose_model()

    observations: List[FaceObservation] = []
    faceless: List[Path] = []  # decoded but no usable face → _unsorted
    decode_failures: List[Path] = []  # could not decode → reported, not linked
    n_faces = 0
    n_filtered = 0
    n_pose_fail = 0

    n_total = len(images)
    for idx, photo in enumerate(images, start=1):
        if idx % 100 == 0 or idx == n_total:
            print(f"[progress] {idx}/{n_total} photos…", file=sys.stderr)
        img = cv2.imread(str(photo), cv2.IMREAD_COLOR)
        if img is None:
            decode_failures.append(photo)
            continue

        faces = detect_and_embed_all(embedder, img)
        kept = 0
        for face in faces:
            x0, y0, x1, y1 = face.bbox_xyxy
            if args.min_face_px > 0 and max(x1 - x0, y1 - y0) < args.min_face_px:
                n_filtered += 1
                continue

            try:
                pose = predict_head_pose(
                    pose_model, img, bbox_xyxy=face.bbox_xyxy, pad_frac=args.pad_frac,
                )
                pose_bin = (pose["yaw_label"], pose["pitch_label"])
            except ValueError as e:
                # Per-face degenerate crop must not kill the run; surface it
                # (§0 P2) and bin as unknown so the valid embedding still clusters.
                print(f"[warn] pose failed for {photo} face {face.bbox_xyxy}: {e}",
                      file=sys.stderr)
                pose_bin = (YAW_UNKNOWN, PITCH_UNKNOWN)
                n_pose_fail += 1

            observations.append(
                FaceObservation(
                    photo_path=photo,
                    bbox_xyxy=face.bbox_xyxy,
                    embedding=face.embedding,
                    pose_bin=pose_bin,
                )
            )
            n_faces += 1
            kept += 1

        if kept == 0:
            faceless.append(photo)

    people = cluster_observations(observations, args.match_threshold)

    draw_failures: List[Path] = []
    if args.draw_bbox:
        n_linked, draw_failures = draw_people(people, observations, args.sort_dir)
    else:
        n_linked = link_people(people, args.sort_dir, link_mode=args.link_mode)
    n_unsorted = link_unsorted(faceless, args.sort_dir, link_mode=args.link_mode)

    # Summary (stdout).
    print(f"\nScanned {len(images)} photo(s); embedded {n_faces} face(s).")
    if n_filtered:
        print(f"Filtered {n_filtered} face(s) below --min-face-px={args.min_face_px}.")
    if n_pose_fail:
        print(f"Pose estimation failed on {n_pose_fail} face(s) (binned unknown).")
    print(f"Found {len(people)} identit(y/ies) "
          f"at --match-threshold={args.match_threshold}:")
    for person in people:
        print(f"  {person.person_id}: {len(person.photo_paths)} photo(s), "
              f"{person.n_faces} face(s)")
    if args.draw_bbox:
        print(f"Drew {n_linked} bbox-overlay copy(ies) across person folders; "
              f"{n_unsorted} faceless photo(s) → _unsorted/.")
    else:
        print(f"Linked {n_linked} photo-{args.link_mode}(s) across person folders; "
              f"{n_unsorted} faceless photo(s) → _unsorted/.")

    # Optional: emit a reusable identity-profile roster (the ADP contract).
    if args.emit_profile is not None:
        if not people:
            print("[error] --emit-profile requested but no identities were "
                  "clustered (no faces found).", file=sys.stderr)
            raise SystemExit(1)
        if args.profile_name:
            # Single-person input: name the dominant (most-photographed) identity;
            # people are already sorted by descending photo count.
            names = {people[0].person_id: args.profile_name}
        else:
            names = {p.person_id: p.person_id for p in people}
        profiles = build_person_profiles(
            people, observations, names=names, include_raw=args.include_raw,
        )
        write_profiles(
            args.emit_profile,
            people=profiles,
            match_threshold_hint=args.match_threshold,
            include_raw=args.include_raw,
        )
        print(f"[emit] wrote {len(profiles)} profile(s) → {args.emit_profile}")

    # Surface decode failures loudly (§0 P2) — never a silent skip.
    if decode_failures:
        print(f"\n[error] {len(decode_failures)} photo(s) could not be decoded:",
              file=sys.stderr)
        for p in decode_failures:
            print(f"  {p}", file=sys.stderr)
    if draw_failures:
        print(f"\n[error] {len(draw_failures)} photo(s) could not be re-read for "
              "--draw-bbox overlay:", file=sys.stderr)
        for p in draw_failures:
            print(f"  {p}", file=sys.stderr)


if __name__ == "__main__":
    main()
