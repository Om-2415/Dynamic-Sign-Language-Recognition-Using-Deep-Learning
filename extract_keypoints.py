"""Extract hand + upper-body keypoints from sign videos with MediaPipe (Tasks API, mediapipe >= 0.10).

For every row of a split CSV (made by prepare_video.py) it reads the original video, runs
HandLandmarker (2 hands) and PoseLandmarker on each frame in VIDEO mode, and saves
<out-root>/<path>.npz with kp (T, 55, 3), see slr/keypoints.py for the layout.

Check that MediaPipe works on a few clips first (saves annotated frames you can look at):
    python extract_keypoints.py --split-csv splits/wlasl100.csv --videos-root data/wlasl/videos --out-root data/kp_wlasl100 --limit 3 --debug-dir debug_kp

Then the full run:
    python extract_keypoints.py --split-csv splits/wlasl100.csv --videos-root data/wlasl/videos --out-root data/kp_wlasl100
    python extract_keypoints.py --split-csv splits/mine_signer.csv --videos-root data/my_videos --out-root data/kp_mine

Model files (~10 MB) are downloaded once into models/mediapipe/. Safe to re-run: finished clips are skipped.
"""
from __future__ import annotations

import argparse
import ssl
import sys
import time
import urllib.request
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from slr import keypoints as K
from slr.splits import read_split

MODEL_URLS = {
    "hand": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
    "pose_lite": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "pose_full": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
}


def download_models(models_dir: Path, pose: str) -> tuple[Path, Path]:
    models_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for key in ("hand", f"pose_{pose}"):
        dst = models_dir / Path(MODEL_URLS[key]).name
        if not dst.exists() or dst.stat().st_size < 1000:
            print(f"Downloading {dst.name} ...", flush=True)
            try:
                import certifi
                ctx = ssl.create_default_context(cafile=certifi.where())
            except ImportError:
                ctx = ssl.create_default_context()
            with urllib.request.urlopen(MODEL_URLS[key], context=ctx, timeout=60) as r:
                dst.write_bytes(r.read())
        paths.append(dst)
    return paths[0], paths[1]


def make_landmarkers(hand_model: Path, pose_model: Path):
    import mediapipe as mp
    vision = mp.tasks.vision
    base = mp.tasks.BaseOptions
    mode = vision.RunningMode.VIDEO
    hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=base(model_asset_path=str(hand_model)), running_mode=mode, num_hands=2,
        min_hand_detection_confidence=0.4, min_hand_presence_confidence=0.4, min_tracking_confidence=0.4))
    pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=base(model_asset_path=str(pose_model)), running_mode=mode, num_poses=1,
        min_pose_detection_confidence=0.4, min_pose_presence_confidence=0.4, min_tracking_confidence=0.4))
    return mp, hands, pose


def landmarks_to_array(lms, with_visibility: bool) -> np.ndarray:
    rows = []
    for lm in lms:
        v = getattr(lm, "visibility", None) if with_visibility else None
        rows.append((lm.x, lm.y, lm.z or 0.0, 1.0 if v is None else v))
    return np.asarray(rows, np.float32)


def extract_clip(row: dict, videos_root: str, out_root: str, hand_model: str, pose_model: str,
                 stride: int, max_side: int, debug_dir: str | None) -> dict:
    out = Path(out_root) / f"{row['path']}.npz"
    if out.exists():
        try:
            return {"path": row["path"], "status": "skipped", **K.detection_summary(np.load(out)["kp"])}
        except Exception:  # corrupt partial file: redo it
            out.unlink()
    video = Path(videos_root) / row["video"]
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        return {"path": row["path"], "status": "unreadable"}
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    mp, hand_lm, pose_lm = make_landmarkers(Path(hand_model), Path(pose_model))
    frames, i, ts, debug_saved = [], 0, 0, False
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            i += 1
            if (i - 1) % stride:
                continue
            h, w = bgr.shape[:2]
            if max(h, w) > max_side:
                s = max_side / max(h, w)
                bgr = cv2.resize(bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
                h, w = bgr.shape[:2]
            rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts += max(1, int(round(1000 * stride / fps)))
            hr = hand_lm.detect_for_video(image, ts)
            pr = pose_lm.detect_for_video(image, ts)
            pose = landmarks_to_array(pr.pose_landmarks[0], True) if pr.pose_landmarks else None
            hands = [landmarks_to_array(hl, False) for hl in (hr.hand_landmarks or [])]
            frame = K.assemble_frame(pose, hands, aspect=w / h)
            frames.append(frame)
            if debug_dir and not debug_saved and len(frames) >= 8 and frame[K.LH:, 2].any():
                save_debug(bgr, frame, w / h, Path(debug_dir) / f"{row['path']}_{row['label']}.jpg")
                debug_saved = True
    finally:
        cap.release()
        hand_lm.close()
        pose_lm.close()
    if not frames:
        return {"path": row["path"], "status": "no frames"}
    kp = np.stack(frames).astype(np.float32)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, kp=kp, fps=np.float32(fps / stride))
    return {"path": row["path"], "status": "ok", **K.detection_summary(kp)}


def save_debug(bgr: np.ndarray, frame: np.ndarray, aspect: float, path: Path):
    img = bgr.copy()
    h, w = img.shape[:2]
    colours = [(0, 200, 255)] * K.N_POSE + [(60, 220, 60)] * K.N_HAND + [(255, 120, 40)] * K.N_HAND
    for (x, y, p), c in zip(frame, colours):
        if p > 0:
            cv2.circle(img, (int(x / aspect * w), int(y * h)), 3, c, -1)
    cv2.putText(img, "body=orange  left hand=green  right hand=blue", (8, 20), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (255, 255, 255), 2)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split-csv", required=True)
    p.add_argument("--videos-root", required=True)
    p.add_argument("--out-root", required=True)
    p.add_argument("--pose-model", choices=["lite", "full"], default="full")
    p.add_argument("--models-dir", default="models/mediapipe")
    p.add_argument("--stride", type=int, default=1, help="use every N-th frame")
    p.add_argument("--max-side", type=int, default=720, help="downscale larger frames (speed)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0, help="only the first N clips (testing)")
    p.add_argument("--debug-dir", default=None, help="save one annotated frame per clip here")
    a = p.parse_args(argv)

    try:
        import mediapipe  # noqa: F401
    except ImportError:
        sys.exit("MediaPipe is not installed. Run: pip install mediapipe")
    df = read_split(a.split_csv)
    if "video" not in df:
        sys.exit("The split CSV has no 'video' column. Make it with prepare_video.py.")
    if a.limit:
        df = df.head(a.limit)
    hand_model, pose_model = download_models(Path(a.models_dir), a.pose_model)
    fn = partial(extract_clip, videos_root=a.videos_root, out_root=a.out_root, hand_model=str(hand_model),
                 pose_model=str(pose_model), stride=a.stride, max_side=a.max_side, debug_dir=a.debug_dir)
    rows = df.to_dict("records")
    t0, results = time.time(), []
    if a.workers > 1 and len(rows) > 1:
        with Pool(a.workers) as pool:
            for k, r in enumerate(pool.imap_unordered(fn, rows), 1):
                results.append(r)
                if k % 50 == 0 or k == len(rows):
                    print(f"  {k}/{len(rows)} clips  ({(time.time() - t0) / 60:.1f} min)", flush=True)
    else:
        for k, row in enumerate(rows, 1):
            results.append(fn(row))
            print(f"  {k}/{len(rows)} {row['path']}: {results[-1]['status']}", flush=True)

    rep = pd.DataFrame(results)
    Path(a.out_root).mkdir(parents=True, exist_ok=True)
    rep.to_csv(Path(a.out_root) / "extraction_report.csv", index=False)
    done = rep[rep.status.isin(["ok", "skipped"])]
    print(f"\nClips with keypoints: {len(done)}/{len(rep)}   failed: {len(rep) - len(done)}")
    if len(done):
        print(f"Frames with body found:   {done.pose_frames.mean():.0%}")
        print(f"Frames with any hand:     {done.any_hand_frames.mean():.0%}")
        print(f"  signer's left hand:     {done.left_hand_frames.mean():.0%}")
        print(f"  signer's right hand:    {done.right_hand_frames.mean():.0%}")
        weak = done[done.any_hand_frames < 0.2]
        if len(weak):
            print(f"Clips where hands were found in < 20% of frames: {len(weak)} (see extraction_report.csv)")
    if a.debug_dir:
        print(f"Annotated frames saved in {a.debug_dir}/ - open a few and check the dots sit on the hands.")


if __name__ == "__main__":
    main()
