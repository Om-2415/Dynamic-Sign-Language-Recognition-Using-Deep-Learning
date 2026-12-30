"""Presentation demo: live ASL fingerspelling with your trained model + a results dashboard.

Runs entirely on your laptop, needs no extra installs and no internet.

    python demo/app.py
    python demo/app.py --run runs/static_efficientnet_b0_static_random_seed0 --port 8001

Your browser opens at http://localhost:8000. Allow camera access when asked.
Stop the demo with Ctrl+C in the terminal.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEMO = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

DEFAULT_RUN = "runs/static_mobilenet_v3_large_aug-robust_static_random_seed0"
ARCH_NAMES = {"custom_cnn": "Custom CNN", "mobilenet_v3_large": "MobileNetV3-Large",
              "mobilenet_v3_small": "MobileNetV3-Small", "efficientnet_b0": "EfficientNet-B0"}
MAX_UPLOAD = 15 * 2**20


# --------------------------------------------------------------------------- model
class Predictor:
    """Wraps a trained static checkpoint: RGB uint8 image -> class probabilities."""

    def __init__(self, run_dir: Path, device: str = "auto"):
        import torch
        from torchvision import tv_tensors

        from slr.data import build_transforms
        from slr.engine import pick_device
        from slr.models import load_checkpoint

        ckpt_path = run_dir / "best.pt"
        if not ckpt_path.exists():
            raise SystemExit(f"No trained model at {ckpt_path}. Pass --run with a folder from runs/.")
        self.torch, self.tv_tensors = torch, tv_tensors
        self.device = pick_device(device)
        self.model, ckpt = load_checkpoint(ckpt_path, self.device)
        ta = ckpt["train_args"]
        if ta["task"] != "static":
            raise SystemExit("The live demo needs a static (image) model, not a dynamic one.")
        self.classes = list(ckpt["classes"])
        self.run_name = ckpt["run_name"]
        self.arch, self.aug = ta["arch"], ta.get("aug", "standard")
        self.tf = build_transforms(ta["img_size"], train=False)
        self.lock = threading.Lock()
        self.predict(np.zeros((224, 224, 3), np.uint8))  # warm-up so the first frame is fast

    def predict(self, rgb: np.ndarray) -> tuple[np.ndarray, float]:
        torch = self.torch
        x = self.tf(self.tv_tensors.Image(torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)))
        x = x.as_subclass(torch.Tensor)[None].to(self.device)
        with self.lock, torch.no_grad():
            t0 = time.perf_counter()
            probs = torch.softmax(self.model(x), 1)[0].float().cpu().numpy()
            ms = (time.perf_counter() - t0) * 1000
        return probs, ms


class WordPredictor:
    """Pose-keypoint word model (e.g. WLASL-100): keypoint clip (T, 55, 3) -> class probabilities."""

    def __init__(self, run_dir: Path):
        import torch

        from slr import keypoints as K
        from slr.models import load_checkpoint

        self.torch, self.K = torch, K
        self.model, ckpt = load_checkpoint(run_dir / "best.pt", torch.device("cpu"))
        ta = ckpt["train_args"]
        if ta["task"] != "keypoint":
            raise ValueError(f"{run_dir.name} is not a keypoint model")
        self.classes = list(ckpt["classes"])
        self.run_name = ckpt["run_name"]
        self.rnn = ta.get("rnn", "gru")
        self.seq_len = ta["seq_len"]
        self.split_csv = ROOT / ta["split_csv"] if not Path(ta["split_csv"]).is_absolute() else Path(ta["split_csv"])
        self.kp_root = ROOT / ta["data_root"] if not Path(ta["data_root"]).is_absolute() else Path(ta["data_root"])
        self.lock = threading.Lock()

    @property
    def label(self) -> str:
        return {"gru": "Pose keypoints + bi-GRU", "lstm": "Pose keypoints + bi-LSTM",
                "none": "Pose keypoints, no temporal model"}.get(self.rnn, f"Pose keypoints + {self.rnn}")

    def predict(self, kp: np.ndarray) -> tuple[np.ndarray, float]:
        torch = self.torch
        x = torch.from_numpy(self.K.features(kp, self.seq_len))[None]
        with self.lock, torch.no_grad():
            t0 = time.perf_counter()
            probs = torch.softmax(self.model(x), 1)[0].float().numpy()
            ms = (time.perf_counter() - t0) * 1000
        return probs, ms


def find_best_pose_run() -> Path | None:
    """The WLASL keypoint run with the highest test accuracy (the demo shows the strongest model)."""
    best, best_acc = None, -1.0
    for m in (ROOT / "runs").glob("keypoint_*wlasl100*/test_metrics.json"):
        acc = (read_json(m) or {}).get("accuracy", -1)
        if acc > best_acc and (m.parent / "best.pt").exists():
            best, best_acc = m.parent, acc
    return best


def find_best_live_run() -> Path | None:
    """Model for live webcam words: prefer runs that saw webcam data (Phase 4), best on its test split."""
    for pattern in ("keypoint_*combined98*", "keypoint_*aslcitizen98*", "keypoint_*wlasl100*"):
        best, best_acc = None, -1.0
        for m in (ROOT / "runs").glob(f"{pattern}/test_metrics.json"):
            acc = (read_json(m) or {}).get("accuracy", -1)
            if acc > best_acc and (m.parent / "best.pt").exists():
                best, best_acc = m.parent, acc
        if best is not None:
            return best
    return None


class LiveWordTracker:
    """Runs MediaPipe (same models and settings as extract_keypoints.py) on webcam frames sent by the
    browser, one at a time, and turns each into one (55, 3) keypoint frame."""

    def __init__(self):
        import importlib.util

        self.available = importlib.util.find_spec("mediapipe") is not None
        self.reason = "" if self.available else "MediaPipe is not installed (pip install mediapipe)."
        self.lock = threading.Lock()
        self.mp = None
        self.t0 = time.monotonic()
        self.last_ts = 0

    def _start(self):
        import extract_keypoints as X
        from slr import keypoints as K

        hand_model, pose_model = X.download_models(ROOT / "models" / "mediapipe", "full")
        self.X, self.K = X, K
        self.mp, self.hands, self.pose = X.make_landmarkers(hand_model, pose_model)

    def frame(self, rgb: np.ndarray) -> tuple[np.ndarray, float]:
        with self.lock:
            if self.mp is None:
                self._start()
            t0 = time.perf_counter()
            h, w = rgb.shape[:2]
            if max(h, w) > 720:
                s = 720 / max(h, w)
                rgb = cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
                h, w = rgb.shape[:2]
            ts = max(self.last_ts + 1, int((time.monotonic() - self.t0) * 1000))
            self.last_ts = ts
            image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            hr = self.hands.detect_for_video(image, ts)
            pr = self.pose.detect_for_video(image, ts)
            pose = self.X.landmarks_to_array(pr.pose_landmarks[0], True) if pr.pose_landmarks else None
            hands = [self.X.landmarks_to_array(hl, False) for hl in (hr.hand_landmarks or [])]
            return self.K.assemble_frame(pose, hands, aspect=w / h), (time.perf_counter() - t0) * 1000


class WordLibrary:
    """Test-split clips that have both a video and extracted keypoints."""

    def __init__(self, word_model: WordPredictor | None, videos_root: Path):
        self.rows: list[dict] = []
        self.reason = ""
        self.videos_root = videos_root
        if word_model is None:
            self.reason = "No trained pose model found in runs/ (run scripts/run_phase3_pose.sh)."
            return
        from slr.splits import read_split
        if not word_model.split_csv.exists():
            self.reason = f"Split file {word_model.split_csv} not found."
            return
        df = read_split(word_model.split_csv)
        df = df[df["split"] == "test"]
        for r in df.to_dict("records"):
            kp = word_model.kp_root / f"{r['path']}.npz"
            video = videos_root / r.get("video", "")
            if kp.exists() and video.is_file():
                self.rows.append({"path": r["path"], "label": r["label"], "kp": kp, "video": video})
        if not self.rows:
            self.reason = (f"No test clips with both a video in {videos_root} and keypoints in "
                           f"{word_model.kp_root}.")

    def words(self) -> list[dict]:
        counts: dict[str, int] = {}
        for r in self.rows:
            counts[r["label"]] = counts.get(r["label"], 0) + 1
        return [{"word": w, "clips": n} for w, n in sorted(counts.items())]


# --------------------------------------------------------------------------- results
def pretty_model(arch: str, aug: str = "standard") -> str:
    name = ARCH_NAMES.get(arch, arch)
    return name + (" + robust aug" if aug == "robust" else "")


def split_label(label: str) -> tuple[str, str]:
    """'mobilenet_v3_large (aug robust)' -> ('mobilenet_v3_large', 'robust')"""
    if " (aug " in label:
        arch, aug = label.split(" (aug ", 1)
        return arch, aug.rstrip(")")
    return label, "standard"


def run_dir_for(arch: str, aug: str, seed: int = 0) -> Path:
    suffix = f"_aug-{aug}" if aug != "standard" else ""
    return ROOT / "runs" / f"static_{arch}{suffix}_static_random_seed{seed}"


def read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def num(v):
    try:
        f = float(v)
        return None if f != f else f
    except (TypeError, ValueError):
        return None


TEMPORAL_NAMES = {"gru": "GRU", "lstm": "LSTM", "none": "No temporal model"}


def dynamic_entry(r: dict, seeds: list) -> dict:
    """One row of summary.csv for a dynamic (RGB frames) or keypoint (pose) model."""
    model = r["model"]                              # 'mobilenet_v3_large+gru' / 'pose+gru_bi (mirror)'
    rnn = model.split("+", 1)[-1].split("_")[0].split(" ")[0]
    bi = "_bi" in model
    temporal = TEMPORAL_NAMES.get(rnn, rnn)
    if bi and rnn != "none":
        temporal = "bi-" + temporal
    return {"key": model, "split": r.get("split"), "input": "Pose keypoints" if r["task"] == "keypoint" else "RGB frames",
            "rnn": rnn, "temporal": temporal, "n_seeds": int(float(r.get("n_seeds") or 1)),
            "acc_mean": num(r.get("accuracy_mean")), "acc_std": num(r.get("accuracy_std")) or 0.0,
            "f1_mean": num(r.get("macro_f1_mean")), "top5_mean": num(r.get("top5_mean")), "seeds": seeds,
            "params_m": num(r.get("params_M_mean")), "size_mb": num(r.get("size_MB_mean")),
            "cpu_ms": num(r.get("latency_ms_mean"))}


def collect_results(results_dir: Path, active_run: Path) -> dict:
    out: dict = {"models": [], "robustness": {}, "protocol": {}, "active": None, "missing": [], "dynamic": []}

    summary = results_dir / "summary.csv"
    if not summary.exists():
        out["missing"].append(str(summary.relative_to(ROOT)))
        return out
    seeds: dict[str, list] = {}
    all_runs = results_dir / "all_runs.csv"
    if all_runs.exists():
        for r in csv.DictReader(all_runs.open()):
            if r.get("task") == "static" and num(r.get("external_accuracy")) is not None:
                seeds.setdefault(r["model"], []).append(num(r["external_accuracy"]))
            elif r.get("task") in ("dynamic", "keypoint") and num(r.get("accuracy")) is not None:
                seeds.setdefault(f"{r['task']}|{r['model']}|{r['split']}", []).append(num(r["accuracy"]))

    for r in csv.DictReader(summary.open()):
        if r.get("task") in ("dynamic", "keypoint") and num(r.get("accuracy_mean")) is not None:
            out["dynamic"].append(dynamic_entry(r, seeds.get(f"{r['task']}|{r['model']}|{r['split']}", [])))
            continue
        if r.get("task") != "static" or num(r.get("external_accuracy_mean")) is None:
            continue
        arch, aug = split_label(r["model"])
        d0 = run_dir_for(arch, aug)
        mps = read_json(d0 / "efficiency_mps.json") or {}
        out["models"].append({
            "key": r["model"], "name": pretty_model(arch, aug), "arch": arch, "aug": aug,
            "n_seeds": int(float(r.get("n_seeds") or 1)),
            "external_mean": num(r["external_accuracy_mean"]),
            "external_std": num(r.get("external_accuracy_std")) or 0.0,
            "external_f1": num(r.get("external_macro_f1_mean")),
            "random_split_acc": num(r.get("accuracy_mean")),
            "seeds": seeds.get(r["model"], []),
            "params_m": num(r.get("params_M_mean")), "size_mb": num(r.get("size_MB_mean")),
            "cpu_ms": num(r.get("latency_ms_mean")), "gpu_ms": num(mps.get("latency_ms_median")),
        })
        rob = d0 / "robustness.csv"
        if rob.exists():
            drops: dict[str, float] = {}
            for row in csv.DictReader(rob.open()):
                if row["perturbation"] == "clean":
                    continue
                drops[row["perturbation"]] = max(drops.get(row["perturbation"], 0.0), num(row["acc_drop"]) or 0.0)
            out["robustness"][r["model"]] = drops

    rep = read_json(ROOT / "splits" / "static_random.report.json") or {}
    out["protocol"] = {
        "near_duplicate_rate": (rep.get("duplicates") or {}).get("near_duplicate_rate"),
        "n_classes": rep.get("n_classes"), "n_samples": rep.get("n_samples"),
        "test_samples": (rep.get("test") or {}).get("samples"),
    }
    ext_csv = ROOT / "splits" / "external_test.csv"
    if ext_csv.exists():
        out["protocol"]["external_samples"] = sum(1 for _ in ext_csv.open()) - 1

    ext = read_json(active_run / "external_metrics.json") or {}
    out["active"] = {
        "run": active_run.name,
        "most_confused": ext.get("most_confused", [])[:6],
        "confusion_matrix": f"/figure?run={active_run.name}&file=external_confusion_matrix.png"
        if (active_run / "external_confusion_matrix.png").exists() else None,
    }
    return out


def load_samples() -> tuple[Path, list[dict]]:
    root = ROOT / "data" / "asl_test_external"
    csv_path = ROOT / "splits" / "external_test.csv"
    if not csv_path.exists():
        return root, []
    return root, [r for r in csv.DictReader(csv_path.open()) if r.get("split", "test") == "test"]


# --------------------------------------------------------------------------- recording
def safe_name(s: str) -> str:
    """Folder-safe lowercase name: letters, digits, '-' and '_' only."""
    out = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(s).strip().lower())
    return out.strip("_")[:40]


class Recorder:
    """Saves clips recorded in the browser as data/my_videos/<signer>/<sign>/<signer>_<sign>_NNN.mp4,
    the layout prepare_video.py --layout signer/class expects."""

    def __init__(self, root: Path):
        self.root = root
        self.lock = threading.Lock()
        self.last: dict[str, Path] = {}  # signer -> most recent clip (for undo)

    def save(self, signer: str, sign: str, frames_b64: list[str], fps: float) -> dict:
        import base64
        signer, sign = safe_name(signer), safe_name(sign)
        if not signer or not sign:
            raise ValueError("Enter your name and choose a sign before recording.")
        if not 5 <= len(frames_b64) <= 300:
            raise ValueError("A clip needs between 5 and 300 frames.")
        frames = []
        for f in frames_b64:
            raw = base64.b64decode(f.split(",", 1)[-1])
            img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError("A recorded frame could not be decoded.")
            frames.append(img)
        h, w = frames[0].shape[:2]
        folder = self.root / signer / sign
        with self.lock:
            folder.mkdir(parents=True, exist_ok=True)
            n = 1 + max([int(p.stem.rsplit("_", 1)[-1]) for p in folder.glob("*.mp4")
                         if p.stem.rsplit("_", 1)[-1].isdigit()] or [0])
            path = folder / f"{signer}_{sign}_{n:03d}.mp4"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
            for img in frames:
                writer.write(img if img.shape[:2] == (h, w) else cv2.resize(img, (w, h)))
            writer.release()
            self.last[signer] = path
        return self.status(signer) | {"saved": path.relative_to(ROOT).as_posix()}

    def undo(self, signer: str) -> dict:
        signer = safe_name(signer)
        with self.lock:
            path = self.last.pop(signer, None)
            if path and path.exists():
                path.unlink()
        return self.status(signer) | {"removed": path.relative_to(ROOT).as_posix() if path else None}

    def status(self, signer: str = "") -> dict:
        signer = safe_name(signer)
        counts: dict[str, int] = {}
        if signer and (self.root / signer).is_dir():
            for d in (self.root / signer).iterdir():
                if d.is_dir():
                    counts[d.name] = len(list(d.glob("*.mp4")))
        people = [d for d in self.root.iterdir() if d.is_dir()] if self.root.is_dir() else []
        total = sum(1 for _ in self.root.rglob("*.mp4")) if self.root.is_dir() else 0
        return {"signer": signer, "counts": counts, "people": len(people), "total_clips": total,
                "folder": self.root.relative_to(ROOT).as_posix()}


# --------------------------------------------------------------------------- server
def make_handler(predictor, results_dir: Path, active_run: Path, word=None, library=None, live_word=None):
    sample_root, samples = load_samples()
    library = library or WordLibrary(None, Path("."))
    runs_root = (ROOT / "runs").resolve()
    recorder = Recorder(ROOT / "data" / "my_videos")
    tracker = LiveWordTracker()

    class Handler(BaseHTTPRequestHandler):
        server_version = "SignDemo/1.0"

        def log_message(self, fmt, *args):  # keep the terminal quiet during the talk
            pass

        def send_bytes(self, body: bytes, ctype: str, code: int = 200):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, obj, code: int = 200):
            self.send_bytes(json.dumps(obj).encode(), "application/json", code)

        def send_file_ranged(self, path: Path, ctype: str):
            """Serve a file with HTTP byte ranges; Safari will not play <video> without them."""
            size = path.stat().st_size
            start, end, code = 0, size - 1, 200
            rng = self.headers.get("Range", "")
            if rng.startswith("bytes="):
                first, _, last = rng[6:].split(",")[0].strip().partition("-")
                try:
                    if first:
                        start, end = int(first), int(last) if last else size - 1
                    else:
                        start, end = max(0, size - int(last)), size - 1
                except ValueError:
                    start, end = 0, size - 1
                end = min(end, size - 1)
                if start > end:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
                code = 206
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            if code == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            try:
                with open(path, "rb") as f:
                    f.seek(start)
                    left = end - start + 1
                    while left > 0:
                        chunk = f.read(min(1 << 16, left))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        left -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass  # the browser cancelled (seeking, switching clips)

        def word_payload(self, i: int) -> dict:
            row = library.rows[i]
            with np.load(row["kp"]) as z:
                kp = z["kp"]
                fps = float(z["fps"]) if "fps" in z.files else 25.0
            probs, ms = word.predict(kp)
            top = np.argsort(-probs)[:5]
            return {"i": i, "label": row["label"], "video_url": f"/word-video?i={i}", "fps": fps,
                    "kp": np.round(kp, 4).tolist(), "frames": int(len(kp)),
                    "top": [{"label": word.classes[k], "p": float(probs[k])} for k in top],
                    "model_ms": round(ms, 2)}

        def do_GET(self):
            url = urlparse(self.path)
            q = parse_qs(url.query)
            if url.path in ("/", "/index.html"):
                return self.send_bytes((DEMO / "index.html").read_bytes(), "text/html; charset=utf-8")
            if url.path == "/api/info":
                return self.send_json({
                    "run": predictor.run_name, "model": pretty_model(predictor.arch, predictor.aug),
                    "classes": predictor.classes, "device": str(predictor.device),
                    "samples": len(samples)})
            if url.path == "/api/results":
                return self.send_json(collect_results(results_dir, active_run))
            if url.path == "/api/sample":
                if not samples:
                    return self.send_json({"error": "No external test set found (splits/external_test.csv)."}, 404)
                i = random.randrange(len(samples))
                return self.send_json({"url": f"/sample-image?i={i}", "label": samples[i]["label"]})
            if url.path == "/sample-image":
                try:
                    path = sample_root / samples[int(q["i"][0])]["path"]
                    return self.send_bytes(path.read_bytes(), "image/jpeg")
                except (KeyError, ValueError, IndexError, OSError):
                    return self.send_json({"error": "sample not found"}, 404)
            if url.path == "/figure":
                try:
                    path = (runs_root / q["run"][0] / q["file"][0]).resolve()
                except KeyError:
                    return self.send_json({"error": "missing run/file"}, 400)
                if runs_root not in path.parents or path.suffix != ".png" or not path.exists():
                    return self.send_json({"error": "figure not found"}, 404)
                return self.send_bytes(path.read_bytes(), "image/png")
            if url.path == "/api/record/status":
                return self.send_json(recorder.status(q.get("signer", [""])[0]))
            if url.path == "/api/word/info":
                return self.send_json({"available": bool(library.rows and word), "reason": library.reason,
                                       "model": word.label if word else None,
                                       "run": word.run_name if word else None,
                                       "classes": len(word.classes) if word else 0,
                                       "clips": len(library.rows), "words": library.words(),
                                       "live": {"available": bool(live_word and tracker.available),
                                                "reason": tracker.reason if live_word else "No trained keypoint model found in runs/.",
                                                "model": live_word.label if live_word else None,
                                                "run": live_word.run_name if live_word else None,
                                                "classes": sorted(live_word.classes) if live_word else []}})
            if url.path == "/api/word/sample":
                if not (library.rows and word):
                    return self.send_json({"error": library.reason or "Word model not loaded."}, 404)
                want = q.get("word", [""])[0]
                pool = [i for i, r in enumerate(library.rows) if not want or r["label"] == want]
                if not pool:
                    return self.send_json({"error": f"No test clip for the word {want!r}."}, 404)
                return self.send_json(self.word_payload(random.choice(pool)))
            if url.path == "/word-video":
                try:
                    video = library.rows[int(q["i"][0])]["video"]
                    ctype = {".webm": "video/webm", ".mov": "video/quicktime"}.get(video.suffix.lower(), "video/mp4")
                    return self.send_file_ranged(video, ctype)
                except (KeyError, ValueError, IndexError, OSError):
                    return self.send_json({"error": "video not found"}, 404)
            self.send_json({"error": "not found"}, 404)

        def read_json_body(self):
            n = int(self.headers.get("Content-Length") or 0)
            if not 0 < n <= 4 * MAX_UPLOAD:
                raise ValueError("The recording is empty or too large.")
            return json.loads(self.rfile.read(n))

        def do_POST(self):
            path = urlparse(self.path).path
            if path in ("/api/record", "/api/record/undo"):
                try:
                    body = self.read_json_body()
                    if path == "/api/record":
                        res = recorder.save(body.get("signer", ""), body.get("sign", ""),
                                            body.get("frames", []), float(body.get("fps", 15)))
                    else:
                        res = recorder.undo(body.get("signer", ""))
                    return self.send_json(res)
                except (ValueError, TypeError) as e:
                    return self.send_json({"error": str(e)}, 400)
            if path == "/api/word/frame":
                if not (live_word and tracker.available):
                    return self.send_json({"error": tracker.reason or "No word model loaded."}, 404)
                n = int(self.headers.get("Content-Length") or 0)
                if not 0 < n <= MAX_UPLOAD:
                    return self.send_json({"error": "Send one image up to 15 MB."}, 400)
                img = cv2.imdecode(np.frombuffer(self.rfile.read(n), np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    return self.send_json({"error": "Not an image."}, 400)
                try:
                    f, ms = tracker.frame(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                except Exception as e:  # model download failed, etc.
                    return self.send_json({"error": f"MediaPipe could not start: {e}"}, 500)
                hands = int((f[13, 2] > 0) + (f[34, 2] > 0))
                return self.send_json({"kp": np.round(f, 4).tolist(), "hands": hands,
                                       "body": bool(f[7, 2] > 0 and f[8, 2] > 0), "mp_ms": round(ms, 1)})
            if path == "/api/word/live":
                if not live_word:
                    return self.send_json({"error": "No word model loaded."}, 404)
                try:
                    kp = np.asarray(self.read_json_body()["kp"], np.float32)
                    if kp.ndim != 3 or kp.shape[1:] != (55, 3) or not 4 <= len(kp) <= 400:
                        raise ValueError("Expected 4-400 frames of 55 keypoints.")
                except (ValueError, KeyError, TypeError) as e:
                    return self.send_json({"error": str(e)}, 400)
                probs, ms = live_word.predict(kp)
                top = np.argsort(-probs)[:5]
                return self.send_json({"top": [{"label": live_word.classes[k], "p": float(probs[k])} for k in top],
                                       "frames": int(len(kp)), "model_ms": round(ms, 2)})
            if path != "/api/predict":
                return self.send_json({"error": "not found"}, 404)
            n = int(self.headers.get("Content-Length") or 0)
            if not 0 < n <= MAX_UPLOAD:
                return self.send_json({"error": "Send one image up to 15 MB."}, 400)
            buf = np.frombuffer(self.rfile.read(n), np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if img is None:
                return self.send_json({"error": "That file is not an image the demo can read."}, 400)
            probs, ms = predictor.predict(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            top = np.argsort(-probs)[:5]
            self.send_json({"probs": [round(float(p), 5) for p in probs],
                            "top": [{"label": predictor.classes[k], "p": float(probs[k])} for k in top],
                            "model_ms": round(ms, 2)})

    return Handler


def serve(predictor, host: str, port: int, results_dir: Path, active_run: Path, open_browser: bool,
          word=None, library=None, live_word=None):
    httpd = ThreadingHTTPServer((host, port), make_handler(predictor, results_dir, active_run, word, library,
                                                           live_word))
    url = f"http://localhost:{port}"
    print(f"Demo running at {url}  (model: {predictor.run_name}, device: {predictor.device})")
    if word is not None:
        print(f"Word signs: {word.run_name}, {len(library.rows)} test clips" if library and library.rows
              else f"Word signs: {library.reason if library else 'off'}")
    if live_word is not None:
        print(f"Live words: {live_word.run_name} ({len(live_word.classes)} words)")
    print("Press Ctrl+C to stop.")
    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nDemo stopped.")
    finally:
        httpd.server_close()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default=DEFAULT_RUN, help="trained static run folder (default: best model)")
    p.add_argument("--results", default="results", help="folder written by compare_results.py")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--device", default="auto")
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--pose-run", default="auto",
                   help="keypoint (word-sign) run folder; 'auto' = best WLASL run in runs/, 'none' = off")
    p.add_argument("--live-run", default="auto",
                   help="keypoint run for live webcam words; 'auto' = best combined/ASL Citizen run, "
                        "else the best WLASL run; 'none' = off")
    p.add_argument("--wlasl-videos", default="data/wlasl/videos", help="folder with the WLASL .mp4 files")
    a = p.parse_args(argv)
    run_dir = (ROOT / a.run) if not Path(a.run).is_absolute() else Path(a.run)
    predictor = Predictor(run_dir, a.device)
    word = library = None
    if a.pose_run != "none":
        pose_dir = find_best_pose_run() if a.pose_run == "auto" else ROOT / a.pose_run
        if pose_dir is not None:
            try:
                word = WordPredictor(pose_dir)
            except Exception as e:  # the letter demo still works without the word model
                print(f"Word signs disabled: {e}")
        library = WordLibrary(word, ROOT / a.wlasl_videos)
    live_word = None
    if a.live_run != "none":
        live_dir = find_best_live_run() if a.live_run == "auto" else ROOT / a.live_run
        if live_dir is not None:
            try:
                live_word = word if word is not None and live_dir == pose_dir_or_none(word) else WordPredictor(live_dir)
            except Exception as e:
                print(f"Live words disabled: {e}")
    serve(predictor, a.host, a.port, ROOT / a.results, run_dir, not a.no_browser, word, library, live_word)


def pose_dir_or_none(word) -> Path | None:
    return ROOT / "runs" / word.run_name if word is not None else None


if __name__ == "__main__":
    main()
