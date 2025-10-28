"""
FRAS: Facial Recognition Attendance System
Author: Cindy Kiconco

"""


from __future__ import annotations
from collections import defaultdict

import os, sys, time, json, csv, glob, argparse
from typing import List, Tuple
import numpy as np

# PIL is used twice: (1) for FaceNet preprocessing, (2) to bridge numpy -> Tkinter image
from PIL import Image, ImageTk

# Deep face pipeline: MTCNN (detector/aligner) + FaceNet (embeddings)
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1

# Classifier + label encoding + simple training metrics
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
from joblib import dump, load

# GUI + camera
import cv2
import tkinter as tk
from tkinter import ttk


DETECTOR_BACKEND = None  # either 'hog' (face_recognition) or 'mtcnn'
try:
    import face_recognition  # type: ignore # provides HOG/CNN detection + 128-D dlib embeddings
    DETECTOR_BACKEND = 'hog'
except Exception:
    DETECTOR_BACKEND = None  # will fallback to MTCNN below



# Utility functions

def bgr_to_rgb(img_bgr: np.ndarray) -> np.ndarray:
    """OpenCV captures in BGR; most models expect RGB."""
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """L2-normalize any 1-D vector to unit length (safe if zero)."""
    n = np.linalg.norm(vec)
    return vec if n == 0 else (vec / n)


# Embedding model wrapper

class Embedder:
    """
    Wraps:
      - MTCNN (detector/aligner) for robust face boxes & alignment
      - FaceNet (InceptionResnetV1, pretrained='vggface2') for 512-D embeddings

    """
    def __init__(self, device: str | None = None):
        # Prefer GPU if available; otherwise CPU is fine
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')

        # Detector/aligner
        self.mtcnn = MTCNN(image_size=160, margin=20, post_process=True, device=self.device)

        # 512-D embedding model
        self.facenet = InceptionResnetV1(pretrained='vggface2').eval().to(self.device)

    # ---------- Detection ----------
    def detect_boxes_rgb(self, img_rgb: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Return a list of face boxes as (top, right, bottom, left) in the given RGB frame.
        If dlib/HOG is available, use it, else use MTCNN.
        """
        global DETECTOR_BACKEND

        if DETECTOR_BACKEND == 'hog':
            # HOG detector expects RGB HxWx3
            
            trbl = face_recognition.face_locations(img_rgb, model='hog')
            return [(int(t), int(r), int(b), int(l)) for (t, r, b, l) in trbl]

        # Fallback: MTCNN detect
        pil_img = Image.fromarray(img_rgb)
        boxes_np, _ = self.mtcnn.detect(pil_img)  # returns (x1,y1,x2,y2)
        if boxes_np is None:
            return []
        boxes_trbl: List[Tuple[int, int, int, int]] = []
        for (x1, y1, x2, y2) in boxes_np.astype(int):
            # Convert xyxy -> trbl and clamp to non-negative ints
            top, right, bottom, left = int(y1), int(x2), int(y2), int(x1)
            boxes_trbl.append((top, right, bottom, left))
        return boxes_trbl

    # ---------- Embeddings ----------
    def embed_rgb_crop(self, face_rgb: np.ndarray) -> np.ndarray | None:
        """
        Compute a 512-D FaceNet embedding for a single face crop (RGB).
        Returns L2-normalized vector or None if something goes wrong.
        """
        if face_rgb is None or face_rgb.size == 0:
            return None
        try:
            pil = Image.fromarray(face_rgb)
            t = self._to_tensor_160(pil).unsqueeze(0).to(self.device)  # (1,3,160,160)
            with torch.no_grad():
                emb = self.facenet(t).cpu().numpy()[0]                 # (512,)
            return l2_normalize(emb.astype(np.float32))
        except Exception:
            return None

    def detect_and_align_all(self, img_rgb: np.ndarray) -> list[Image.Image]:
        """
        TRAINING path: get aligned faces (PIL) directly from MTCNN so embeddings are stable.
        """
        pil_img = Image.fromarray(img_rgb)
        boxes_np, _ = self.mtcnn.detect(pil_img)
        aligned_faces: list[Image.Image] = []
        if boxes_np is not None:
            aligned = self.mtcnn(pil_img)  # Tensor (N,3,160,160) or None
            if aligned is not None:
                # If a single face returns (3,160,160), add batch dimension
                if isinstance(aligned, torch.Tensor) and aligned.ndim == 3:
                    aligned = aligned.unsqueeze(0)
                # Convert each tensor face back to PIL for consistency
                for t in aligned:
                    npimg = (t.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                    aligned_faces.append(Image.fromarray(npimg))
        return aligned_faces

    def embed_pils(self, faces_pil: list[Image.Image]) -> np.ndarray:
        """
        Batch-embed a list of aligned PIL faces -> (N, 512) float32 matrix (L2-normalized).
        """
        if not faces_pil:
            return np.zeros((0, 512), dtype=np.float32)
        batch = torch.stack([self._to_tensor_160(p) for p in faces_pil]).to(self.device)  # (N,3,160,160)
        with torch.no_grad():
            embs = self.facenet(batch).cpu().numpy()  # (N,512)
        embs = np.stack([l2_normalize(e.astype(np.float32)) for e in embs])
        return embs

    @staticmethod
    def _to_tensor_160(img_pil: Image.Image) -> torch.Tensor:
        """
        Preprocess: resize -> [-1,1]-like normalization -> CHW tensor.
        """
        img = img_pil.resize((160, 160))
        arr = np.asarray(img).astype(np.float32)
        arr = (arr - 127.5) / 128.0  # simple normalization suitable for FaceNet
        t = torch.from_numpy(arr).permute(2, 0, 1)  # HWC -> CHW
        return t


# ======================
# Training pipeline
# ======================
class Trainer:
    """
    Walks a dataset of the form:
      dataset/
        PersonA/ img1.jpg img2.jpg ...
        PersonB/ ...
    Builds FaceNet embeddings for all detected/aligned faces.
    Evaluates with an 80/20 per-identity split (1-image identities -> train-only),
    then retrains on 100% for deployment and saves the artifacts.
    """
    def __init__(self, dataset_dir: str, out_dir: str, device: str | None = None,
                 val_split: float = 0.20, seed: int = 42):
        self.dataset_dir = dataset_dir
        self.out_dir = out_dir
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.val_split = float(max(0.0, min(1.0, val_split)))
        self.seed = int(seed)

    def run(self) -> None:
        os.makedirs(self.out_dir, exist_ok=True)
        embedder = Embedder(device=self.device)

        labels_per_class: list[np.ndarray] = []
        embs_per_class: list[np.ndarray] = []

        # Get list of class folders
        classes = sorted(
            d for d in os.listdir(self.dataset_dir)
            if os.path.isdir(os.path.join(self.dataset_dir, d))
        )
        print(f"[TRAIN] Found {len(classes)} classes")

        # For each class, build embeddings from all images
        for cls in classes:
            person_dir = os.path.join(self.dataset_dir, cls)

            # Collect images for this class
            img_paths: list[str] = []
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
                img_paths.extend(glob.glob(os.path.join(person_dir, ext)))
            if not img_paths:
                continue

            class_embs: list[np.ndarray] = []

            for p in img_paths:
                img_bgr = cv2.imread(p)
                if img_bgr is None:
                    continue
                img_rgb = bgr_to_rgb(img_bgr)

                # Use MTCNN alignment in training for stability
                aligned_pils = embedder.detect_and_align_all(img_rgb)
                if not aligned_pils:
                    continue

                embs = embedder.embed_pils(aligned_pils)  # (M,512)
                if embs.size:
                    class_embs.extend(list(embs))

            if not class_embs:
                continue

            embs_per_class.append(np.stack(class_embs))                 # (K,512)
            labels_per_class.append(np.array([cls] * len(class_embs)))  # (K,)
            print(f"[TRAIN] Class '{cls}': {len(class_embs)} embeddings")

        if not embs_per_class:
            print("[TRAIN] No embeddings found! Check your dataset paths/images.")
            return

        # Stack to (N,512) and labels to (N,)
        X = np.concatenate(embs_per_class, axis=0).astype(np.float32)
        y_text = np.concatenate(labels_per_class, axis=0)
        print(f"[TRAIN] Total embeddings: {X.shape[0]}")

        # -------------------------
        # 80/20 per-identity split
        # -------------------------
        rng = np.random.default_rng(self.seed)
        idxs_by_class: dict[str, list[int]] = defaultdict(list)
        for i, c in enumerate(y_text):
            idxs_by_class[c].append(i)

        train_idx, test_idx = [], []
        for c, idxs in idxs_by_class.items():
            idxs = np.array(idxs, dtype=int)
            n = len(idxs)

            if n == 1:
                # 1-image identities -> train-only (included in deployed model, excluded from test metrics)
                train_idx.extend(idxs.tolist())
                continue

            # Per-class 80/20 with at least 1 sample in test and train
            n_test = max(1, int(round(self.val_split * n)))
            n_test = min(n_test, n - 1)

            rng.shuffle(idxs)
            te = idxs[:n_test]
            tr = idxs[n_test:]

            test_idx.extend(te.tolist())
            train_idx.extend(tr.tolist())

        train_idx = np.array(train_idx, dtype=int)
        test_idx = np.array(test_idx, dtype=int)

        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr_text, y_te_text = y_text[train_idx], y_text[test_idx]

        print(f"[SPLIT] Train: {X_tr.shape[0]}  Test: {X_te.shape[0]}  "
              f"(test classes: {len(set(y_te_text.tolist()))})")

        # -------------------------
        # Fit on train split, evaluate on test split
        # -------------------------
        le_eval = LabelEncoder()
        y_tr = le_eval.fit_transform(y_tr_text)

        clf_eval = LogisticRegression(
            multi_class="multinomial",
            solver="saga",
            max_iter=1000,
            verbose=1
        )
        clf_eval.fit(X_tr, y_tr)

        # Map test labels onto eval encoder (ignore unseen)
        # Keep only samples whose class exists in y_tr_text
        mask_seen = np.isin(y_te_text, le_eval.classes_)
        if mask_seen.any():
            X_te_seen = X_te[mask_seen]
            y_te_text_seen = y_te_text[mask_seen]
            y_te = le_eval.transform(y_te_text_seen)

            from sklearn.metrics import classification_report
            print("[EVAL] Closed-set 80/20 per-identity:")
            print(classification_report(y_te, clf_eval.predict(X_te_seen),
                                        target_names=le_eval.classes_))
        else:
            print("[EVAL] No overlapping classes in test after split (likely very tiny dataset).")

        # -------------------------
        # Retrain on 100% for deployment, then persist
        # -------------------------
        le_full = LabelEncoder()
        y_full = le_full.fit_transform(y_text)

        clf_full = LogisticRegression(
            multi_class="multinomial",
            solver="saga",
            max_iter=1000,
            verbose=1
        )
        print(f"[TRAIN] Re-fitting on 100% of data for deployment: {X.shape[0]} samples, {len(le_full.classes_)} classes")
        clf_full.fit(X, y_full)

        # Persist artifacts (same filenames used by RuntimeApp)
        dump(clf_full, os.path.join(self.out_dir, "logreg.pkl"))
        with open(os.path.join(self.out_dir, "label_encoder.json"), "w") as f:
            json.dump({"classes": le_full.classes_.tolist()}, f, indent=2)

        print(f"[TRAIN] Saved model + labels to '{self.out_dir}'")


# ======================
# Attendance Logger
# ======================
class AttendanceBook:
    """
    Records each recognized person once per session (in-memory `seen` set).
    Appends to CSV the first time a person is recognized in a session.
    """
    def __init__(self, log_path: str = "attendance.csv"):
        self.log_path = log_path
        self.seen: dict[str, float] = {}  # name -> first_seen_unix_ts

    def log_once(self, name: str, prob: float) -> None:
        """Write a CSV row the first time 'name' is seen in this session."""
        if name in self.seen:
            return
        self.seen[name] = time.time()

        new_file = not os.path.exists(self.log_path)
        with open(self.log_path, "a", newline="") as f:
            writer = csv.writer(f)
            if new_file:
                writer.writerow(["timestamp", "name", "probability"])
            ts = time.strftime("%Y-%m-%d %H:%M:%S")
            writer.writerow([ts, name, f"{prob:.3f}"])
        print(f"[LOG] Marked present: {name} ({prob:.3f})")

    def reset(self) -> None:
        """Manually reset the 'seen' set (e.g., new class session)."""
        self.seen.clear()


# ======================
# Runtime GUI application
# ======================
class RuntimeApp:
    """
    Opens the webcam, detects faces (HOG if available, else MTCNN), embeds with FaceNet,
    classifies with LogisticRegression, overlays results, and logs attendance once per session.
    """
    def __init__(self, models_dir: str, threshold: float = 0.60, camera_index: int = 0):
        self.models_dir = models_dir
        self.threshold = threshold
        self.camera_index = camera_index
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        # Load classifier and label classes
        # NOTE: We trained LogisticRegression; file name 'logreg.pkl' kept for compatibility.
        self.clf = load(os.path.join(models_dir, "logreg.pkl"))
        with open(os.path.join(models_dir, "label_encoder.json")) as f:
            self.classes: list[str] = json.load(f)["classes"]

        # Embedder (detector + embeddings)
        self.embedder = Embedder(device=self.device)

        # Attendance store
        self.attendance = AttendanceBook()

        # Camera setup
        self.cap = cv2.VideoCapture(self.camera_index)
        if not self.cap.isOpened():
            raise RuntimeError("Cannot open camera")

        # Tkinter GUI
        self.root = tk.Tk()
        self.root.title("FRAS - Facial Recognition Attendance System")

        # Video preview widget
        self.video_label = tk.Label(self.root)
        self.video_label.pack()

        # Status bar: shows names seen this session
        self.status_var = tk.StringVar(value="None")
        ttk.Label(self.root, textvariable=self.status_var).pack()

        # Controls
        ttk.Button(self.root, text="Reset Session", command=self.attendance.reset).pack()
        ttk.Button(self.root, text="Quit", command=self.close).pack()
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        # Inform which backend is active
        global DETECTOR_BACKEND
        if DETECTOR_BACKEND != 'hog':
            DETECTOR_BACKEND = 'mtcnn'
        print(f"[INFO] Using face backend: {DETECTOR_BACKEND}")

    # ---------- Prediction ----------
    def _predict_identity(self, emb: np.ndarray) -> tuple[str, float]:
        """
        Given a 512-D embedding, return (name, probability).
        If the top class probability is below threshold, return ("Unknown", prob).
        """
        probs = self.clf.predict_proba(emb.reshape(1, -1))[0]
        idx = int(np.argmax(probs))
        p = float(probs[idx])
        if p >= self.threshold:
            return self.classes[idx], p
        return "Unknown", p

    #  Main loop 
    def update(self) -> None:
        """Pull one frame -> detect -> embed -> classify -> draw -> schedule next frame."""
        ok, frame_bgr = self.cap.read()
        if not ok:
            self.video_label.after(10, self.update)
            return

        # Convert once for detector/embedding
        frame_rgb = bgr_to_rgb(frame_bgr)

        # 1) Detect faces in current frame
        boxes = self.embedder.detect_boxes_rgb(frame_rgb)  # list of (top, right, bottom, left)

        # 2) For each face, embed + classify + draw + log
        h, w = frame_rgb.shape[:2]
        for (top, right, bottom, left) in boxes:
            # Clamp boxes to image bounds to avoid slicing errors
            top = max(0, min(h, top))
            bottom = max(0, min(h, bottom))
            left = max(0, min(w, left))
            right = max(0, min(w, right))
            if bottom <= top or right <= left:
                continue

            # Crop face in RGB for embedding
            face_rgb = frame_rgb[top:bottom, left:right]
            emb = self.embedder.embed_rgb_crop(face_rgb)
            if emb is None:
                continue

            # Predict identity + probability
            name, prob = self._predict_identity(emb)

            # Draw overlay on BGR frame for display
            cv2.rectangle(frame_bgr, (left, top), (right, bottom), (0, 255, 0), 2)
            cv2.putText(
                frame_bgr,
                f"{name} ({prob:.2f})",
                (left, max(0, top - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
            )

            # Log attendance only for confident, non-Unknown predictions
            if name != "Unknown":
                self.attendance.log_once(name, prob)

        # 3) Push frame into Tkinter
        disp_rgba = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGBA)
        img = Image.fromarray(disp_rgba)
        imgtk = ImageTk.PhotoImage(image=img)    
        self.video_label.imgtk = imgtk            # keep a reference so it doesn't get GC'd
        self.video_label.configure(image=imgtk)

        # 4) Update status bar with names seen so far
        self.status_var.set(", ".join(sorted(self.attendance.seen.keys())) or "None")

        # 5) Schedule next frame
        self.video_label.after(10, self.update)

    def run(self) -> None:
        """Start GUI loop."""
        self.update()
        self.root.mainloop()

    def close(self) -> None:
        """Graceful shutdown."""
        try:
            self.cap.release()
        finally:
            self.root.destroy()


# ======================
# CLI entrypoint
# ======================
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "run"], required=True, help="train on dataset or run GUI")
    parser.add_argument("--dataset", type=str, help="Path to dataset dir (required for --mode train)")
    parser.add_argument("--out", type=str, default="models", help="Model output directory (training)")
    parser.add_argument("--models", type=str, default="models", help="Directory containing saved model (runtime)")
    parser.add_argument("--threshold", type=float, default=0.60, help="Min probability to accept a prediction")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index")

    # NEW: split + seed
    parser.add_argument("--val_split", type=float, default=0.20, help="Per-identity validation ratio for evaluation (e.g., 0.20)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible splits")

    args = parser.parse_args()

    if args.mode == "train":
        if not args.dataset:
            print("Error: --dataset is required for training")
            sys.exit(1)
        Trainer(dataset_dir=args.dataset, out_dir=args.out, device=None,
                val_split=args.val_split, seed=args.seed).run()
    else:
        RuntimeApp(models_dir=args.models, threshold=args.threshold, camera_index=args.camera).run()



if __name__ == "__main__":
    main()


# python3 main.py --mode run --models models --threshold 0.60 --camera 0

