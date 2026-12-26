import cv2
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

class FaceEngine:

    def __init__(self):
        self.detector = cv2.FaceDetectorYN.create(
            str(ROOT / "models" / "yunet.onnx"),
            "", (640, 360), 0.80, 0.3, 5000
        )

        self.recognizer = cv2.FaceRecognizerSF.create(
            str(ROOT / "models" / "sface.onnx"), ""
        )

    def detect(self, frame):
        h, w = frame.shape[:2]

        scale = min(1.0, 640.0 / w)

        small = cv2.resize(
            frame,
            (int(w * scale), int(h * scale))
        )

        sh, sw = small.shape[:2]

        self.detector.setInputSize((sw, sh))
        _, faces = self.detector.detect(small)

        if faces is None:
            return []

        faces = faces.copy()

        faces[:, 0:14:2] *= w / sw
        faces[:, 1:14:2] *= h / sh

        return faces

    def embedding(self, frame, face):
        aligned = self.recognizer.alignCrop(
            frame, face
        )

        vector = self.recognizer.feature(
            aligned
        ).flatten().astype(np.float32)

        norm = np.linalg.norm(vector)

        if norm < 1e-8 or not np.isfinite(norm):
            raise ValueError("Invalid face embedding")

        return vector / norm

    def identify(self, vector, records):
        if not records:
            return "UNKNOWN", None

        scores = {}

        for name, saved_vector in records:
            score = float(np.dot(vector, saved_vector))

            if name not in scores or score > scores[name]:
                scores[name] = score

        ranked = sorted(
            scores.items(),
            key=lambda item: item[1],
            reverse=True
        )

        name, score = ranked[0]

        if score < 0.45:
            return "UNKNOWN", score

        if len(ranked) > 1:
            if score - ranked[1][1] < 0.08:
                return "UNKNOWN", score

        return name, score
