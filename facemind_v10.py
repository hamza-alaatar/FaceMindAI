"""FaceMind AI v1.0: local, consent-based, guided enrollment prototype."""
import sys
import time
import threading
import argparse
import csv
from pathlib import Path
from collections import deque
try:
    import psutil
except ImportError:
    psutil = None
import cv2
import numpy as np
from PySide6.QtCore import Qt, QThread, QTimer, QRect
from PySide6.QtGui import QImage, QPixmap, QPainter, QPen, QColor, QFont, QFontMetrics, QIcon
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QLabel,
    QLineEdit, QCheckBox, QPushButton, QVBoxLayout, QHBoxLayout,
    QSizePolicy, QProgressBar, QDialog, QTableWidget, QTableWidgetItem,
    QHeaderView, QAbstractItemView, QMessageBox, QFrame, QScrollArea, QFileDialog, QComboBox, QSplashScreen)
import core.face_engine as engine_module
import database.face_store as store_module
from core.face_engine import FaceEngine
from database.face_store import FaceStore

# Frozen app keeps user data outside bundled code and models.
APP_ROOT = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent
ASSET_ROOT = Path(getattr(sys, "_MEIPASS", APP_ROOT)) / "assets"

def configure_paths(data_dir=None):
    engine_module.ROOT = APP_ROOT
    folder = Path(data_dir).expanduser().resolve() if data_dir else APP_ROOT / "database"
    folder.mkdir(parents=True, exist_ok=True)
    store_module.DB_PATH = folder / "faces.db"
    missing = [str(APP_ROOT / "models" / n) for n in ("yunet.onnx", "sface.onnx") if not (APP_ROOT / "models" / n).is_file()]
    if missing:
        raise FileNotFoundError("Model dosyası eksik:\n" + "\n".join(missing))
    return folder

POSES = ('Düz bak', 'Başını hafif sağa çevir', 'Başını hafif sola çevir',
         'Başını hafif yukarı kaldır', 'Başını hafif aşağı eğ',
         'Başını sağ omzuna doğru eğ', 'Başını sol omzuna doğru eğ')
PER_POSE = 3
# Relative, dimensionless landmark thresholds; not angles in degrees.
YAW_MIN = .14
PITCH_MIN = .06
ROLL_MIN = 18.0
ROLL_MAX = 55.0
STABLE_SECONDS = .45
TOTAL = len(POSES) * PER_POSE
DISTANCE_POSE = "Biraz uzaklaş ve düz bak (orta mesafe)"


def pose_metrics(face):
    """Estimate relative orientation from the five YuNet landmarks."""
    pts = np.asarray(face[4:14], dtype=np.float64).reshape(5, 2)
    left, right = sorted(pts[:2], key=lambda p: p[0])
    eyes = (left + right) / 2
    mouth = (pts[3] + pts[4]) / 2
    axis = right - left
    distance = float(np.linalg.norm(axis))
    if distance < 12 or not np.isfinite(pts).all():
        return None
    horizontal = axis / distance
    vertical = np.array([-horizontal[1], horizontal[0]])
    height = float(np.dot(mouth - eyes, vertical))
    if height < 12:
        return None
    yaw = float(np.dot(pts[2] - eyes, horizontal) / distance)
    pitch = float(np.dot(pts[2] - eyes, vertical) / height)
    if not (-.2 <= pitch <= 1.2):
        return None
    roll = float(np.degrees(np.arctan2(axis[1], axis[0])))
    return yaw, pitch, roll


def pose_matches(pose, metrics, baseline):
    if metrics is None:
        return False
    yaw, pitch, roll = metrics
    if pose == 0:
        # Frontal is an instructed calibration, with a symmetry check.
        return abs(yaw) <= .20 and .25 <= pitch <= .85 and abs(roll) <= 12
    if baseline is None:
        return False
    dy, dp, dr = np.asarray(metrics) - baseline
    if pose <= 4 and abs(dr) > 18:
        return False
    if pose == 1:  # Person's right, image left (unmirrored camera).
        return dy <= -YAW_MIN and abs(dp) <= .20
    if pose == 2:
        return dy >= YAW_MIN and abs(dp) <= .20
    if pose == 3:
        return dp <= -PITCH_MIN and abs(dy) <= .25
    if pose == 4:
        return dp >= PITCH_MIN and abs(dy) <= .25
    if pose == 5:  # Subject right, image left: eye axis rises to image right.
        return -ROLL_MAX <= dr <= -ROLL_MIN and abs(dy) <= .25 and abs(dp) <= .20
    if pose == 6:
        return ROLL_MIN <= dr <= ROLL_MAX and abs(dy) <= .25 and abs(dp) <= .20
    if pose == 7:
        return abs(dy) <= .16 and abs(dp) <= .12 and abs(dr) <= 12
    return False


def face_quality(frame, face):
    """Use native pixels, not an enlarged thumbnail, for quality checks."""
    face = np.asarray(face)
    if face.shape != (15,) or not np.isfinite(face).all():
        return False, 'Geçersiz yüz', 0., 0.
    h, w = frame.shape[:2]
    x, y, bw, bh = map(float, face[:4])
    eye = float(np.linalg.norm(face[4:6] - face[6:8]))
    x1, y1 = max(0, int(x)), max(0, int(y))
    x2, y2 = min(w, int(np.ceil(x+bw))), min(h, int(np.ceil(y+bh)))
    if min(x2-x1, y2-y1) < 48 or eye < 19:
        return False, 'Yüz küçük', eye, 0.
    roi = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    # Blur is measured before alignment / resizing, at the native pixel scale.
    sharp = float(cv2.Laplacian(roi, cv2.CV_32F).var())
    light = float(roi.mean())
    if not 25 <= light <= 235:
        return False, 'Işık uygun değil', eye, sharp
    if sharp < 15:
        return False, 'Bulanık yüz', eye, sharp
    return True, 'Uygun', eye, sharp


def merge_faces(primary, extra):
    """Prefer high-resolution landmarks for overlapping detections."""
    out = [np.asarray(f, dtype=np.float32).copy() for f in extra]
    for face in primary:
        if not any(box_iou(face, other) >= .35 for other in out):
            out.append(np.asarray(face, dtype=np.float32).copy())
    return out


class RollAwareDetector:
    """Try the original frame first, then compensate for in-plane head tilt.

    Fallback detections are mapped back to the original frame before SFace
    alignment. No face or identity is inferred from an old frame.
    """
    def __init__(self, engine):
        self.engine = engine
        self.preferred_angle = 40.0
        self.last_angle = 0.0
        self.last_scan = -1e9
        self.detail_until = 0.0
        self.mode = 'Normal algılama'

    def detect_width(self, frame, limit):
        h, w = frame.shape[:2]
        scale = min(1., limit / w)
        sw, sh = max(1, round(w*scale)), max(1, round(h*scale))
        img = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA) if (sw,sh) != (w,h) else frame
        self.engine.detector.setInputSize((sw, sh))
        _, faces = self.engine.detector.detect(img)
        if faces is None:
            return []
        faces = faces.copy()
        faces[:, 0:14:2] *= w/sw
        faces[:, 1:14:2] *= h/sh
        return faces

    @staticmethod
    def rotate(frame, angle):
        h, w = frame.shape[:2]
        matrix = cv2.getRotationMatrix2D((w / 2., h / 2.), angle, 1.)
        # Keep the entire source image, including faces near the edges.
        corners = np.array([[0., 0.], [w, 0.], [w, h], [0., h]], dtype=np.float64)
        transformed = cv2.transform(corners[None, :, :], matrix)[0]
        lower = np.floor(transformed.min(axis=0))
        upper = np.ceil(transformed.max(axis=0))
        matrix[:, 2] -= lower
        out_w, out_h = (upper - lower).astype(int)
        rotated = cv2.warpAffine(frame, matrix, (int(out_w), int(out_h)),
                                 flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        return rotated, cv2.invertAffineTransform(matrix)

    @staticmethod
    def restore(face, inverse, shape):
        result = np.asarray(face, dtype=np.float32).copy()
        if result.shape != (15,) or not np.isfinite(result).all():
            return None
        x, y, w, h = result[:4]
        if w <= 0 or h <= 0:
            return None
        corners = np.array([[x, y], [x+w, y], [x+w, y+h], [x, y+h]], dtype=np.float32)
        points = result[4:14].reshape(5, 2)
        mapped = cv2.transform(points[None, :, :], inverse)[0]
        bounds = cv2.transform(corners[None, :, :], inverse)[0]
        height, width = shape[:2]
        # Discard detections supported only by the padded/rotated background.
        if not ((mapped[:, 0] >= 0).all() and (mapped[:, 0] < width).all()
                and (mapped[:, 1] >= 0).all() and (mapped[:, 1] < height).all()):
            return None
        lo = np.maximum(bounds.min(axis=0), [0, 0])
        hi = np.minimum(bounds.max(axis=0), [width - 1, height - 1])
        if np.any(hi <= lo):
            return None
        result[:4] = [lo[0], lo[1], hi[0]-lo[0], hi[1]-lo[1]]
        result[4:14] = mapped.reshape(-1)
        return result

    def detect(self, frame):
        self.last_angle = 0.0
        self.mode = 'Normal algılama'
        now = time.monotonic()
        width = frame.shape[1]
        if width > 640 and now < self.detail_until:
            # One inference per frame during detail mode, not two.
            full_scan = now-self.last_scan >= .5
            direct = self.detect_width(frame, 1280 if full_scan else 960)
            if full_scan:
                self.last_scan = now
            self.mode = 'Detay taraması'
            if any(min(f[2], f[3]) < 110 for f in direct):
                self.detail_until = now + 1.2
        else:
            direct = self.detect_width(frame, 640)
            small = any(min(f[2], f[3]) < 110 for f in direct)
            # Periodically look for small faces even when a large face exists.
            if width > 640 and (small or now-self.last_scan >= .5):
                detail = self.detect_width(frame, 1280)
                self.last_scan = now
                direct = merge_faces(direct, detail)
                self.mode = 'Detay taraması'
                if any(min(f[2], f[3]) < 110 for f in direct):
                    self.detail_until = now + 1.2
        if len(direct):
            return direct
        for angle in (self.preferred_angle, -self.preferred_angle):
            rotated, inverse = self.rotate(frame, angle)
            found = self.detect_width(rotated, 800)
            restored = []
            for face in found:
                result = self.restore(face, inverse, frame.shape)
                if result is not None:
                    restored.append(result)
            if restored:
                self.preferred_angle = angle
                self.last_angle = angle
                self.mode = 'Döndürme desteği'
                return restored
        return []


class CameraWorker(QThread):
    def __init__(self, width=1280, height=720, target_fps=30):
        super().__init__()
        self.width, self.height, self.target_fps = width, height, target_fps
        self.lock = threading.Lock()
        self.latest = None
        self.problem = None

    def snapshot(self):
        with self.lock:
            return self.latest, self.problem

    def run(self):
        cap = None
        try:
            engine = FaceEngine()
            roll_detector = RollAwareDetector(engine)
            cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                raise RuntimeError('Kamera açılamadı.')
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.target_fps)
            seq, fps = 0, 0.0
            last = time.perf_counter()
            while not self.isInterruptionRequested():
                ok, frame = cap.read()
                captured_at = time.monotonic()
                if not ok:
                    raise RuntimeError('Kamera görüntüsü alınamadı.')
                t = time.perf_counter()
                faces = roll_detector.detect(frame)
                detections = []
                qualities = []
                for face in faces:
                    quality = face_quality(frame, face)
                    try:
                        vector = engine.embedding(frame, face) if quality[0] else None
                    except (cv2.error, ValueError):
                        vector = None
                    detections.append((face.copy(), vector))
                    qualities.append(quality)
                ms = (time.perf_counter() - t) * 1000
                now = time.perf_counter()
                rate = 1 / max(now - last, 1e-6)
                fps = rate if not fps else .9 * fps + .1 * rate
                last = now
                seq += 1
                # Only the newest frame is retained, avoiding a GUI event backlog.
                with self.lock:
                    self.latest = (seq, captured_at, frame, detections, fps, ms, roll_detector.last_angle, qualities, roll_detector.mode)
        except Exception as exc:
            with self.lock:
                self.problem = str(exc)
        finally:
            if cap is not None:
                cap.release()


def identify(vector, records):
    if vector is None or not records:
        return 'UNKNOWN', None
    scores = {}
    for name, saved in records:
        if saved.shape != vector.shape:
            continue
        score = float(np.dot(vector, saved))
        if np.isfinite(score):
            scores[name] = max(scores.get(name, -1.0), score)
    ranked = sorted(scores.items(), key=lambda p: p[1], reverse=True)
    if not ranked:
        return 'UNKNOWN', None
    name, score = ranked[0]
    if score < .45 or (len(ranked) > 1 and score - ranked[1][1] < .08):
        return 'UNKNOWN', score
    return name, score



class MemoryIndex:
    """Cached matrix for batched cosine comparisons, refreshed after DB changes."""
    def __init__(self, records):
        self.names = []
        vectors = []
        for name, vector in records:
            vector = np.asarray(vector, dtype=np.float32)
            if vector.shape != (128,) or not np.isfinite(vector).all():
                continue
            self.names.append(name)
            vectors.append(vector)
        self.matrix = np.ascontiguousarray(vectors, dtype=np.float32).reshape(-1, 128)

    def match_many(self, detections):
        results = [('UNKNOWN', None)] * len(detections)
        if not self.names:
            return results
        valid = [(i, v) for i, (_, v) in enumerate(detections)
                 if v is not None and v.shape == (128,) and np.isfinite(v).all()]
        if not valid:
            return results
        matrix = np.stack([v for _, v in valid]) @ self.matrix.T
        for (i, _), row in zip(valid, matrix):
            scores = {}
            for name, score in zip(self.names, row):
                score = float(score)
                if np.isfinite(score):
                    scores[name] = max(scores.get(name, -1.0), score)
            ranked = sorted(scores.items(), key=lambda p: p[1], reverse=True)
            if not ranked:
                continue
            name, score = ranked[0]
            if score < .45 or (len(ranked) > 1 and score - ranked[1][1] < .08):
                name = 'UNKNOWN'
            results[i] = name, score
        counts = {}
        for name, _ in results:
            if name != 'UNKNOWN':
                counts[name] = counts.get(name, 0) + 1
        return [('UNKNOWN', score) if counts.get(name, 0) > 1 else (name, score)
                for name, score in results]


def box_iou(a, b):
    ax, ay, aw, ah = map(float, a[:4])
    bx, by, bw, bh = map(float, b[:4])
    overlap = max(0., min(ax + aw, bx + bw) - max(ax, bx)) * max(0., min(ay + ah, by + bh) - max(ay, by))
    union = aw * ah + bw * bh - overlap
    return overlap / union if union > 0 else 0.


class FaceTracker:
    """Short-lived geometric tracks; IDs are not identity claims."""
    def __init__(self):
        self.tracks = {}
        self.next_id = 1

    def update(self, boxes, now):
        self.tracks = {i: t for i, t in self.tracks.items() if now - t['last'] <= .8}
        candidates = []
        for j, box in enumerate(boxes):
            for i, t in self.tracks.items():
                score = box_iou(box, t['box'])
                if score >= .25:
                    candidates.append((score, i, j))
        ids = [None] * len(boxes)
        used = set()
        for _, i, j in sorted(candidates, reverse=True):
            if i not in used and ids[j] is None:
                ids[j] = i
                used.add(i)
        for j, box in enumerate(boxes):
            if ids[j] is None:
                ids[j] = self.next_id
                self.next_id += 1
                self.tracks[ids[j]] = {'unknown_since': None, 'last': now}
            t = self.tracks[ids[j]]
            if now - t['last'] > .35:
                t['unknown_since'] = None
                t.pop('votes', None)
            t.update(box=tuple(box[:4]), last=now)
        # A missed detection interrupts the continuous unknown timer.
        for i, t in self.tracks.items():
            if i not in ids:
                t['unknown_since'] = None
                t.pop('votes', None)
        return ids

    def confirm(self, track_id, name, score, good, now):
        """Three agreeing observations in the last five; current evidence required."""
        t = self.tracks[track_id]
        votes = t.setdefault('votes', deque(maxlen=5))
        if not good:
            votes.clear()
            return 'UNKNOWN', score, 'quality'
        if votes and now - votes[-1][0] > .4:
            votes.clear()
        if name != 'UNKNOWN' and any(n not in ('UNKNOWN', name) for _, n in votes):
            votes.clear()
        votes.append((now, name))
        while votes and now-votes[0][0] > 1.0:
            votes.popleft()
        if name != 'UNKNOWN':
            if sum(n == name for _, n in votes) >= 3:
                return name, score, 'known'
            return 'UNKNOWN', score, 'pending'
        return 'UNKNOWN', score, 'unknown'

    def unknown_ready(self, track_id, is_unknown, now):
        t = self.tracks[track_id]
        if not is_unknown:
            t['unknown_since'] = None
            return False
        if t['unknown_since'] is None:
            t['unknown_since'] = now
        return now - t['unknown_since'] >= 1.5


# One manually scored observation per trial; no identity or image is exported.
TRIAL_OUTCOMES = {
    'known': ('correct', 'wrong_name', 'unknown', 'quality', 'pending', 'missed'),
    'unknown': ('rejected', 'false_accept', 'quality', 'pending', 'missed'),
}
TRIAL_LABELS = {
    'correct': 'Doğru isim', 'wrong_name': 'Yanlış isim',
    'unknown': 'Bilinmeyen olarak kaldı', 'quality': 'Düşük kalite',
    'pending': 'Doğrulanıyor', 'missed': 'Yüz algılanmadı',
    'rejected': 'Doğru biçimde bilinmeyen', 'false_accept': 'Yanlışlıkla kayıtlı isim',
}


def trial_summary(rows):
    known = [r for r in rows if r['expected'] == 'known']
    unknown = [r for r in rows if r['expected'] == 'unknown']
    correct = sum(r['outcome'] == 'correct' for r in known)
    rejected = sum(r['outcome'] == 'rejected' for r in unknown)
    wrong = sum(r['outcome'] == 'wrong_name' for r in known)
    false_accept = sum(r['outcome'] == 'false_accept' for r in unknown)
    return dict(total=len(rows), known=len(known), unknown=len(unknown),
                correct=correct, rejected=rejected, wrong=wrong, false_accept=false_accept,
                missed=sum(r['outcome'] == 'missed' for r in rows),
                quality=sum(r['outcome'] == 'quality' for r in rows),
                pending=sum(r['outcome'] == 'pending' for r in rows))


class FaceMind(QMainWindow):
    def __init__(self, width=1280, height=720, target_fps=30):
        super().__init__()
        self.setWindowTitle('FaceMind AI v1.0 | Görsel Hafıza')
        self.resize(1380, 850)
        self.setMinimumSize(920, 640)
        self.store = FaceStore()
        self.records = self.store.load()
        self.index = MemoryIndex(self.records)
        self.person = None
        self.poses = POSES
        self.total = TOTAL
        self.samples = []
        self.pose = 0
        self.collecting = False
        self.manual_pitch = False
        self.used_manual = False
        self.next_capture = 0.0
        self.stable_since = None
        self.baseline = None
        self.front_metrics = []
        self.last_seq = -1
        self.camera_failed = False
        self.tracker = FaceTracker()
        self.last_stats_update = 0.0
        self.telemetry = deque(maxlen=240)
        self.trials = []
        self.evaluation_dialog = None
        self.observation = None
        self.last_trial_seq = -1
        self.telemetry_start = time.monotonic()
        self.process = psutil.Process() if psutil else None
        if self.process:
            self.process.cpu_percent(None)

        root = QWidget()
        self.setCentralWidget(root)
        main = QVBoxLayout(root)
        main.setContentsMargins(18, 15, 18, 12)
        main.setSpacing(12)
        top = QHBoxLayout()
        logo = QLabel()
        logo.setFixedSize(60, 60)
        logo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        logo_pix = QPixmap(str(ASSET_ROOT / "facemind.png"))
        if not logo_pix.isNull():
            logo.setPixmap(logo_pix.scaled(56, 56, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
            top.addWidget(logo)
        brand = QVBoxLayout()
        header = QLabel('FACEMIND AI')
        header.setObjectName('header')
        brand.addWidget(header)
        subtitle = QLabel('GÖRSEL HAFIZA  /  GERÇEK ZAMANLI GÖRÜNTÜ İŞLEME')
        subtitle.setObjectName('muted')
        brand.addWidget(subtitle)
        top.addLayout(brand, 1)
        self.stats = QLabel('Kamera başlatılıyor…')
        self.stats.setObjectName('status')
        self.stats.setTextFormat(Qt.TextFormat.PlainText)
        self.stats.setWordWrap(True)
        top.addWidget(self.stats)
        perf = QPushButton('Performans')
        perf.clicked.connect(self.show_performance)
        top.addWidget(perf)
        evaluate = QPushButton('Doğruluk testi')
        evaluate.clicked.connect(self.show_evaluation)
        top.addWidget(evaluate)
        about = QPushButton('Hakkında')
        about.clicked.connect(self.show_about)
        top.addWidget(about)
        main.addLayout(top)

        cards = QHBoxLayout()
        self.metrics = {}
        for key, title, initial in [('fps', 'İŞLENEN KARE / SN', '—'),
                ('ai', 'MODEL İŞLEM SÜRESİ', '—'), ('faces', 'CANLI YÜZ', '0'),
                ('known', 'TANINAN YÜZ', '0'), ('memory', 'KAYITLI KİŞİ', '—')]:
            card = QFrame()
            card.setObjectName('metricCard')
            layout = QVBoxLayout(card)
            layout.setContentsMargins(12, 8, 12, 9)
            layout.setSpacing(3)
            caption = QLabel(title)
            caption.setObjectName('metricCaption')
            value = QLabel(initial)
            value.setObjectName('metricValue')
            layout.addWidget(caption)
            layout.addWidget(value)
            self.metrics[key] = value
            cards.addWidget(card, 1)
        main.addLayout(cards)

        body = QHBoxLayout()
        body.setSpacing(12)
        main.addLayout(body, 1)
        video_panel = QFrame()
        video_panel.setObjectName('panel')
        video_layout = QVBoxLayout(video_panel)
        video_layout.setContentsMargins(10, 10, 10, 10)
        video_top = QHBoxLayout()
        video_title = QLabel('01  /  CANLI KAMERA')
        video_title.setObjectName('section')
        video_top.addWidget(video_title)
        video_top.addStretch()
        self.landmarks = QCheckBox('Yüz noktaları')
        self.landmarks.setChecked(True)
        video_top.addWidget(self.landmarks)
        video_layout.addLayout(video_top)
        self.video = QLabel('Kamera bekleniyor')
        self.video.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.video.setMinimumSize(320, 240)
        self.video.setObjectName('video')
        video_layout.addWidget(self.video, 1)
        self.video_info = QLabel('Çözünürlük bekleniyor  •  Yeşil: tanınan  /  Sarı: bilinmeyen')
        self.video_info.setObjectName('muted')
        self.video_info.setWordWrap(True)
        video_layout.addWidget(self.video_info)
        body.addWidget(video_panel, 1)

        panel = QWidget()
        panel.setObjectName('panel')
        side = QVBoxLayout(panel)
        side.setContentsMargins(12, 12, 12, 12)
        side.setSpacing(9)
        scroll = QScrollArea()
        scroll.setObjectName('sideScroll')
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(340)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(panel)
        body.addWidget(scroll)
        title = QLabel('02  /  KİŞİ ÖĞRENME')
        title.setObjectName('section')
        side.addWidget(title)
        self.memory = QLabel()
        side.addWidget(self.memory)
        self.manage_btn = QPushButton('Kayıtlı kişileri yönet')
        self.manage_btn.clicked.connect(self.manage_people)
        side.addWidget(self.manage_btn)
        self.update_memory()
        self.unknown = QLabel('Yüz bekleniyor…')
        self.unknown.setWordWrap(True)
        self.unknown.setObjectName('notice')
        self.unknown.setTextFormat(Qt.TextFormat.PlainText)
        side.addWidget(self.unknown)
        self.name = QLineEdit()
        self.name.setPlaceholderText('Kişinin adı')
        self.name.setMaxLength(80)
        side.addWidget(self.name)
        self.consent = QCheckBox('Kişinin açık izni alındı')
        side.addWidget(self.consent)
        privacy = QLabel('Yüz fotoğrafı saklanmaz. Ad ve biyometrik özellik vektörleri bu bilgisayarda saklanır. Aynı ad mevcutsa örnekler o kayda eklenir.')
        privacy.setWordWrap(True)
        privacy.setObjectName('muted')
        side.addWidget(privacy)
        self.distance_option = QCheckBox('Orta mesafe örneği ekle (+3)')
        self.distance_option.setToolTip('Yedi açıdan sonra biraz uzaklaşarak üç ek örnek alınır.')
        side.addWidget(self.distance_option)
        self.begin_btn = QPushButton('Öğrenmeyi başlat')
        self.begin_btn.setObjectName('primary')
        self.begin_btn.clicked.connect(self.begin)
        side.addWidget(self.begin_btn)
        self.instruction = QLabel('İsim ve izin ile başlayın.')
        self.instruction.setWordWrap(True)
        self.instruction.setMinimumHeight(66)
        self.instruction.setObjectName('section')
        side.addWidget(self.instruction)
        self.progress = QProgressBar()
        self.progress.setRange(0, TOTAL)
        self.progress.setFormat('%v / %m örnek')
        side.addWidget(self.progress)
        self.capture_btn = QPushButton('Örnekleri al')
        self.capture_btn.setEnabled(False)
        self.capture_btn.clicked.connect(self.capture_or_save)
        side.addWidget(self.capture_btn)
        self.cancel_btn = QPushButton('İptal et (kaydetme)')
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self.cancel)
        side.addWidget(self.cancel_btn)
        self.pose_status = QLabel('Açı ölçümü: bekleniyor')
        self.pose_status.setWordWrap(True)
        side.addWidget(self.pose_status)
        self.feedback = QLabel('7 açı × 3 örnek; isteğe bağlı 3 orta mesafe örneği. Yukarı/aşağı elle onaylanabilir.')
        self.feedback.setWordWrap(True)
        self.feedback.setTextFormat(Qt.TextFormat.PlainText)
        side.addWidget(self.feedback)
        side.addStretch()
        footer = QLabel('FACEMIND  v1.0    •    Yerel SQLite hafıza    •    İzinli kayıt    •    CPU / OpenCV DNN    •    Sunum sürümü')
        footer.setObjectName('muted')
        main.addWidget(footer)
        self.worker = CameraWorker(width, height, target_fps)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.worker.start()
        self.timer.start(30)

    def show_about(self):
        QMessageBox.information(self, "FaceMind AI v1.0",
            "FaceMind AI | Görsel Hafıza\nYZM 309 - Görüntü İşleme\n\n"
            "YuNet + SFace + SQLite + PySide6\n"
            "Yerel, izinli yüz kaydı ve tanıma prototipi.\n"
            "Canlılık kontrolü veya şifreli biyometrik depo yoktur.\n"
            "Güvenlik ve erişim kontrolü için tasarlanmamıştır.")

    def update_memory(self):
        count = len({n for n, _ in self.records})
        self.memory.setText(f'Hafıza: {count} kişi / {len(self.records)} örnek')
        self.metrics['memory'].setText(str(count))
        self.index = MemoryIndex(self.records)
        if hasattr(self, "tracker"):
            self.tracker = FaceTracker()

    def manage_people(self):
        if self.person is not None:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle('FaceMind AI | Kişi yönetimi')
        dialog.resize(520, 400)
        layout = QVBoxLayout(dialog)
        heading = QLabel('GÖRSEL HAFIZA / KAYITLI KİŞİLER')
        heading.setObjectName('section')
        layout.addWidget(heading)
        table = QTableWidget(0, 2)
        table.setHorizontalHeaderLabels(['Kişi', 'Örnek sayısı'])
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        layout.addWidget(table)
        note = QLabel('Silme işlemi seçilen kişinin tüm kayıtlı yüz vektörlerini bu veri tabanından kaldırır. Yedekleri etkilemez.')
        note.setWordWrap(True)
        layout.addWidget(note)
        delete = QPushButton('Seçilen kişiyi sil')
        delete.setEnabled(False)
        layout.addWidget(delete)
        close = QPushButton('Kapat')
        close.clicked.connect(dialog.accept)
        layout.addWidget(close)

        def refresh():
            counts = {}
            for name, _ in self.records:
                counts[name] = counts.get(name, 0) + 1
            table.setRowCount(0)
            for name, count in sorted(counts.items(), key=lambda p: p[0].casefold()):
                row = table.rowCount()
                table.insertRow(row)
                table.setItem(row, 0, QTableWidgetItem(name))
                table.setItem(row, 1, QTableWidgetItem(str(count)))
            table.clearSelection()
            delete.setEnabled(False)

        def remove():
            row = table.currentRow()
            if row < 0 or not table.selectedItems():
                return
            name = table.item(row, 0).text()
            answer = QMessageBox.question(dialog, 'Silme onayı',
                f'{name} adlı kişinin tüm yüz örnekleri silinsin mi?',
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No)
            if answer != QMessageBox.StandardButton.Yes:
                return
            try:
                self.store.delete(name)
                self.records = self.store.load()
            except Exception as exc:
                QMessageBox.critical(dialog, 'Veri tabanı hatası', str(exc))
                return
            self.tracker = FaceTracker()
            self.update_memory()
            refresh()

        table.itemSelectionChanged.connect(lambda: delete.setEnabled(bool(table.selectedItems())))
        delete.clicked.connect(remove)
        refresh()
        dialog.exec()

    def begin(self):
        name = self.name.text().strip()
        if not name or name.upper() == 'UNKNOWN':
            self.feedback.setText('Geçerli bir isim girin.')
            return
        if not self.consent.isChecked():
            self.feedback.setText('Kişinin izni olmadan kayıt yapılamaz.')
            return
        if self.camera_failed:
            return
        self.person = name
        self.poses = POSES + ((DISTANCE_POSE,) if self.distance_option.isChecked() else ())
        self.total = len(self.poses) * PER_POSE
        self.progress.setRange(0, self.total)
        self.distance_option.setEnabled(False)
        self.used_manual = False
        self.samples = []
        self.baseline = None
        self.front_metrics = []
        self.stable_since = None
        self.pose = 0
        self.collecting = False
        self.progress.setValue(0)
        self.name.setEnabled(False)
        self.consent.setEnabled(False)
        self.begin_btn.setEnabled(False)
        self.manage_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.show_pose()

    def show_pose(self):
        self.manual_pitch = False
        self.capture_btn.setEnabled(True)
        if self.pose == len(self.poses):
            self.instruction.setText(f'{self.total} örnek hazır. Kaydet veya iptal et.')
            self.capture_btn.setText(f'{self.total} örneği kaydet')
            self.feedback.setText('Henüz hiçbir örnek diske yazılmadı.' + (' Bazı açılar elle onaylandı.' if self.used_manual else ''))
        else:
            self.instruction.setText(f'{self.pose + 1}/{len(self.poses)} · {self.poses[self.pose]}')
            self.capture_btn.setEnabled(self.pose in (3, 4))
            self.capture_btn.setText('Bu açıyı elle onayla' if self.pose in (3, 4) else 'Otomatik örnek alınıyor')
            self.collecting = True
            self.stable_since = None
            self.next_capture = time.monotonic()
            self.feedback.setText('İstenen yöne bak ve pozunu koru.')

    def capture_or_save(self):
        if self.person is None:
            return
        if self.collecting:
            if self.pose in (3, 4) and not self.manual_pitch:
                self.manual_pitch = True
                self.used_manual = True
                self.stable_since = None
                self.next_capture = time.monotonic()
                self.capture_btn.setEnabled(False)
                self.capture_btn.setText('Elle onaylı açı: örnek alınıyor')
                self.feedback.setText('Bu açıyı siz onayladınız. Başınızı sabit tutun.')
            return
        if self.pose == len(self.poses):
            if len(self.samples) != self.total:
                return
            try:
                rows = [(self.person, np.asarray(v, dtype=np.float32).tobytes()) for v in self.samples]
                # Commit the complete enrollment atomically.
                with self.store.conn:
                    self.store.conn.executemany('INSERT INTO faces (name, embedding) VALUES (?, ?)', rows)
            except Exception as exc:
                self.feedback.setText(f'Kayıt hatası: {exc}')
                return
            self.records = self.store.load()
            self.update_memory()
            name = self.person
            manual = self.used_manual
            self.reset()
            self.feedback.setText(f'{name}: {self.total} örnek kaydedildi.' + (' Bazı açılar elle onaylandı.' if manual else ''))
            return
        self.collecting = True
        self.next_capture = time.monotonic()
        self.capture_btn.setEnabled(False)
        self.feedback.setText('Örnekler alınıyor…')

    def collect(self, captured_at, detections, qualities):
        if not self.collecting:
            return
        if len(detections) != 1:
            self.stable_since = None
            self.feedback.setText('Kayıt için kamerada yalnızca bir yüz bulunmalı.')
            return
        face, vector = detections[0]
        good, reason, eye, sharp = qualities[0]
        # Distance samples must retain adequate native detail and be smaller
        # than the normal enrollment size; no relaxed identity threshold.
        if self.pose == 7 and (not 22 <= eye <= 55 or not 55 <= min(face[2],face[3]) <= 150):
            self.stable_since = None
            self.feedback.setText('Orta mesafe: biraz yaklaşın veya uzaklaşın. Hedef göz arası 22–55 px; mevcut %.0f px.' % eye)
            return
        if not good or vector is None or min(face[2], face[3]) < (55 if self.pose == 7 else 90) or face[14] < .85:
            self.stable_since = None
            self.feedback.setText(f'Yüz yeterince net değil: {reason}. Kameraya yaklaşın veya açıyı azaltın.')
            return
        if self.samples and float(np.dot(self.samples[0], vector)) < .30:
            self.stable_since = None
            self.feedback.setText('Yüz önceki örnekten çok farklı. Aynı kişi daha hafif açıyla baksın.')
            return
        metrics = pose_metrics(face)
        if not self.manual_pitch and not pose_matches(self.pose, metrics, self.baseline):
            self.stable_since = None
            self.feedback.setText('Açı henüz uygun değil. Gösterilen yöne bakın.' + (' Doğru pozdaysanız elle onaylayabilirsiniz.' if self.pose in (3, 4) else ''))
            return
        if self.stable_since is None:
            self.stable_since = captured_at
        if captured_at < self.next_capture or captured_at - self.stable_since < STABLE_SECONDS:
            self.feedback.setText('Elle onaylı açı. Başınızı sabit tutun…' if self.manual_pitch else 'Açı uygun. Başınızı sabit tutun…')
            return
        self.samples.append(vector.copy())
        if self.pose == 0:
            self.front_metrics.append(metrics)
        self.progress.setValue(len(self.samples))
        self.next_capture = captured_at + .40
        self.feedback.setText(f'Alınan örnek: {len(self.samples)}/{self.total}' + (' (elle onaylı açı)' if self.manual_pitch else ''))
        if len(self.samples) == (self.pose + 1) * PER_POSE:
            if self.pose == 0:
                self.baseline = np.mean(self.front_metrics, axis=0)
            self.collecting = False
            self.pose += 1
            self.show_pose()

    def reset(self):
        self.manual_pitch = False
        self.person = None
        self.samples = []
        self.pose = 0
        self.baseline = None
        self.front_metrics = []
        self.stable_since = None
        self.collecting = False
        self.progress.setValue(0)
        self.distance_option.setEnabled(True)
        self.name.clear()
        self.name.setEnabled(True)
        self.consent.setChecked(False)
        self.consent.setEnabled(True)
        self.begin_btn.setEnabled(not self.camera_failed)
        self.manage_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.capture_btn.setEnabled(False)
        self.capture_btn.setText('Örnekleri al')
        self.instruction.setText('İsim ve izin ile başlayın.')

    def cancel(self):
        self.reset()
        self.feedback.setText('Öğrenme iptal edildi. Yeni örnek kaydedilmedi.')

    def tick(self):
        packet, error = self.worker.snapshot()
        if error:
            self.camera_failed = True
            self.observation = None
            self.stats.setText(f'Kamera / model hatası: {error}')
            for key in ('fps', 'ai', 'faces', 'known'):
                self.metrics[key].setText('—')
            self.video.clear()
            self.video.setText('Kamera bağlantısı kesildi')
            self.begin_btn.setEnabled(False)
            if self.pose != len(self.poses):
                self.capture_btn.setEnabled(False)
                self.collecting = False
            return
        if packet is None or packet[0] == self.last_seq:
            return
        seq, captured_at, frame, detections, fps, ms, fallback_angle, qualities, detection_mode = packet
        self.last_seq = seq
        if len(detections) == 1:
            metrics = pose_metrics(detections[0][0])
        else:
            metrics = None
        if metrics is None:
            self.pose_status.setText('Açı ölçümü: tek ve net yüz gerekli')
        elif self.baseline is None:
            self.pose_status.setText(f'Açı indeksi: Y {metrics[0]:+.2f} | P {metrics[1]:.2f} | R {metrics[2]:+.0f}°')
        else:
            dy, dp, dr = np.asarray(metrics) - self.baseline
            targets = {3: 'P ≤ -0.06', 4: 'P ≥ +0.06', 5: 'R ≤ -18°', 6: 'R ≥ +18°'}
            target = ' | Hedef ' + targets[self.pose] if self.collecting and self.pose in targets else ''
            self.pose_status.setText(f'Göreli açı: Y {dy:+.2f} | P {dp:+.2f} | R {dr:+.0f}°' + target)
        self.collect(captured_at, detections, qualities)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        image = QImage(rgb.data, w, h, int(rgb.strides[0]), QImage.Format.Format_RGB888).copy()
        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setFont(QFont('Segoe UI', 13, QFont.Weight.DemiBold))
        unknown_count = 0
        quality_count = 0
        pending_count = 0
        known_count = 0
        ready_ids = []
        track_ids = self.tracker.update([face for face, _ in detections], captured_at)
        try:
            matches = self.index.match_many(detections)
            for track_id, (face, vector), (name, score), quality in zip(track_ids, detections, matches, qualities):
                good, reason, eye, sharp = quality
                name, score, state = self.tracker.confirm(track_id, name, score, good and vector is not None, captured_at)
                known = state == 'known'
                known_count += int(known)
                unknown_count += int(state == 'unknown')
                quality_count += int(state == 'quality')
                pending_count += int(state == 'pending')
                if self.tracker.unknown_ready(track_id, state == 'unknown', captured_at):
                    ready_ids.append(track_id)
                color = QColor('#56e6a0' if known else '#9aacc2' if state == 'quality' else '#73d8ff' if state == 'pending' else '#ffc45a')
                painter.setPen(QPen(color, 2))
                x, y, fw, fh = map(int, face[:4])
                # Corner brackets preserve more of the camera image.
                length = max(5, min(24, fw // 4, fh // 4))
                for px, py, dx, dy in ((x,y,1,1),(x+fw,y,-1,1),(x,y+fh,1,-1),(x+fw,y+fh,-1,-1)):
                    painter.drawLine(px, py, px+dx*length, py)
                    painter.drawLine(px, py, px, py+dy*length)
                label = f'#{track_id} | ' + (name if known else reason if state == 'quality' and not good else 'Ölçüm yok' if state == 'quality' else 'Doğrulanıyor' if state == 'pending' else 'Bilinmeyen')
                if score is not None and state != 'quality':
                    label += f' | SIM {score:.3f}'
                label += f' | {eye:.0f}px'
                fm = QFontMetrics(painter.font())
                label = fm.elidedText(label, Qt.TextElideMode.ElideRight, max(30, w - 14))
                tw = fm.horizontalAdvance(label) + 12
                th = fm.height() + 8
                tx = max(0, min(x, w - tw))
                ty = max(0, min(y - th - 4, h - th))
                painter.fillRect(QRect(tx, ty, tw, th), QColor('#10231e' if known else '#34260f'))
                painter.drawText(tx + 6, ty + 4 + fm.ascent(), label)
                if self.landmarks.isChecked():
                    painter.setPen(QPen(QColor('#40d7ff'), 5))
                    for px, py in face[4:14].astype(int).reshape(5, 2):
                        painter.drawPoint(int(px), int(py))
        finally:
            painter.end()
        self.video.setPixmap(QPixmap.fromImage(image).scaled(
            self.video.size(), Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation))
        # Update numeric telemetry at 4 Hz to avoid unnecessary layout churn.
        if captured_at - self.last_stats_update >= .25:
            self.last_stats_update = captured_at
            self.stats.setText('● KAMERA AKTİF  |  YEREL MOD')
            self.metrics['fps'].setText(f'{fps:.1f}')
            self.metrics['ai'].setText(f'{ms:.1f} ms')
            self.video_info.setText(f'{w} × {h} piksel  •  {unknown_count} bilinmeyen  •  {quality_count} düşük kalite  •  {detection_mode}')
            cpu = ram = None
            if self.process:
                try:
                    cpu = self.process.cpu_percent(None) / (psutil.cpu_count() or 1)
                    ram = self.process.memory_info().rss / 1048576
                except psutil.Error:
                    pass
            self.telemetry.append((captured_at - self.telemetry_start, fps, ms, cpu, ram, len(detections), bool(fallback_angle)))
        self.observation = dict(seq=seq, captured_at=captured_at, faces=len(detections), known=known_count, unknown=unknown_count, quality=quality_count, pending=pending_count, fps=float(fps), ms=float(ms), width=w, height=h, mode=detection_mode)
        self.metrics['faces'].setText(str(len(detections)))
        self.metrics['known'].setText(str(known_count))
        if self.person is not None:
            self.unknown.setText('Öğrenme oturumu aktif.')
        elif ready_ids:
            self.unknown.setText(f'{len(ready_ids)} bilinmeyen yüz kararlı. Bu kişi kim? ' +
                ('Kayıt için kamerada yalnızca bir kişi kalmalı.' if len(detections) != 1 else 'İzin alarak öğrenmeyi başlatabilirsiniz.'))
        elif unknown_count:
            self.unknown.setText('Bilinmeyen yüz kontrol ediliyor…')
        elif quality_count:
            self.unknown.setText('Bazı yüzler çok küçük, bulanık veya karanlık. Daha yakına gelin.')
        elif pending_count:
            self.unknown.setText('Kimlik birkaç kare üzerinden doğrulanıyor…')
        else:
            self.unknown.setText('Kayıtlı yüz algılandı.' if detections else 'Yüz bekleniyor…')

    def show_evaluation(self):
        if self.evaluation_dialog is not None:
            self.evaluation_dialog.show()
            self.evaluation_dialog.raise_()
            self.evaluation_dialog.activateWindow()
            return
        dialog = QDialog(self)
        self.evaluation_dialog = dialog
        dialog.setWindowTitle('FaceMind AI | Kontrollü doğruluk değerlendirmesi')
        dialog.resize(550, 510)
        layout = QVBoxLayout(dialog)
        intro = QLabel('Her denemede kamerada yalnızca bir gönüllü kişi olsun. Beklenen kayıt durumunu ve mesafeyi seçin. Yaklaşık 2 saniye bekleyin; kameradaki sonucu kendiniz kontrol edip işaretleyin. Sonraki deneme için kişi kameradan çıkıp tekrar girsin.')
        intro.setWordWrap(True)
        layout.addWidget(intro)
        expected = QComboBox()
        expected.addItem('Kayıtlı gönüllü', 'known')
        expected.addItem('Kayıtlı olmayan gönüllü', 'unknown')
        distance = QComboBox()
        for label, value in [('Yakın (yaklaşık 0,5 m)', '0.5'), ('1 metre', '1'), ('2 metre', '2'), ('3 metre', '3')]:
            distance.addItem(label, value)
        pose = QComboBox()
        for label, value in [('Düz', 'front'), ('Sağ / sol dönüş', 'yaw'), ('Yukarı / aşağı', 'pitch'), ('Yana eğik', 'roll')]:
            pose.addItem(label, value)
        outcome = QComboBox()
        for title, field in [('Beklenen durum', expected), ('Yaklaşık mesafe (elle ölçülür)', distance), ('Baş yönü', pose), ('Ekranda gözlenen sonuç', outcome)]:
            row = QHBoxLayout()
            row.addWidget(QLabel(title), 1)
            row.addWidget(field, 1)
            layout.addLayout(row)
        def set_outcomes():
            outcome.clear()
            for key in TRIAL_OUTCOMES[expected.currentData()]:
                outcome.addItem(TRIAL_LABELS[key], key)
            outcome.setCurrentIndex(-1)
        expected.currentIndexChanged.connect(set_outcomes)
        set_outcomes()
        live = QLabel('Kamera verisi bekleniyor…')
        live.setWordWrap(True)
        layout.addWidget(live)
        add = QPushButton('Gözlemi kaydet')
        add.setObjectName('primary')
        layout.addWidget(add)
        summary = QLabel()
        summary.setWordWrap(True)
        layout.addWidget(summary)
        info = QLabel('Sonuçlar elle etiketlenir; bağımsız test verisi veya otomatik doğruluk kanıtı değildir. Belirsiz, düşük kaliteli ve kaçırılmış yüzler de paydada tutulur. Kişi adı, yüz vektörü veya görüntü kaydedilmez.')
        info.setWordWrap(True)
        info.setObjectName('muted')
        layout.addWidget(info)
        buttons = QHBoxLayout()
        undo = QPushButton('Son gözlemi geri al')
        export = QPushButton('Test CSV kaydet')
        buttons.addWidget(undo)
        buttons.addWidget(export)
        layout.addLayout(buttons)
        layout.addStretch()
        def rate(n, d):
            return f'%{100*n/d:.1f} ({n}/{d})' if d else '—'
        def refresh():
            o = self.observation
            if o is not None and time.monotonic() - o['captured_at'] <= 1.5 and self.person is None:
                live.setText(f"Canlı: {o['faces']} yüz | {o['known']} tanınan | {o['fps']:.1f} FPS | {o['ms']:.1f} ms")
            else:
                live.setText('Güncel kamera verisi yok veya öğrenme aktif.')
            a = trial_summary(self.trials)
            summary.setText(f"Toplam deneme: {a['total']}\n"
                            f"Kayıtlı kişide doğru isim: {rate(a['correct'], a['known'])}\n"
                            f"Kayıtsız kişide doğru bilinmeyen: {rate(a['rejected'], a['unknown'])}\n"
                            f"Kayıtsız kişiye yanlış isim: {rate(a['false_accept'], a['unknown'])}\n"
                            f"Kayıtlı kişiye yanlış isim: {a['wrong']} | Kaçırılan: {a['missed']} | Düşük kalite: {a['quality']} | Bekliyor: {a['pending']}")
            undo.setEnabled(bool(self.trials))
            export.setEnabled(bool(self.trials))
        def record():
            o = self.observation
            result = outcome.currentData()
            if result is None:
                QMessageBox.information(dialog, 'Test', 'Önce gözlenen sonucu seçin.')
                return
            if o is None or time.monotonic() - o['captured_at'] > 1.5 or self.person is not None:
                QMessageBox.warning(dialog, 'Test', 'Güncel kamera görüntüsü gerekli; öğrenme sırasında test yapılamaz.')
                return
            if o['seq'] == self.last_trial_seq or o['faces'] > 1:
                QMessageBox.warning(dialog, 'Test', 'Yeni bir kare ve tek gönüllü gerekli.')
                return
            if (o['faces'] == 0) != (result == 'missed'):
                QMessageBox.warning(dialog, 'Test', 'Seçilen sonuç ile algılanan yüz sayısı uyuşmuyor. Tekrar gözlemleyin.')
                return
            # Human checks actual name; system only checks observable state.
            state_key = {'correct':'known', 'wrong_name':'known', 'false_accept':'known',
                         'unknown':'unknown', 'rejected':'unknown', 'quality':'quality', 'pending':'pending'}.get(result)
            if state_key and o[state_key] != 1:
                QMessageBox.warning(dialog, 'Test', 'Seçilen durum canlı sistem çıktısıyla uyuşmuyor. Tekrar gözlemleyin.')
                return
            self.trials.append(dict(trial=len(self.trials)+1, expected=expected.currentData(),
                                    distance_m=distance.currentData(), pose=pose.currentData(), outcome=result,
                                    detected_faces=o['faces'], fps=round(o['fps'],2), model_ms=round(o['ms'],2),
                                    width=o['width'], height=o['height'], detection_mode=o['mode']))
            self.last_trial_seq = o['seq']
            outcome.setCurrentIndex(-1)
            refresh()
        def remove():
            if self.trials:
                self.trials.pop()
                refresh()
        def save():
            if not self.trials:
                return
            path, _ = QFileDialog.getSaveFileName(dialog, 'Test verisi', 'facemind_accuracy_trials.csv', 'CSV (*.csv)')
            if not path:
                return
            try:
                with open(path, 'w', encoding='utf-8-sig', newline='') as f:
                    writer = csv.DictWriter(f, fieldnames=list(self.trials[0]))
                    writer.writeheader()
                    writer.writerows(self.trials)
                QMessageBox.information(dialog, 'Test', 'Gözlemler CSV olarak kaydedildi.')
            except OSError as exc:
                QMessageBox.warning(dialog, 'Hata', str(exc))
        add.clicked.connect(record)
        undo.clicked.connect(remove)
        export.clicked.connect(save)
        timer = QTimer(dialog)
        timer.timeout.connect(refresh)
        timer.start(400)
        def closed(_result):
            timer.stop()
            self.evaluation_dialog = None
            dialog.deleteLater()
        dialog.finished.connect(closed)
        refresh()
        dialog.show()

    def show_performance(self):
        dialog = QDialog(self)
        dialog.setWindowTitle('FaceMind AI | Performans')
        dialog.resize(680, 450)
        layout = QVBoxLayout(dialog)
        summary = QLabel()
        summary.setWordWrap(True)
        layout.addWidget(summary)
        plot = PerformancePlot(self.telemetry)
        layout.addWidget(plot, 1)
        note = QLabel('Son 240 ölçüm (yaklaşık 1 dakika). FPS işlenen kare hızıdır. CPU toplam mantıksal işlemci kapasitesine göre normalize edilir; RAM süreç RSS değeridir. Kimlik doğruluğunu ölçmez.')
        note.setWordWrap(True)
        layout.addWidget(note)
        export = QPushButton('Anonim performans CSV kaydet')
        layout.addWidget(export)
        def save_csv():
            path, _ = QFileDialog.getSaveFileName(dialog, 'Performans verisi', 'facemind_performance.csv', 'CSV (*.csv)')
            if not path:
                return
            try:
                with open(path, 'w', encoding='utf-8-sig', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(('elapsed_s','processed_fps','model_ms','process_cpu_pct_total','rss_mib','face_count','rotation_fallback'))
                    for t, fps, ms, cpu, ram, count, fallback in self.telemetry:
                        writer.writerow((round(t, 3), round(fps, 2), round(ms, 2), cpu, ram, count, int(fallback)))
                QMessageBox.information(dialog, 'Performans', 'CSV kaydedildi. İsim ve yüz vektörü içermez.')
            except OSError as exc:
                QMessageBox.warning(dialog, 'Hata', str(exc))
        export.clicked.connect(save_csv)
        def refresh():
            if self.telemetry:
                a = np.asarray([(r[1], r[2]) for r in self.telemetry])
                r = self.telemetry[-1]
                resources = 'CPU/RAM: psutil yok veya ölçüm alınamadı' if r[3] is None or r[4] is None else f'CPU: %{r[3]:.1f} | RAM: {r[4]:.0f} MiB'
                summary.setText(f'Ortalama FPS: {a[:,0].mean():.1f} | Ortalama model: {a[:,1].mean():.1f} ms | P95 model: {np.percentile(a[:,1],95):.1f} ms\n{resources} | Ölçüm: {len(a)}')
            else:
                summary.setText('Ölçüm bekleniyor…')
            plot.update()
        timer = QTimer(dialog)
        timer.timeout.connect(refresh)
        timer.start(500)
        refresh()
        dialog.exec()
        timer.stop()

    def closeEvent(self, event):
        self.worker.requestInterruption()
        if not self.worker.wait(2500):
            self.stats.setText('Kamera kapanıyor. Biraz sonra tekrar kapatın.')
            event.ignore()
            return
        self.timer.stop()
        self.store.close()
        event.accept()


class PerformancePlot(QWidget):
    def __init__(self, telemetry):
        super().__init__()
        self.telemetry = telemetry
        self.setMinimumHeight(200)

    def paintEvent(self, event):
        painter = QPainter(self)
        try:
            painter.fillRect(self.rect(), QColor('#101c2c'))
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            rows = list(self.telemetry)
            for j, (col, title, color, floor) in enumerate(((1, 'İşlenen FPS', '#73d8ff', 30), (2, 'Model süresi (ms)', '#ffc45a', 40))):
                top = j * (self.height() // 2) + 20
                height = max(10, self.height() // 2 - 35)
                left, width = 48, max(1, self.width() - 65)
                limit = max([floor] + [r[col] for r in rows])
                painter.setPen(QColor('#9aacc2'))
                painter.drawText(8, top - 5, f'{title} | 0 – {limit:.0f}')
                painter.setPen(QPen(QColor('#344b68'), 1))
                for k in range(3):
                    y = top + int(height*k/2)
                    painter.drawLine(left, y, left+width, y)
                painter.setPen(QPen(QColor(color), 2))
                if len(rows) > 1:
                    span = max(.001, rows[-1][0] - rows[0][0])
                    points = [(left + int(width*(r[0]-rows[0][0])/span), top + int(height*(1-r[col]/limit))) for r in rows]
                    for a,b in zip(points, points[1:]):
                        painter.drawLine(a[0], a[1], b[0], b[1])
        finally:
            painter.end()


STYLE = '''
QWidget { background:#0b1220; color:#e4ecf7; font-family:"Segoe UI"; font-size:13px; }
QLabel#header { font-size:30px; font-weight:750; color:#e4f6ff; }
QLabel#status { color:#65e5ad; font-weight:650; padding:8px; }
QLabel#section { font-size:15px; font-weight:650; color:#92ddff; }
QLabel#muted { color:#9aacc2; font-size:12px; }
QFrame#metricCard, QFrame#panel, QWidget#panel { background:#101c2c; border:1px solid #24364b; border-radius:10px; }
QFrame#metricCard QLabel, QFrame#panel QLabel, QWidget#panel QLabel { background:transparent; }
QLabel#metricCaption { color:#9aacc2; font-size:11px; font-weight:600; }
QLabel#metricValue { color:#73d8ff; font-size:25px; font-weight:700; }
QLabel#video { background:#050a11; border:1px solid #24364b; border-radius:6px; }
QLabel#notice { color:#f3ca79; padding:9px; border:1px solid #564625; border-radius:6px; }
QScrollArea#sideScroll { border:0; background:transparent; }
QLineEdit { background:#142337; border:1px solid #344b68; border-radius:7px; padding:10px; }
QComboBox { background:#182d45; color:#e4ecf7; border:1px solid #35516f; border-radius:6px; padding:7px; }
QLineEdit:focus { border:1px solid #64cfff; }
QPushButton { background:#182d45; border:1px solid #35516f; border-radius:7px; padding:9px; font-weight:600; }
QPushButton#primary { background:#176a84; border-color:#42aaca; }
QPushButton:hover { background:#285578; }
QPushButton:disabled { background:#142030; color:#708097; border:1px solid #263348; }
QCheckBox { spacing:7px; background:transparent; }
QProgressBar { border:1px solid #354a65; border-radius:5px; background:#142337; text-align:center; min-height:22px; }
QProgressBar::chunk { background:#219780; border-radius:4px; }
QTableWidget { background:#101d2e; alternate-background-color:#162438; gridline-color:#344b68; selection-background-color:#225d87; }
QHeaderView::section { background:#162438; color:#8fdbff; padding:8px; border:1px solid #344b68; }
QScrollBar:vertical { background:#101c2c; width:8px; }
QScrollBar::handle:vertical { background:#34506b; border-radius:4px; min-height:20px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height:0px; }
'''

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='FaceMind AI v1.0')
    parser.add_argument('--resolution', choices=('640x480','1280x720','1920x1080'), default='1280x720')
    parser.add_argument('--fps', type=int, choices=(15, 30, 60), default=30)
    parser.add_argument('--data-dir', help='Existing or new local database directory')
    parser.add_argument('--no-splash', action='store_true')
    args = parser.parse_args()
    width, height = map(int, args.resolution.split('x'))
    app = QApplication([sys.argv[0]])
    app.setApplicationName('FaceMind AI')
    app.setApplicationVersion('1.0')
    app.setStyleSheet(STYLE)
    icon = QIcon(str(ASSET_ROOT / 'facemind.ico'))
    if not icon.isNull():
        app.setWindowIcon(icon)
    splash = None
    if not args.no_splash:
        pixmap = QPixmap(str(ASSET_ROOT / 'facemind_splash.png'))
        if not pixmap.isNull():
            splash = QSplashScreen(pixmap)
            splash.showMessage('Yerel sistem hazırlanıyor…',
                               Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignHCenter,
                               QColor('#73d8ff'))
            splash.show()
            app.processEvents()
    try:
        configure_paths(args.data_dir)
        window = FaceMind(width, height, args.fps)
        window.setWindowIcon(icon)
    except Exception as exc:
        if splash is not None:
            splash.close()
        QMessageBox.critical(None, 'FaceMind AI | Başlatma hatası', str(exc))
        sys.exit(1)
    if splash is not None:
        def reveal():
            window.show()
            splash.finish(window)
        QTimer.singleShot(650, reveal)
    else:
        window.show()
    sys.exit(app.exec())
