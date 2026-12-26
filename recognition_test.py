import cv2
import time
import argparse
import unicodedata

from core.face_engine import FaceEngine
from database.face_store import FaceStore

parser = argparse.ArgumentParser()
parser.add_argument("--list", action="store_true")
parser.add_argument("--delete")
args = parser.parse_args()

store = FaceStore()

if args.list:
    names = sorted({name for name, _ in store.load()})
    print("Registered people:", names)
    store.close()
    raise SystemExit

if args.delete:
    count = store.delete(args.delete)
    print("Deleted samples:", count)
    store.close()
    raise SystemExit

engine = FaceEngine()
records = store.load()

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    cap.release()
    cap = cv2.VideoCapture(0)

if not cap.isOpened():
    store.close()
    raise RuntimeError("Camera could not be opened")

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 30)

WINDOW = "FaceMind AI v0.2 - Recognition"

fps = 0.0
last_time = time.perf_counter()

print("=" * 50)
print("FACEMIND AI v0.2")
print("YuNet + SFace + SQLite")
print("E: Register a consenting person")
print("Q: Exit")
print("=" * 50)

try:
    while True:
        ok, frame = cap.read()

        if not ok:
            print("Camera read failed")
            break

        start = time.perf_counter()

        faces = engine.detect(frame)
        display = frame.copy()
        detected = []

        for face in faces:

            vector = engine.embedding(frame, face)

            name, score = engine.identify(
                vector, records
            )

            detected.append((face, vector))

            x, y, w, h = face[:4].astype(int)

            known = name != "UNKNOWN"

            color = (
                (80, 255, 100) if known
                else (0, 190, 255)
            )

            safe_name = unicodedata.normalize(
                "NFKD", name
            ).encode("ascii", "replace").decode("ascii")

            label = safe_name

            if score is not None:
                label += f" | SIM: {score:.3f}"

            cv2.rectangle(
                display, (x, y),
                (x + w, y + h), color, 2
            )

            cv2.putText(
                display, label,
                (x, max(y - 12, 90)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65, color, 2
            )

            for px, py in face[4:14].astype(int).reshape(5, 2):
                cv2.circle(
                    display, (px, py),
                    3, (255, 220, 0), -1
                )

        processing_ms = (
            time.perf_counter() - start
        ) * 1000

        now = time.perf_counter()
        instant = 1 / max(now - last_time, 1e-6)
        last_time = now

        fps = instant if fps == 0 else (
            fps * 0.9 + instant * 0.1
        )

        people = len({name for name, _ in records})

        width = display.shape[1]

        cv2.rectangle(
            display, (0, 0), (width, 90),
            (20, 20, 20), -1
        )

        lines = [
            "FACEMIND AI | RECOGNITION ENGINE",
            f"Faces: {len(faces)} | Memory: {people} | FPS: {fps:.1f} | AI: {processing_ms:.1f} ms",
            "[E] Learn person     [Q] Exit"
        ]

        for index, line in enumerate(lines):
            cv2.putText(
                display, line,
                (15, 25 + index * 27),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 220, 0), 1
            )

        cv2.imshow(WINDOW, display)

        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), 27):
            break

        if key == ord("e"):

            if len(detected) != 1:
                print("Exactly one face is required.")
                continue

            face, vector = detected[0]

            if min(face[2], face[3]) < 90:
                print("Move closer to the camera.")
                continue

            print("\n--- NEW PERSON ---")
            print("Switch to PowerShell.")

            consent = input(
                "Person consents to local face data storage? (yes/no): "
            ).strip().lower()

            if consent != "yes":
                print("Registration cancelled.")
                last_time = time.perf_counter()
                continue

            name = input(
                "Person name: "
            ).strip()

            if name and name.upper() != "UNKNOWN":
                store.add(name, vector)
                records = store.load()

                print("PERSON SAVED:", name)
                print("VECTOR SIZE:", len(vector))
                print("MEMORY SAMPLES:", len(records))
            else:
                print("Invalid name. Registration cancelled.")

            last_time = time.perf_counter()

        if cv2.getWindowProperty(
            WINDOW, cv2.WND_PROP_VISIBLE
        ) < 1:
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
    store.close()
    print("FACEMIND AI: STOPPED")
