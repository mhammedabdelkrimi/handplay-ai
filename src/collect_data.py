import csv
import os
import sys
import cv2
from hand_detector import HandDetector, normalize_landmarks

# Touche du clavier -> nom du geste
GESTURES = {
    0: "open_hand",    # avancer
    1: "fist",         # reculer
    2: "two_fingers",  # sauter
    3: "shoot",        # tirer (index + pouce tendus)
    4: "none",         # main au repos
}

# Usage : python collect_data.py [train|test]
SESSION = sys.argv[1] if len(sys.argv) > 1 else "train"

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
CSV_PATH = os.path.join(DATA_DIR, f"gestures_{SESSION}.csv")
os.makedirs(DATA_DIR, exist_ok=True)
print("Fichier de collecte:", CSV_PATH)

# Compter les échantillons déjà enregistrés
counts = {name: 0 for name in GESTURES.values()}
file_exists = os.path.exists(CSV_PATH)
if file_exists:
    with open(CSV_PATH, newline="") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if row and row[0] in counts:
                counts[row[0]] += 1

csv_file = open(CSV_PATH, "a", newline="")
writer = csv.writer(csv_file)
if not file_exists:
    header = ["label"] + [f"{axis}{i}" for i in range(21) for axis in "xyz"]
    writer.writerow(header)

cap = cv2.VideoCapture(0)
detector = HandDetector()
current_id = 0
recording = False

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    frame = detector.find_hands(frame)
    landmarks = detector.get_landmarks()
    label = GESTURES[current_id]

    if recording and landmarks:
        writer.writerow([label] + normalize_landmarks(landmarks))
        counts[label] += 1

    # Affichage
    status = "ENREGISTREMENT" if recording else "PAUSE"
    color = (0, 0, 255) if recording else (0, 255, 255)
    cv2.putText(frame, f"[{SESSION}] Geste: {label} [{status}]", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.putText(frame, f"Echantillons: {counts[label]}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, "0-4: geste | ESPACE: start/stop | q: quitter",
                (10, frame.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (200, 200, 200), 1)

    cv2.imshow(f"HandPlay AI - Collecte ({SESSION})", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break
    elif key == ord(" "):
        recording = not recording
    elif ord("0") <= key <= ord("0") + len(GESTURES) - 1:
        current_id = key - ord("0")
        recording = False

csv_file.close()
cap.release()
cv2.destroyAllWindows()
print("Total par geste:", counts)