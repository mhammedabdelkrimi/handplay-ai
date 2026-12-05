import os
import json
from collections import deque, Counter

import cv2
import torch

from hand_detector import HandDetector, normalize_landmarks
from models.mlp import GestureMLP

BASE = os.path.join(os.path.dirname(__file__), "..")
MODEL_PATH = os.path.join(BASE, "saved_models", "mlp_best.pt")
CLASSES_PATH = os.path.join(BASE, "saved_models", "classes.json")

CONF_THRESHOLD = 0.85   # confiance minimale pour accepter une prédiction
WINDOW = 7              # nombre d'images utilisées pour le lissage
MIN_VOTES = 5           # votes nécessaires pour valider un geste

with open(CLASSES_PATH) as f:
    classes = json.load(f)

model = GestureMLP(input_size=63, num_classes=len(classes))
model.load_state_dict(torch.load(MODEL_PATH))
model.eval()

detector = HandDetector()
history = deque(maxlen=WINDOW)
stable_gesture = "none"

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    frame = detector.find_hands(frame)
    landmarks = detector.get_landmarks()

    raw_gesture, confidence = "none", 0.0

    if landmarks:
        x = torch.tensor([normalize_landmarks(landmarks)], dtype=torch.float32)
        with torch.no_grad():
            probs = torch.softmax(model(x), dim=1)[0]
        conf, idx = probs.max(0)
        confidence = conf.item()
        if confidence >= CONF_THRESHOLD:
            raw_gesture = classes[idx.item()]

    # Lissage : vote majoritaire sur les dernières images
    history.append(raw_gesture)
    gesture, votes = Counter(history).most_common(1)[0]
    if votes >= MIN_VOTES:
        stable_gesture = gesture

    # Affichage
    cv2.putText(frame, f"Geste: {stable_gesture}", (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, f"Brut: {raw_gesture} ({confidence:.0%})", (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, "q: quitter", (10, frame.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    cv2.imshow("HandPlay AI - Temps reel", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()