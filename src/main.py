import os
import json
import time
from collections import deque, Counter

import cv2
import torch
from pynput import keyboard

from hand_detector import HandDetector, normalize_landmarks
from models.mlp import GestureMLP
from game_controller import GameController

BASE = os.path.join(os.path.dirname(__file__), "..")
MODEL_PATH = os.path.join(BASE, "saved_models", "mlp_best.pt")
CLASSES_PATH = os.path.join(BASE, "saved_models", "classes.json")

# --- Réglages de réactivité (compromis vitesse / stabilité) ---
CONF_THRESHOLD = 0.70   # confiance minimale
WINDOW = 4              # images utilisées pour le lissage
MIN_VOTES = 3           # votes nécessaires pour valider un geste

CAMERA_SENSITIVITY = 1500
DEAD_ZONE = 0.004
CAMERA_GESTURE = "shoot"

# Fenêtre d'aperçu (petite, dans un coin)
WINDOW_NAME = "HandPlay AI"
PREVIEW_W, PREVIEW_H = 320, 240
PREVIEW_X, PREVIEW_Y = 10, 10

with open(CLASSES_PATH) as f:
    classes = json.load(f)

model = GestureMLP(input_size=63, num_classes=len(classes))
model.load_state_dict(torch.load(MODEL_PATH))
model.eval()
torch.set_num_threads(1)   # petit modèle : 1 thread suffit et évite le surcoût

detector = HandDetector()
controller = GameController()
history = deque(maxlen=WINDOW)
stable_gesture = "none"
prev_tip = None


# Raccourci GLOBAL : F8 active/désactive le contrôle depuis n'importe quelle fenêtre
def on_press(key):
    if key == keyboard.Key.f8:
        state = controller.toggle()
        print("Controle:", "ACTIF" if state else "INACTIF")


listener = keyboard.Listener(on_press=on_press)
listener.start()

# Webcam rapide (DirectShow sous Windows, buffer minimal)
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 60)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WINDOW_NAME, PREVIEW_W, PREVIEW_H)
cv2.moveWindow(WINDOW_NAME, PREVIEW_X, PREVIEW_Y)
cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_TOPMOST, 1)

print("F8 = activer/desactiver le controle | q dans la fenetre camera = quitter")

prev_t = time.time()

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

    # Main retirée : retour immédiat au repos (évite que W reste bloqué)
    if landmarks is None:
        stable_gesture = "none"
        history.clear()

    controller.update(stable_gesture)

    # Caméra du jeu : bout de l'index (point 8) pendant le geste "shoot"
    if landmarks and stable_gesture == CAMERA_GESTURE:
        tip_x, tip_y = landmarks[8 * 3], landmarks[8 * 3 + 1]
        if prev_tip is not None:
            dx, dy = tip_x - prev_tip[0], tip_y - prev_tip[1]
            if abs(dx) < DEAD_ZONE:
                dx = 0
            if abs(dy) < DEAD_ZONE:
                dy = 0
            controller.move_camera(int(dx * CAMERA_SENSITIVITY),
                                   int(dy * CAMERA_SENSITIVITY))
        prev_tip = (tip_x, tip_y)
    else:
        prev_tip = None

    # FPS
    now = time.time()
    fps = 1 / max(now - prev_t, 1e-6)
    prev_t = now

    # Affichage
    state = "ACTIF" if controller.enabled else "INACTIF (F8)"
    color = (0, 255, 0) if controller.enabled else (0, 0, 255)
    cv2.putText(frame, f"Controle: {state}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.putText(frame, f"Geste: {stable_gesture}", (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    cv2.putText(frame, f"FPS: {fps:.0f}", (10, 95),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    cv2.imshow(WINDOW_NAME, frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

controller.release_all()
listener.stop()
cap.release()
cv2.destroyAllWindows()