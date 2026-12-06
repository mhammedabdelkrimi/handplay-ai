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

# --- Réactivité des gestes ---
CONF_THRESHOLD = 0.70
AIM_CONF = 0.90
WINDOW = 5
MIN_VOTES = 4

# --- Caméra en mode JOYSTICK (geste "aim") ---
CAMERA_GESTURE = "aim"
DEAD_ZONE = 0.04     # rayon du centre où la vue ne bouge pas (0.03 à 0.08)
MAX_OFFSET = 0.20    # distance du centre où la vitesse est maximale
MAX_SPEED = 25       # pixels de souris par image à vitesse max
CURVE = 1.5          # 1 = linéaire, 2 = très précis près du centre
INVERT_X = False
INVERT_Y = False
POS_SMOOTH = 0.6     # lissage de la position du doigt (0 = aucun)

WINDOW_NAME = "HandPlay AI"
PREVIEW_W, PREVIEW_H = 320, 240
PREVIEW_X, PREVIEW_Y = 10, 10

with open(CLASSES_PATH) as f:
    classes = json.load(f)

model = GestureMLP(input_size=63, num_classes=len(classes))
model.load_state_dict(torch.load(MODEL_PATH))
model.eval()
torch.set_num_threads(1)

detector = HandDetector()
controller = GameController()
history = deque(maxlen=WINDOW)
stable_gesture = "none"

anchor = None          # centre du joystick (défini au début de aim)
pos = None             # position lissée du bout de l'index


def on_press(key):
    if key == keyboard.Key.f8:
        state = controller.toggle()
        print("Controle:", "ACTIF" if state else "INACTIF")


listener = keyboard.Listener(on_press=on_press)
listener.start()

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


def axis_speed(offset):
    """Offset (-1..1) -> vitesse en pixels, avec zone morte et courbe."""
    mag = abs(offset)
    if mag <= DEAD_ZONE:
        return 0
    ratio = min(1.0, (mag - DEAD_ZONE) / (MAX_OFFSET - DEAD_ZONE))
    speed = (ratio ** CURVE) * MAX_SPEED
    return speed if offset > 0 else -speed


prev_t = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    frame = detector.find_hands(frame)
    landmarks = detector.get_landmarks()
    h, w = frame.shape[:2]

    # ---------- Reconnaissance du geste ----------
    raw_gesture, confidence = "none", 0.0
    if landmarks:
        x = torch.tensor([normalize_landmarks(landmarks)], dtype=torch.float32)
        with torch.no_grad():
            probs = torch.softmax(model(x), dim=1)[0]
        conf, idx = probs.max(0)
        confidence = conf.item()
        name = classes[idx.item()]
        needed = AIM_CONF if name == CAMERA_GESTURE else CONF_THRESHOLD
        if confidence >= needed:
            raw_gesture = name

    history.append(raw_gesture)
    gesture, votes = Counter(history).most_common(1)[0]
    if votes >= MIN_VOTES:
        stable_gesture = gesture

    if landmarks is None:
        stable_gesture = "none"
        history.clear()

    controller.update(stable_gesture)

    # ---------- Caméra : mode joystick ----------
    # Condition stricte : aim stable ET aim détecté sur l'image actuelle
    aiming = (landmarks is not None
              and stable_gesture == CAMERA_GESTURE
              and raw_gesture == CAMERA_GESTURE)
    direction_text = ""

    if aiming:
        tip_x, tip_y = landmarks[8 * 3], landmarks[8 * 3 + 1]

        # Lissage de la position
        if pos is None:
            pos = (tip_x, tip_y)
        else:
            pos = (POS_SMOOTH * pos[0] + (1 - POS_SMOOTH) * tip_x,
                   POS_SMOOTH * pos[1] + (1 - POS_SMOOTH) * tip_y)

        # Le centre est fixé au début du geste
        if anchor is None:
            anchor = pos

        off_x = pos[0] - anchor[0]   # > 0 : doigt à droite du centre
        off_y = pos[1] - anchor[1]   # > 0 : doigt sous le centre

        move_x = axis_speed(off_x) * (-1 if INVERT_X else 1)
        move_y = axis_speed(off_y) * (-1 if INVERT_Y else 1)
        controller.move_camera(int(move_x), int(move_y))

        parts = []
        if move_y < 0:
            parts.append("HAUT")
        elif move_y > 0:
            parts.append("BAS")
        if move_x > 0:
            parts.append("DROITE")
        elif move_x < 0:
            parts.append("GAUCHE")
        direction_text = " + ".join(parts) if parts else "CENTRE"

        # Dessin : centre, zone morte, ligne vers le doigt
        c = (int(anchor[0] * w), int(anchor[1] * h))
        p = (int(pos[0] * w), int(pos[1] * h))
        cv2.circle(frame, c, int(DEAD_ZONE * w), (255, 255, 255), 2)
        cv2.line(frame, c, p, (0, 255, 255), 3)
        cv2.circle(frame, p, 6, (0, 255, 255), -1)
    else:
        # Dès que aim n'est plus détecté : arrêt immédiat, centre oublié
        anchor = None
        pos = None

    # ---------- FPS et affichage ----------
    now = time.time()
    fps = 1 / max(now - prev_t, 1e-6)
    prev_t = now

    state = "ACTIF" if controller.enabled else "INACTIF (F8)"
    color = (0, 255, 0) if controller.enabled else (0, 0, 255)
    cv2.putText(frame, f"Controle: {state}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.putText(frame, f"Geste: {stable_gesture}", (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    cv2.putText(frame, f"FPS: {fps:.0f}", (10, 95),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    if direction_text:
        cv2.putText(frame, f"Camera: {direction_text}", (10, 125),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    cv2.imshow(WINDOW_NAME, frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

controller.release_all()
listener.stop()
cap.release()
cv2.destroyAllWindows()