import cv2
import numpy as np
import mediapipe as mp


class HandDetector:
    def __init__(self, max_hands=1, detection_conf=0.7, tracking_conf=0.7):
        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils
        self.results = None
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            model_complexity=0,          # modèle léger = plus rapide
            min_detection_confidence=detection_conf,
            min_tracking_confidence=tracking_conf,
        )

    def find_hands(self, frame, draw=True):
        """Détecte les mains et dessine les points sur l'image."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(rgb)

        if self.results.multi_hand_landmarks and draw:
            for hand_lms in self.results.multi_hand_landmarks:
                self.mp_draw.draw_landmarks(
                    frame, hand_lms, self.mp_hands.HAND_CONNECTIONS
                )
        return frame

    def get_landmarks(self):
        """Retourne une liste de 63 valeurs (21 points x, y, z), ou None."""
        if self.results and self.results.multi_hand_landmarks:
            hand = self.results.multi_hand_landmarks[0]
            coords = []
            for lm in hand.landmark:
                coords.extend([lm.x, lm.y, lm.z])
            return coords
        return None


def normalize_landmarks(landmarks):
    """Centre sur le poignet (point 0) et met à l'échelle entre -1 et 1."""
    pts = np.array(landmarks).reshape(21, 3)
    pts = pts - pts[0]
    max_val = np.max(np.abs(pts))
    if max_val > 0:
        pts = pts / max_val
    return pts.flatten().tolist()