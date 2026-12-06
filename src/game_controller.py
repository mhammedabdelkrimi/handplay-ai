import time
import pydirectinput

pydirectinput.PAUSE = 0

# --- Réglages ---
JUMP_KEY = "space"
JUMP_HOLD = 0.12         # durée où espace reste enfoncée
JUMP_COOLDOWN = 0.6      # délai minimal entre deux sauts
RELEASE_DELAY = 0.3      # délai avant d'arrêter la marche (absorbe les transitions)

HOLD_KEYS = {
    "open_hand": "w",    # avancer
    "fist": "s",         # reculer
}
JUMP_GESTURE = "two_fingers"
STOP_GESTURE = "stop"


class GameController:
    def __init__(self):
        self.held = None
        self.lost_since = None
        self.shooting = False
        self.jump_down = False
        self.jump_start = 0.0
        self.last_jump = 0.0
        self.enabled = False

    def toggle(self):
        self.enabled = not self.enabled
        if not self.enabled:
            self.release_all()
        return self.enabled

    def release_all(self):
        if self.held:
            pydirectinput.keyUp(self.held)
            self.held = None
        self.lost_since = None
        if self.shooting:
            pydirectinput.mouseUp(button="left")
            self.shooting = False
        if self.jump_down:
            pydirectinput.keyUp(JUMP_KEY)
            self.jump_down = False

    def update(self, gesture):
        if not self.enabled:
            return
        now = time.time()

        # --- Marche ---
        if gesture in HOLD_KEYS:
            wanted = HOLD_KEYS[gesture]
            self.lost_since = None
        elif gesture == JUMP_GESTURE:
            wanted = self.held                  # on continue de marcher
            self.lost_since = None
        elif gesture == STOP_GESTURE:
            wanted = None                       # arrêt immédiat
        else:
            # Transition, none, aim, shoot : arrêt après un court délai
            if self.held:
                if self.lost_since is None:
                    self.lost_since = now
                wanted = self.held if now - self.lost_since < RELEASE_DELAY else None
            else:
                wanted = None

        if wanted != self.held:
            if self.held:
                pydirectinput.keyUp(self.held)
            if wanted:
                pydirectinput.keyDown(wanted)
            self.held = wanted
            self.lost_since = None

        # --- Saut : espace maintenue un court instant ---
        if self.jump_down and now - self.jump_start >= JUMP_HOLD:
            pydirectinput.keyUp(JUMP_KEY)
            self.jump_down = False

        if (gesture == JUMP_GESTURE and not self.jump_down
                and now - self.last_jump >= JUMP_COOLDOWN):
            pydirectinput.keyDown(JUMP_KEY)
            self.jump_down = True
            self.jump_start = now
            self.last_jump = now

        # --- Tir : clic gauche maintenu ---
        if gesture == "shoot" and not self.shooting:
            pydirectinput.mouseDown(button="left")
            self.shooting = True
        elif gesture != "shoot" and self.shooting:
            pydirectinput.mouseUp(button="left")
            self.shooting = False

    def move_camera(self, dx, dy):
        if self.enabled and (dx or dy):
            pydirectinput.moveRel(dx, dy, relative=True)