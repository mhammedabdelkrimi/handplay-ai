import time
import pydirectinput

pydirectinput.PAUSE = 0

# Geste -> touche maintenue enfoncée
HOLD_KEYS = {
    "open_hand": "w",    # avancer
    "fist": "s",         # reculer
}
# Geste -> touche pressée une fois
TAP_KEYS = {
    "two_fingers": "space",   # sauter
}
TAP_COOLDOWN = 0.6


class GameController:
    def __init__(self):
        self.held = None
        self.last_tap = 0.0
        self.shooting = False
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
        if self.shooting:
            pydirectinput.mouseUp(button="left")
            self.shooting = False

    def update(self, gesture):
        if not self.enabled:
            return

        wanted = HOLD_KEYS.get(gesture)
        if wanted != self.held:
            if self.held:
                pydirectinput.keyUp(self.held)
            if wanted:
                pydirectinput.keyDown(wanted)
            self.held = wanted

        tap = TAP_KEYS.get(gesture)
        if tap and time.time() - self.last_tap > TAP_COOLDOWN:
            pydirectinput.press(tap)
            self.last_tap = time.time()

        if gesture == "shoot" and not self.shooting:
            pydirectinput.mouseDown(button="left")
            self.shooting = True
        elif gesture != "shoot" and self.shooting:
            pydirectinput.mouseUp(button="left")
            self.shooting = False

    def move_camera(self, dx, dy):
        if self.enabled and (dx or dy):
            pydirectinput.moveRel(dx, dy, relative=True)