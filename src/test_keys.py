import time
import pydirectinput

pydirectinput.PAUSE = 0

print("Mets Minecraft au premier plan, dans le monde. Début dans 5 secondes...")
time.sleep(5)

print("Avancer 2 secondes (W)")
pydirectinput.keyDown("w")
time.sleep(2)
pydirectinput.keyUp("w")

print("Sauter (espace)")
pydirectinput.press("space")
time.sleep(1)

print("Tourner la vue")
for _ in range(30):
    pydirectinput.moveRel(10, 0, relative=True)
    time.sleep(0.02)

print("Fini")