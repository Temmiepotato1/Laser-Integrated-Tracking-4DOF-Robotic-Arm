# import the necessary packages
from collections import deque
import numpy as np
import argparse
import cv2
import imutils
import time
from picamera2 import Picamera2
from adafruit_servokit import ServoKit
from gpiozero import LED

# ---------------- GPIO / HARDWARE ----------------
laser = LED(27)

kit = ServoKit(channels=16)

# Wrist servos (fine control)
WRIST_X = 5
WRIST_Y = 7

kit.servo[WRIST_X].set_pulse_width_range(1650, 2350)
kit.servo[WRIST_X].actuation_range = 180

kit.servo[WRIST_Y].set_pulse_width_range(800, 2200)
kit.servo[WRIST_Y].actuation_range = 180

# New coarse servos
BASE = 0   # rotates whole arm
ARM = 3    # lifts arm

# ---------------- INITIAL POSITIONS ----------------
A0 = 90   # wrist horizontal
A1 = 100  # wrist vertical
B0 = 90   # base
B1 = 90   # arm

kit.servo[WRIST_X].angle = A0
kit.servo[WRIST_Y].angle = A1
kit.servo[BASE].angle = B0
kit.servo[ARM].angle = B1

# ---------------- CAMERA SETUP ----------------
ap = argparse.ArgumentParser()
ap.add_argument("-b", "--buffer", type=int, default=64)
args = vars(ap.parse_args())

picam2 = Picamera2()
picam2.configure(
    picam2.create_preview_configuration(
        main={"format": 'BGR888', "size": (1280, 960)}
    )
)
picam2.start()

time.sleep(2.0)

# ---------------- TRACKING SETUP ----------------
greenLower = (29, 86, 6)
greenUpper = (64, 255, 255)

pts = deque(maxlen=args["buffer"])

CENTER_X = 300
CENTER_Y = 225

FINE_DEADZONE = 30
COARSE_DEADZONE = 120

# ---------------- HELPERS ----------------
def clamp(val, min_val, max_val):
    return max(min_val, min(max_val, val))

def smooth_move(current, target, step=2):
    return current + np.clip(target - current, -step, step)

# ---------------- MAIN LOOP ----------------
while True:
    frame = picam2.capture_array()
    frame = imutils.resize(frame, width=600)

    blurred = cv2.GaussianBlur(frame, (11, 11), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    mask = cv2.inRange(hsv, greenLower, greenUpper)
    mask = cv2.erode(mask, None, iterations=2)
    mask = cv2.dilate(mask, None, iterations=2)

    cnts = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL,
                            cv2.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)

    center = None

    if len(cnts) > 0:
        c = max(cnts, key=cv2.contourArea)
        ((x, y), radius) = cv2.minEnclosingCircle(c)

        M = cv2.moments(c)
        if M["m00"] != 0:
            center = (int(M["m10"] / M["m00"]),
                      int(M["m01"] / M["m00"]))

        if radius > 10:
            laser.on()

            dx = x - CENTER_X
            dy = y - CENTER_Y

            target_A0 = A0
            target_A1 = A1
            target_B0 = B0
            target_B1 = B1

            # ---------------- COARSE CONTROL ----------------
            if abs(dx) >= COARSE_DEADZONE:
                target_B0 -= dx / 40
                target_A0 = 90   # reset wrist

            if abs(dy) >= COARSE_DEADZONE:
                target_B1 -= dy / 40
                target_A1 = 90

            # ---------------- FINE CONTROL ----------------
            if abs(dx) < COARSE_DEADZONE and abs(dx) > FINE_DEADZONE:
                target_A0 -= dx / 20

            if abs(dy) < COARSE_DEADZONE and abs(dy) > FINE_DEADZONE:
                target_A1 -= dy / 20

            # ---------------- CLAMP ----------------
            target_A0 = clamp(target_A0, 0, 180)
            target_A1 = clamp(target_A1, 0, 130)
            target_B0 = clamp(target_B0, 0, 180)
            target_B1 = clamp(target_B1, 0, 180)

            # ---------------- SMOOTH MOTION ----------------
            A0 = smooth_move(A0, target_A0)
            A1 = smooth_move(A1, target_A1)
            B0 = smooth_move(B0, target_B0)
            B1 = smooth_move(B1, target_B1)

            # ---------------- APPLY ----------------
            kit.servo[WRIST_X].angle = A0
            kit.servo[WRIST_Y].angle = A1
            kit.servo[BASE].angle = B0
            kit.servo[ARM].angle = B1

            # Draw tracking visuals
            cv2.circle(frame, (int(x), int(y)), int(radius),
                       (0, 255, 255), 2)
            cv2.circle(frame, center, 5, (0, 0, 255), -1)

    else:
        laser.off()

    pts.appendleft(center)

    for i in range(1, len(pts)):
        if pts[i - 1] is None or pts[i] is None:
            continue

        thickness = int(np.sqrt(args["buffer"] / float(i + 1)) * 2.5)
        cv2.line(frame, pts[i - 1], pts[i],
                 (0, 0, 255), thickness)

    cv2.imshow("Frame", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

# ---------------- CLEANUP ----------------
picam2.stop()
cv2.destroyAllWindows()
