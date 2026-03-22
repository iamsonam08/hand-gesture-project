import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import screen_brightness_control as sbc
import math
import time
from ctypes import POINTER, cast
from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

pyautogui.FAILSAFE = True

# AUDIO SETUP
devices = AudioUtilities.GetSpeakers()
interface = devices.Activate(
    IAudioEndpointVolume._iid_,
    CLSCTX_ALL,
    None
)
volume = cast(interface, POINTER(IAudioEndpointVolume))
min_vol, max_vol = volume.GetVolumeRange()[:2]

# MEDIAPIPE
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1)

cap = cv2.VideoCapture(0)
screen_w, screen_h = pyautogui.size()

tip_ids = [4, 8, 12, 16, 20]
last_action_time = 0

while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)
    h, w, _ = img.shape
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:

            lm_list = []
            for id, lm in enumerate(hand_landmarks.landmark):
                cx, cy = int(lm.x * w), int(lm.y * h)
                lm_list.append((cx, cy))

            fingers = []

            # Thumb
            if lm_list[4][0] > lm_list[3][0]:
                fingers.append(1)
            else:
                fingers.append(0)

            # Other fingers
            for i in range(1, 5):
                if lm_list[tip_ids[i]][1] < lm_list[tip_ids[i]-2][1]:
                    fingers.append(1)
                else:
                    fingers.append(0)

            total = fingers.count(1)

            cv2.putText(img, f'Fingers: {total}', (10, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)

            current_time = time.time()

            # MOUSE MODE
            if total == 1:
                x, y = lm_list[8]
                screen_x = np.interp(x, [0, w], [0, screen_w])
                screen_y = np.interp(y, [0, h], [0, screen_h])
                pyautogui.moveTo(screen_x, screen_y)
                cv2.putText(img, "MOUSE MODE", (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

            # VOLUME MODE
            elif total == 2:
                x1, y1 = lm_list[4]
                x2, y2 = lm_list[8]
                length = math.hypot(x2-x1, y2-y1)
                vol = np.interp(length, [30,200], [min_vol,max_vol])
                volume.SetMasterVolumeLevel(vol, None)

                vol_percent = np.interp(length, [30,200], [0,100])
                cv2.putText(img, f'Volume: {int(vol_percent)}%',
                            (10,120),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,0),2)

                cv2.putText(img, "VOLUME MODE", (10,40),
                            cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,0),2)

            # BRIGHTNESS MODE
            elif total == 5:
                brightness = sbc.get_brightness(display=0)[0]
                if current_time - last_action_time > 1:
                    if lm_list[8][1] < h//2:
                        sbc.set_brightness(min(100, brightness+5))
                    else:
                        sbc.set_brightness(max(0, brightness-5))
                    last_action_time = current_time

                cv2.putText(img, "BRIGHTNESS MODE", (10,40),
                            cv2.FONT_HERSHEY_SIMPLEX,1,(255,0,0),2)

            # SCREENSHOT
            elif total == 0:
                if current_time - last_action_time > 3:
                    pyautogui.screenshot("smart_screenshot.png")
                    last_action_time = current_time

                cv2.putText(img, "SCREENSHOT MODE", (10,40),
                            cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,255),2)

            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("AI Smart Control System", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()