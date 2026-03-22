import cv2
import mediapipe as mp
import pyautogui
import time

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

tip_ids = [4, 8, 12, 16, 20]

last_screenshot_time = 0

while True:
    success, img = cap.read()
    if not success:
        break

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:

            fingers = []
            lm_list = []

            for id, lm in enumerate(hand_landmarks.landmark):
                h, w, c = img.shape
                cx, cy = int(lm.x * w), int(lm.y * h)
                lm_list.append((cx, cy))

            # Thumb
            if lm_list[tip_ids[0]][0] > lm_list[tip_ids[0] - 1][0]:
                fingers.append(1)
            else:
                fingers.append(0)

            # Other 4 fingers
            for i in range(1, 5):
                if lm_list[tip_ids[i]][1] < lm_list[tip_ids[i] - 2][1]:
                    fingers.append(1)
                else:
                    fingers.append(0)

            total_fingers = fingers.count(1)

            gesture_name = ""

            # LIKE
            if fingers == [1, 0, 0, 0, 0]:
                gesture_name = "LIKE 👍"

            # PEACE
            elif fingers == [0, 1, 1, 0, 0]:
                gesture_name = "PEACE ✌"

            elif total_fingers == 0:
                gesture_name = "FIST"
            elif total_fingers == 1:
                gesture_name = "ONE"
            elif total_fingers == 2:
                gesture_name = "TWO"
            elif total_fingers == 3:
                gesture_name = "THREE"
            elif total_fingers == 4:
                gesture_name = "FOUR"

            # SCREENSHOT ON FIVE
            elif total_fingers == 5:
                gesture_name = "SCREENSHOT 📸"

                current_time = time.time()

                # prevent multiple screenshots
                if current_time - last_screenshot_time > 2:
                    screenshot = pyautogui.screenshot()
                    screenshot.save("screenshot.png")
                    last_screenshot_time = current_time

            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            cv2.putText(img, f'Fingers: {total_fingers}', (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            cv2.putText(img, f'Gesture: {gesture_name}', (10, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    cv2.imshow("Hand Gesture Recognition", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()