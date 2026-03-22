import cv2
import mediapipe as mp
import screen_brightness_control as sbc
import time

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(max_num_hands=1)

cap = cv2.VideoCapture(0)

last_adjust_time = 0

while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:

            h, w, c = img.shape
            index = hand_landmarks.landmark[8]

            index_y = int(index.y * h)

            current_time = time.time()

            # Adjust every 0.5 seconds only
            if current_time - last_adjust_time > 0.5:

                brightness = sbc.get_brightness(display=0)[0]

                # Hand up → increase brightness
                if index_y < h // 3:
                    new_brightness = min(100, brightness + 10)
                    sbc.set_brightness(new_brightness)
                    last_adjust_time = current_time

                # Hand down → decrease brightness
                elif index_y > 2 * h // 3:
                    new_brightness = max(0, brightness - 10)
                    sbc.set_brightness(new_brightness)
                    last_adjust_time = current_time

            mp_draw.draw_landmarks(
                img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("Gesture Brightness Control", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()