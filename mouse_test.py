import cv2
import mediapipe as mp
import pyautogui
import math
import time

pyautogui.FAILSAFE = False

mp_hands = mp.solutions.hands
mp_face = mp.solutions.face_detection
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(max_num_hands=1)
face_detection = mp_face.FaceDetection(min_detection_confidence=0.5)

cap = cv2.VideoCapture(0)

screen_w, screen_h = pyautogui.size()

click_threshold = 0.03
last_action_time = 0
dragging = False

def distance(p1, p2):
    return math.hypot(p1.x - p2.x, p1.y - p2.y)

while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    hand_results = hands.process(img_rgb)
    face_results = face_detection.process(img_rgb)

    # ---------------- FACE DETECTION ----------------
    if face_results.detections:
        for detection in face_results.detections:
            bbox = detection.location_data.relative_bounding_box
            h, w, c = img.shape
            x = int(bbox.xmin * w)
            y = int(bbox.ymin * h)
            width = int(bbox.width * w)
            height = int(bbox.height * h)

            cv2.rectangle(img, (x, y),
                          (x + width, y + height),
                          (255, 0, 255), 2)

    # ---------------- HAND + MOUSE ----------------
    if hand_results.multi_hand_landmarks:
        for hand_landmarks in hand_results.multi_hand_landmarks:

            lm = hand_landmarks.landmark

            index = lm[8]
            middle = lm[12]
            thumb = lm[4]

            # Cursor Move
            screen_x = int(index.x * screen_w)
            screen_y = int(index.y * screen_h)
            pyautogui.moveTo(screen_x, screen_y, duration=0.05)

            current_time = time.time()

            thumb_index_dist = distance(thumb, index)
            thumb_middle_dist = distance(thumb, middle)

            # LEFT CLICK
            if thumb_index_dist < click_threshold and current_time - last_action_time > 1:
                pyautogui.click()
                last_action_time = current_time

            # RIGHT CLICK
            elif thumb_middle_dist < click_threshold and current_time - last_action_time > 1:
                pyautogui.rightClick()
                last_action_time = current_time

            # DOUBLE CLICK
            elif distance(index, middle) < click_threshold and current_time - last_action_time > 1:
                pyautogui.doubleClick()
                last_action_time = current_time

            # DRAG
            if thumb_index_dist < click_threshold and not dragging:
                pyautogui.mouseDown()
                dragging = True

            elif thumb_index_dist >= click_threshold and dragging:
                pyautogui.mouseUp()
                dragging = False

            # Draw Hand Landmarks
            mp_draw.draw_landmarks(
                img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("Smart Virtual Mouse + Face Detection", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()