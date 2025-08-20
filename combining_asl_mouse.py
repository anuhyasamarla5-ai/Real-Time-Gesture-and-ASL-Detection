import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import time
import keyboard  # For ESC detection
from tensorflow.keras.models import load_model
import joblib
from collections import deque, Counter

def normalize_landmarks(landmarks):
    wrist = landmarks[0:3]
    translated = []
    for i in range(0, len(landmarks), 3):
        x = landmarks[i] - wrist[0]
        y = landmarks[i+1] - wrist[1]
        z = landmarks[i+2] - wrist[2]
        translated.extend([x, y, z])
    points = np.array(translated).reshape(-1, 3)
    max_dist = np.max(np.linalg.norm(points - points[0], axis=1))
    return (points / max_dist).flatten() if max_dist > 0 else points.flatten()

def finger_states(landmarks):
    mp_hands = mp.solutions.hands
    states = []
    states.append(landmarks[mp_hands.HandLandmark.THUMB_TIP].x >
                  landmarks[mp_hands.HandLandmark.THUMB_IP].x)
    for tip, pip in [
        (mp_hands.HandLandmark.INDEX_FINGER_TIP, mp_hands.HandLandmark.INDEX_FINGER_PIP),
        (mp_hands.HandLandmark.MIDDLE_FINGER_TIP, mp_hands.HandLandmark.MIDDLE_FINGER_PIP),
        (mp_hands.HandLandmark.RING_FINGER_TIP, mp_hands.HandLandmark.RING_FINGER_PIP),
        (mp_hands.HandLandmark.PINKY_TIP, mp_hands.HandLandmark.PINKY_PIP)]:
        states.append(landmarks[tip].y < landmarks[pip].y)
    return states

def is_thumb_ring(landmarks):
    mp_hands = mp.solutions.hands
    thumb_tip = landmarks[mp_hands.HandLandmark.THUMB_TIP]
    ring_tip = landmarks[mp_hands.HandLandmark.RING_FINGER_TIP]
    dist_thumb_ring = np.linalg.norm(
        np.array([thumb_tip.x, thumb_tip.y]) - np.array([ring_tip.x, ring_tip.y])
    )
    if dist_thumb_ring > 0.05:
        return False

    index_tip = landmarks[mp_hands.HandLandmark.INDEX_FINGER_TIP]
    middle_tip = landmarks[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
    pinky_tip = landmarks[mp_hands.HandLandmark.PINKY_TIP]

    index_pip = landmarks[mp_hands.HandLandmark.INDEX_FINGER_PIP]
    middle_pip = landmarks[mp_hands.HandLandmark.MIDDLE_FINGER_PIP]
    pinky_pip = landmarks[mp_hands.HandLandmark.PINKY_PIP]
    if not (index_tip.y < index_pip.y and middle_tip.y < middle_pip.y and pinky_tip.y < pinky_pip.y):
        return False

    dist_idx_mid = np.linalg.norm(np.array([index_tip.x, index_tip.y]) - np.array([middle_tip.x, middle_tip.y]))
    dist_idx_pinky = np.linalg.norm(np.array([index_tip.x, index_tip.y]) - np.array([pinky_tip.x, pinky_tip.y]))
    dist_mid_pinky = np.linalg.norm(np.array([middle_tip.x, middle_tip.y]) - np.array([pinky_tip.x, pinky_tip.y]))
    if dist_idx_mid < 0.04 or dist_idx_pinky < 0.04 or dist_mid_pinky < 0.04:
        return False

    return True

def detect_gesture(landmarks):
    mp_hands = mp.solutions.hands
    fingers = finger_states(landmarks)
    tip_idx = mp_hands.HandLandmark.INDEX_FINGER_TIP
    tip_thumb = mp_hands.HandLandmark.THUMB_TIP
    dist_pinch = np.linalg.norm(
        np.array([landmarks[tip_thumb].x, landmarks[tip_thumb].y]) -
        np.array([landmarks[tip_idx].x, landmarks[tip_idx].y])
    )
    if is_thumb_ring(landmarks):
        return "thumb_ring"
    if dist_pinch < 0.05 and fingers[1]:
        return "Pinch"
    tip_mid = mp_hands.HandLandmark.MIDDLE_FINGER_TIP
    dist_right = np.linalg.norm(
        np.array([landmarks[tip_idx].x, landmarks[tip_idx].y]) -
        np.array([landmarks[tip_mid].x, landmarks[tip_mid].y])
    )
    if dist_right < 0.06 and fingers[1] and fingers[2] and not fingers[3] and not fingers[4]:
        return "Right Click"
    if fingers == [True, False, False, False, False]:
        return "Volume Up"
    if fingers == [False, False, False, False, True]:
        return "Volume Down"
    return "Other"

def main():
    # === Load ASL Model ===
    asl_model = load_model('model/asl_model.h5')
    le = joblib.load('model/label_encoder.pkl')

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)
    cap = cv2.VideoCapture(0)
    screen_width, screen_height = pyautogui.size()

    gesture_mode = False
    mode_label = "ASL Mode (Cursor OFF)"
    last_switch_time = 0
    switch_cooldown = 5.0

    FRAME_WINDOW = 4
    gesture_queue = deque(maxlen=FRAME_WINDOW)

    prev_x, prev_y = 0, 0
    smoothing_factor = 0.05  # Lower for smoother, slower movement
    deadzone = 0.05  # Ignore small hand jitters

    last_right_click_time = 0
    right_click_cooldown = 1.0

    last_typed_label = ""
    asl_type_cooldown = 2.0  # 2 seconds cooldown between typing each letter
    last_asl_type_time = 0

    special_key_map = {
        "space": "space", "Space": "space",
        "del": "backspace", "Del": "backspace",
        "delete": "backspace", "Delete": "backspace",
        "backspace": "backspace", "Backspace": "backspace"
    }
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        gesture = None
        detected_label = ""

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                fingers = finger_states(hand_landmarks.landmark)
                gesture = detect_gesture(hand_landmarks.landmark)
                gesture_queue.append(gesture)

                if gesture_mode:
                    index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
                    x, y = int(index_tip.x * screen_width), int(index_tip.y * screen_height)
                    dx = abs(index_tip.x - prev_x / screen_width)
                    dy = abs(index_tip.y - prev_y / screen_height)
                    if dx > deadzone or dy > deadzone:
                        smooth_x = int(prev_x + (x - prev_x) * smoothing_factor)
                        smooth_y = int(prev_y + (y - prev_y) * smoothing_factor)
                        pyautogui.moveTo(smooth_x, smooth_y)
                        prev_x, prev_y = smooth_x, smooth_y

                    if gesture == "Pinch":
                        pyautogui.click()
                    elif gesture == "Right Click":
                        now = time.time()
                        if now - last_right_click_time > right_click_cooldown:
                            pyautogui.click(button='right')
                            last_right_click_time = now
                    elif gesture == "Volume Up":
                        pyautogui.press('volumeup')
                    elif gesture == "Volume Down":
                        pyautogui.press('volumedown')
                else:
                    landmarks = []
                    for lm in hand_landmarks.landmark:
                        landmarks.extend([lm.x, lm.y, lm.z])
                    if len(landmarks) == 63:
                        input_data = np.array([normalize_landmarks(landmarks)])
                        prediction = asl_model.predict(input_data, verbose=0)[0]
                        predicted_index = np.argmax(prediction)
                        predicted_label = le.inverse_transform([predicted_index])[0]
                        detected_label = predicted_label
                        now = time.time()
                        # Only allow typing a new letter if 2 seconds have passed or label changed
                        if (
                            detected_label != last_typed_label
                            and now - last_asl_type_time > asl_type_cooldown
                        ):
                            if detected_label in special_key_map:
                                pyautogui.press(special_key_map[detected_label])
                                last_typed_label = detected_label
                                last_asl_type_time = now
                            elif len(detected_label) == 1 and detected_label.isalpha():
                                pyautogui.typewrite(detected_label)
                                last_typed_label = detected_label
                                last_asl_type_time = now
        else:
            gesture_queue.append(None)

        if gesture_queue:
            most_common_gesture, freq = Counter(gesture_queue).most_common(1)[0]
        else:
            most_common_gesture = None

        now = time.time()
        if now - last_switch_time > switch_cooldown:
            if not gesture_mode and most_common_gesture == "thumb_ring" and gesture_queue.count("thumb_ring") >= 3:
                gesture_mode = True
                mode_label = "Gesture Mode (Mouse ON)"
                last_switch_time = now
                gesture_queue.clear()
            elif gesture_mode and most_common_gesture == "thumb_ring" and gesture_queue.count("thumb_ring") >= 3:
                gesture_mode = False
                mode_label = "ASL Mode (Cursor OFF)"
                last_switch_time = now
                gesture_queue.clear()

        # ✅ Exit if ESC is pressed
        if keyboard.is_pressed('esc'):
            print("ESC pressed. Exiting...")
            break

    cap.release()

if __name__ == "__main__":
    main()
