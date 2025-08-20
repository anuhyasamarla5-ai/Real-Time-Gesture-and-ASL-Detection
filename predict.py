import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model
import joblib
from collections import deque

def normalize_landmarks(landmarks):
    wrist = landmarks[0:3]
    translated = []
    for i in range(0, len(landmarks), 3):
        x = landmarks[i] - wrist[0]
        y = landmarks[i + 1] - wrist[1]
        z = landmarks[i + 2] - wrist[2]
        translated.extend([x, y, z])
    points = np.array(translated).reshape(-1, 3)
    max_dist = np.max(np.linalg.norm(points - points[0], axis=1))
    return (points / max_dist).flatten() if max_dist > 0 else points.flatten()

def get_display_text(label):
    if label == 'space':
        return 'SPACE'
    elif label == 'del':
        return 'DEL'
    else:
        return label

def main():
    # Load trained model and label encoder (which now supports A-Z, 'del', and 'space')
    model = load_model('model/asl_model.h5')
    le = joblib.load('model/label_encoder.pkl')

    # Initialize MediaPipe Hands with max 2 hands
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(static_image_mode=False,
                           max_num_hands=2,
                           min_detection_confidence=0.6,
                           min_tracking_confidence=0.5)
    mp_drawing = mp.solutions.drawing_utils

    # Webcam input
    cap = cv2.VideoCapture(0)

    # Recent predictions for left and right hands
    recent_predictions = {
        "Left": deque(maxlen=10),
        "Right": deque(maxlen=10)
    }

    print("✅ Webcam started. Show ASL letters, 'del', or 'space' with left or right hand...")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to grab frame")
            break

        frame = cv2.flip(frame, 1)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)

        if results.multi_hand_landmarks and results.multi_handedness:
            # Process each detected hand
            for idx, (hand_landmarks, handedness) in enumerate(zip(results.multi_hand_landmarks, results.multi_handedness)):
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                landmarks = []
                for lm in hand_landmarks.landmark:
                    landmarks.extend([lm.x, lm.y, lm.z])

                hand_label = handedness.classification[0].label  # 'Left' or 'Right'

                if len(landmarks) == 63:
                    input_data = np.array([normalize_landmarks(landmarks)])
                    prediction = model.predict(input_data, verbose=0)[0]
                    predicted_index = np.argmax(prediction)
                    predicted_label = le.inverse_transform([predicted_index])[0]

                    recent_predictions[hand_label].append(predicted_label)

                    # Only show detected label if it's stable and confident
                    if recent_predictions[hand_label].count(predicted_label) >= 8 and prediction[predicted_index] > 0.7:
                        text = f"{get_display_text(predicted_label)} ({hand_label})"
                        color = (0, 255, 0)  # Green for confident
                        cv2.putText(frame, text, (10, 70 + 40 * idx), cv2.FONT_HERSHEY_SIMPLEX, 1.8, color, 3)
                    else:
                        text = f"Detecting... ({hand_label})"
                        color = (0, 255, 255)  # Yellow for waiting
                        cv2.putText(frame, text, (10, 70 + 40 * idx), cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 2)

                    print(f"Predicted: {predicted_label}, Hand: {hand_label}, Confidence: {prediction[predicted_index]:.2f}")
                else:
                    cv2.putText(frame, f"❗ Landmark error ({hand_label})", (10, 50 + 40 * idx), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        else:
            # Clear predictions if no hands detected
            recent_predictions["Left"].clear()
            recent_predictions["Right"].clear()
            cv2.putText(frame, "✋ No hand detected", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 2)

        cv2.imshow("ASL Recognition (A-Z, DEL, SPACE, Left/Right Hands)", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()