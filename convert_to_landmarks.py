import os
import cv2
import mediapipe as mp
import csv
import numpy as np
import random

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

def main():
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)

    DATA_DIR = 'asl_alphabet_train/asl_alphabet_train'
    CSV_FILE = 'landmark.csv'

    with open(CSV_FILE, mode='w', newline='') as file:
        writer = csv.writer(file)
        header = ['label'] + [f'{axis}{i}' for i in range(21) for axis in ['x', 'y', 'z']]
        writer.writerow(header)

        for label in sorted(os.listdir(DATA_DIR)):
            folder = os.path.join(DATA_DIR, label)
            if not os.path.isdir(folder):
                continue
            print(f"Processing: {label}")

            img_files = os.listdir(folder)
            random.shuffle(img_files)  # Shuffle for randomness

            for img_file in img_files[:100]:  # Random 100 images per label
                img_path = os.path.join(folder, img_file)
                image = cv2.imread(img_path)
                if image is None:
                    continue

                # Process original image
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                result = hands.process(rgb)
                if result.multi_hand_landmarks:
                    row = [label]
                    landmarks = []
                    for lm in result.multi_hand_landmarks[0].landmark:
                        landmarks.extend([lm.x, lm.y, lm.z])
                    row.extend(normalize_landmarks(landmarks))
                    writer.writerow(row)

                # Process flipped image (mirror for other hand)
                flipped_rgb = cv2.flip(rgb, 1)
                flipped_result = hands.process(flipped_rgb)
                if flipped_result.multi_hand_landmarks:
                    row = [label]
                    landmarks = []
                    for lm in flipped_result.multi_hand_landmarks[0].landmark:
                        landmarks.extend([lm.x, lm.y, lm.z])
                    row.extend(normalize_landmarks(landmarks))
                    writer.writerow(row)

    print("✅ Normalized landmark.csv created with both left and right hand samples (randomized 100 per label).")

if __name__ == "__main__":
    main()