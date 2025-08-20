import os
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import csv
import random
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical
import joblib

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
    print("🔄 Creating normalized landmark dataset...")

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)

    DATA_DIR = 'asl_alphabet_train/asl_alphabet_train'
    CSV_FILE = 'landmark.csv'

    # Step 1: Create CSV with landmarks
    with open(CSV_FILE, mode='w', newline='') as file:
        writer = csv.writer(file)
        header = ['label'] + [f'{axis}{i}' for i in range(21) for axis in ['x', 'y', 'z']]
        writer.writerow(header)

        for label in sorted(os.listdir(DATA_DIR)):
            folder = os.path.join(DATA_DIR, label)
            if not os.path.isdir(folder):
                continue

            print(f"Processing label: {label}")
            img_files = os.listdir(folder)
            random.shuffle(img_files)  # Randomize
            for img_file in img_files[:100]:  # Take max 100 images
                img_path = os.path.join(folder, img_file)
                image = cv2.imread(img_path)
                if image is None:
                    continue

                # Original image landmarks
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                result = hands.process(rgb)
                if result.multi_hand_landmarks:
                    landmarks = []
                    for lm in result.multi_hand_landmarks[0].landmark:
                        landmarks.extend([lm.x, lm.y, lm.z])
                    row = [label] + list(normalize_landmarks(landmarks))
                    writer.writerow(row)

                # Flipped image landmarks (simulate other hand)
                flipped_rgb = cv2.flip(rgb, 1)
                flipped_result = hands.process(flipped_rgb)
                if flipped_result.multi_hand_landmarks:
                    landmarks = []
                    for lm in flipped_result.multi_hand_landmarks[0].landmark:
                        landmarks.extend([lm.x, lm.y, lm.z])
                    row = [label] + list(normalize_landmarks(landmarks))
                    writer.writerow(row)

    print("✅ landmark.csv created successfully.")

    # Step 2: Load data
    df = pd.read_csv(CSV_FILE)

    # ✅ UPDATED: Include A–Z + 'del' and 'space'
    valid_labels = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ['del', 'space']
    df = df[df['label'].isin(valid_labels)]

    # Step 3: Encode data
    X = df.drop('label', axis=1).values
    y = df['label'].values

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    y_categorical = to_categorical(y_encoded)

    # Step 4: Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_categorical, test_size=0.2, random_state=42, stratify=y_encoded
    )

    # Step 5: Build & train model
    model = Sequential([
        Dense(256, activation='relu', input_shape=(X_train.shape[1],)),
        BatchNormalization(),
        Dropout(0.4),
        Dense(128, activation='relu'),
        BatchNormalization(),
        Dropout(0.3),
        Dense(64, activation='relu'),
        BatchNormalization(),
        Dropout(0.2),
        Dense(y_categorical.shape[1], activation='softmax')
    ])

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model.fit(X_train, y_train, epochs=30, batch_size=32, validation_data=(X_test, y_test), verbose=1)

    # Step 6: Save model and label encoder
    if not os.path.exists('model'):
        os.makedirs('model')

    model.save("model/asl_model.h5")
    joblib.dump(le, "model/label_encoder.pkl")

    print("✅ Model and label encoder saved successfully with 'del' and 'space' labels.")

if __name__ == "__main__":
    main()