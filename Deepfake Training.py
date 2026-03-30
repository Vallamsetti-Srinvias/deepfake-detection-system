import os
import cv2
import numpy as np
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

# Path to the dataset directory
DATASET_PATH = "/path/to/kaggle/dataset"

# Parameters
IMG_SIZE = 128
SEQUENCE_LENGTH = 30

# Function to extract frames from a video file
def extract_frames(video_path, sequence_length=SEQUENCE_LENGTH):
    cap = cv2.VideoCapture(video_path)
    frames = []
    while len(frames) < sequence_length:
        ret, frame = cap.read()
        if not ret:
            break
        # Resize to IMG_SIZE
        frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
        frames.append(frame)
    
    # Pad sequence if it's shorter than SEQUENCE_LENGTH
    while len(frames) < sequence_length:
        frames.append(np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8))
    
    cap.release()
    return np.array(frames)

# Prepare dataset
X = []
y = []

for label in ["real", "fake"]:
    label_dir = os.path.join(DATASET_PATH, label)
    for video_name in os.listdir(label_dir):
        video_path = os.path.join(label_dir, video_name)
        frames = extract_frames(video_path)
        X.append(frames)
        y.append(0 if label == "real" else 1)

X = np.array(X)
y = to_categorical(y, num_classes=2)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training data shape: {X_train.shape}, Test data shape: {X_test.shape}")

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, LSTM, TimeDistributed, Dropout, BatchNormalization

# Define the LSTM-CNN model
def create_lstm_cnn_model(input_shape):
    model = Sequential()
    
    # CNN layers for spatial feature extraction (applied to each frame)
    model.add(TimeDistributed(Conv2D(32, (3, 3), activation='relu', padding='same'), input_shape=input_shape))
    model.add(TimeDistributed(BatchNormalization()))
    model.add(TimeDistributed(MaxPooling2D((2, 2))))
    
    model.add(TimeDistributed(Conv2D(64, (3, 3), activation='relu', padding='same')))
    model.add(TimeDistributed(BatchNormalization()))
    model.add(TimeDistributed(MaxPooling2D((2, 2))))
    
    model.add(TimeDistributed(Conv2D(128, (3, 3), activation='relu', padding='same')))
    model.add(TimeDistributed(BatchNormalization()))
    model.add(TimeDistributed(MaxPooling2D((2, 2))))
    
    # Flatten the frames
    model.add(TimeDistributed(Flatten()))
    
    # LSTM for temporal sequence modeling
    model.add(LSTM(64, return_sequences=False))
    
    # Fully connected layers
    model.add(Dense(128, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(64, activation='relu'))
    model.add(Dropout(0.5))
    
    # Output layer for binary classification (real/fake)
    model.add(Dense(2, activation='softmax'))
    
    return model

input_shape = (SEQUENCE_LENGTH, IMG_SIZE, IMG_SIZE, 3)
model = create_lstm_cnn_model(input_shape)
model.summary()


# Compile the model
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Train the model
history = model.fit(X_train, y_train, epochs=20, batch_size=16, validation_data=(X_test, y_test))

# Save the model
model.save('model.h5')