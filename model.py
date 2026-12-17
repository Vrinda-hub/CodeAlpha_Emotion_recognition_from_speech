import os
import numpy as np
import pandas as pd
import librosa

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import LSTM
from tensorflow.keras.layers import Dropout

# dataset path
import kagglehub
import os

# download ravdess dataset automatically
path = kagglehub.dataset_download(
    "uwrfkaggler/ravdess-emotional-speech-audio"
)

print("Dataset Path :", path)

# lists
features = []
labels = []

# function for extracting mfcc features
def extract_features(file_path):

    audio, sample_rate = librosa.load(
        file_path,
        duration=3,
        offset=0.5
    )

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sample_rate,
        n_mfcc=40
    )

    mfcc_scaled = np.mean(mfcc.T, axis=0)

    return mfcc_scaled

# reading dataset
# reading dataset
for root, dirs, files in os.walk(path):

    for file in files:

        if file.endswith(".wav"):

            file_path = os.path.join(root, file)

            data = extract_features(file_path)

            features.append(data)

            # extracting emotion label
            emotion_code = file.split("-")[2]

            emotion_dict = {
                "01": "neutral",
                "02": "calm",
                "03": "happy",
                "04": "sad",
                "05": "angry",
                "06": "fearful",
                "07": "disgust",
                "08": "surprised"
            }

            labels.append(
                emotion_dict.get(emotion_code)
            )

# converting into array
x = np.array(features)
y = np.array(labels)

# encoding labels
le = LabelEncoder()

y = le.fit_transform(y)

# reshaping for lstm
x = x.reshape(x.shape[0], x.shape[1], 1)

# train test split
x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)

# building model
model = Sequential()

model.add(
    LSTM(
        128,
        input_shape=(x.shape[1], 1),
        return_sequences=False
    )
)

model.add(Dropout(0.3))

model.add(Dense(64, activation='relu'))

model.add(Dropout(0.3))

model.add(Dense(len(np.unique(y)), activation='softmax'))

# compile model
model.compile(
    loss='sparse_categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

# training model
history = model.fit(
    x_train,
    y_train,
    epochs=30,
    batch_size=32,
    validation_data=(x_test, y_test)
)

# evaluating model
loss, accuracy = model.evaluate(x_test, y_test)

print("\nModel Accuracy :", accuracy)

# prediction
sample = x_test[0].reshape(1, x.shape[1], 1)

prediction = model.predict(sample)

emotion = le.inverse_transform([np.argmax(prediction)])

print("\nPredicted Emotion :", emotion[0])
