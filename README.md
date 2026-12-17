# Emotion Recognition From Speech

## Overview
This project recognizes human emotions from speech audio using deep learning and speech signal processing techniques. The model analyzes audio recordings and predicts emotions such as happy, sad, angry, fearful, calm, and surprised.

The project uses MFCC feature extraction and an LSTM neural network for emotion classification.

---

## Objective
The objective of this project is to identify human emotions from speech audio using machine learning and deep learning techniques.

---

## Dataset
Dataset used:
RAVDESS Emotional Speech Audio Dataset

Dataset Link:
https://www.kaggle.com/datasets/uwrfkaggler/ravdess-emotional-speech-audio

---

## Features Used
The following techniques were used in this project:

- MFCC Feature Extraction
- Audio Signal Processing
- Emotion Label Encoding
- LSTM Deep Learning Model

---

## Technologies Used
- Python
- NumPy
- Pandas
- Librosa
- TensorFlow
- Scikit-learn

---

## Deep Learning Model
### LSTM (Long Short-Term Memory)
LSTM is a type of recurrent neural network used for sequential and audio data processing. It helps in learning patterns from speech signals for emotion recognition.

---

## Project Workflow
1. Dataset Collection
2. Audio Preprocessing
3. MFCC Feature Extraction
4. Label Encoding
5. Data Splitting
6. Model Building
7. Model Training
8. Emotion Prediction
9. Model Evaluation

---

## Emotions Predicted
The model can recognize emotions such as:

- Neutral
- Calm
- Happy
- Sad
- Angry
- Fearful
- Disgust
- Surprised

---

## Evaluation
The model performance is evaluated using:
- Accuracy Score
- Training Loss
- Validation Accuracy

---

## Output
The system predicts emotions from speech audio samples.

Example Output:

```text
Predicted Emotion : happy
```

---

## Future Improvements
- Improve model accuracy using CNN-LSTM architecture
- Add real-time microphone emotion detection
- Deploy as a web application
- Use larger speech emotion datasets

---

## Project Structure

```text
Emotion_Recognition_From_Speech/
│
├── model.py
├── README.md
└── requirements.txt
```

---

## Author
Vrinda
