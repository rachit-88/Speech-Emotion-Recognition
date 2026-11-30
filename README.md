# 🎙️ Speech Emotion Recognition (SER) System

An end-to-end Deep Learning application that recognizes human emotions from speech audio in real time using **Librosa** for acoustic feature extraction, a **1D Convolutional Neural Network (CNN)** trained on augmented audio data, and **Streamlit** for interactive web deployment.

---

## 📌 Key Features
* **Multi-Feature Extraction:** Extracts 180 acoustic features per audio sample combining **MFCCs (40)**, **Chroma (12)**, and **Mel-Spectrogram (128)**.
* **Data Augmentation:** Expands the training dataset 3x (from 1,440 to 4,320 samples) via Gaussian white noise injection and pitch shifting to improve generalization.
* **8 Emotion Classes:** Classifies audio into *Neutral, Calm, Happy, Sad, Angry, Fearful, Disgust,* and *Surprised*.
* **Interactive Web App:** Supports `.wav` file uploads and live microphone recording with confidence probability bar charts.

---

## 🛠️ Tech Stack
* **Language:** Python 3.x
* **Audio Processing:** Librosa, SoundFile
* **Deep Learning & ML:** TensorFlow / Keras, Scikit-Learn, NumPy, Pandas
* **Visualization & UI:** Matplotlib, Seaborn, Streamlit

---

## 📊 Model Performance & Visualizations

### Training & Validation Accuracy / Loss
![Accuracy and Loss Plot](accuracy_loss_plot.png)

### Confusion Matrix
![Confusion Matrix](confusion_matrix.png)

---

## 🚀 How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/YOUR_USERNAME/Speech-Emotion-Recognition.git](https://github.com/YOUR_USERNAME/Speech-Emotion-Recognition.git)
   cd Speech-Emotion-Recognition