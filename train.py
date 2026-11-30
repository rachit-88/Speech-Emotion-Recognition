import os
import glob
import librosa
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import confusion_matrix, classification_report
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import ReduceLROnPlateau

DATA_PATH = os.path.join("dataset", "Actor_*", "*.wav")

emotions_map = {
    '01': 'neutral',
    '02': 'calm',
    '03': 'happy',
    '04': 'sad',
    '05': 'angry',
    '06': 'fearful',
    '07': 'disgust',
    '08': 'surprised'
}

# Data Augmentation Functions
def add_noise(data):
    noise_amp = 0.035 * np.random.uniform() * np.amax(data)
    return data + noise_amp * np.random.normal(size=data.shape[0])

def pitch_shift(data, sr):
    return librosa.effects.pitch_shift(data, sr=sr, n_steps=0.7)

# Multi-Feature Extraction (MFCC + Chroma + Mel-Spectrogram = 180 features)
def extract_features_from_audio(data, sr):
    result = np.array([])
    
    # MFCC (40)
    mfcc = np.mean(librosa.feature.mfcc(y=data, sr=sr, n_mfcc=40).T, axis=0)
    result = np.hstack((result, mfcc))
    
    # Chroma (12)
    stft = np.abs(librosa.stft(data))
    chroma = np.mean(librosa.feature.chroma_stft(S=stft, sr=sr).T, axis=0)
    result = np.hstack((result, chroma))
    
    # Mel-Spectrogram (128)
    mel = np.mean(librosa.feature.melspectrogram(y=data, sr=sr).T, axis=0)
    result = np.hstack((result, mel))
    
    return result

def get_augmented_features(file_path):
    data, sr = librosa.load(file_path, duration=3, offset=0.5)
    
    # 1. Original
    res1 = extract_features_from_audio(data, sr)
    
    # 2. Noise Added
    noise_data = add_noise(data)
    res2 = extract_features_from_audio(noise_data, sr)
    
    # 3. Pitch Shifted
    pitch_data = pitch_shift(data, sr)
    res3 = extract_features_from_audio(pitch_data, sr)
    
    return [res1, res2, res3]

print("1/4: Data Augmentation aur Multi-Feature Extraction chal raha hai... (3-4 minute rukhein)")
X, y = [], []
files = glob.glob(DATA_PATH)

for file in files:
    file_name = os.path.basename(file)
    emotion_code = file_name.split("-")[2]
    emotion = emotions_map.get(emotion_code)
    
    if emotion:
        aug_features = get_augmented_features(file)
        for feat in aug_features:
            X.append(feat)
            y.append(emotion)

X = np.array(X)
y = np.array(y)

# Labels Encode karein
le = LabelEncoder()
y_encoded = to_categorical(le.fit_transform(y))

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42, stratify=y)

# Feature Scaling (Accuracy badhane ke liye zaroori)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

X_train = np.expand_dims(X_train, axis=2)
X_test = np.expand_dims(X_test, axis=2)

# 2. Upgraded Deep CNN Model
print("2/4: Upgraded Deep CNN Model train ho raha hai...")
model = Sequential([
    Conv1D(256, kernel_size=5, strides=1, padding='same', activation='relu', input_shape=(X_train.shape[1], 1)),
    BatchNormalization(),
    MaxPooling1D(pool_size=5, strides=2, padding='same'),

    Conv1D(256, kernel_size=5, strides=1, padding='same', activation='relu'),
    BatchNormalization(),
    MaxPooling1D(pool_size=5, strides=2, padding='same'),
    Dropout(0.3),

    Conv1D(128, kernel_size=5, strides=1, padding='same', activation='relu'),
    BatchNormalization(),
    MaxPooling1D(pool_size=5, strides=2, padding='same'),
    Dropout(0.3),

    Flatten(),
    Dense(64, activation='relu'),
    BatchNormalization(),
    Dropout(0.3),
    Dense(y_encoded.shape[1], activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

rlrp = ReduceLROnPlateau(monitor='val_loss', factor=0.4, verbose=1, patience=4, min_lr=0.00001)

history = model.fit(X_train, y_train, epochs=50, batch_size=64, validation_data=(X_test, y_test), callbacks=[rlrp])

# 3. Model, LabelEncoder, aur Scaler save karein
print("3/4: Model, Encoder aur Scaler save ho rahe hain...")
model.save('emotion_model.keras')
with open('label_encoder.pkl', 'wb') as f:
    pickle.dump(le, f)
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

# 4. Project Report ke liye Updated Graphs save karein
print("4/4: Updated graphs generate ho rahe hain...")
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.tight_layout()
plt.savefig('accuracy_loss_plot.png')
plt.close()

y_pred = np.argmax(model.predict(X_test), axis=1)
y_true = np.argmax(y_test, axis=1)
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=le.classes_, yticklabels=le.classes_)
plt.title('Confusion Matrix')
plt.xlabel('Predicted Emotion')
plt.ylabel('Actual Emotion')
plt.tight_layout()
plt.savefig('confusion_matrix.png')
plt.close()

print("\nClassification Report:\n", classification_report(y_true, y_pred, target_names=le.classes_))
print("SUCCESS! High-Accuracy Model aur updated graphs save ho gaye hain!")