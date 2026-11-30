import streamlit as st
import librosa
import numpy as np
import pickle
import pandas as pd
from tensorflow.keras.models import load_model

st.set_page_config(page_title="Speech Emotion Recognition", page_icon="🎙️", layout="centered")

@st.cache_resource
def load_assets():
    model = load_model('emotion_model.keras')
    with open('label_encoder.pkl', 'rb') as f:
        le = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    return model, le, scaler

model, le, scaler = load_assets()

def extract_features(audio_source):
    data, sr = librosa.load(audio_source, duration=3, offset=0.5)
    result = np.array([])
    
    mfcc = np.mean(librosa.feature.mfcc(y=data, sr=sr, n_mfcc=40).T, axis=0)
    result = np.hstack((result, mfcc))
    
    stft = np.abs(librosa.stft(data))
    chroma = np.mean(librosa.feature.chroma_stft(S=stft, sr=sr).T, axis=0)
    result = np.hstack((result, chroma))
    
    mel = np.mean(librosa.feature.melspectrogram(y=data, sr=sr).T, axis=0)
    result = np.hstack((result, mel))
    
    return result

def predict_emotion(audio_source):
    features = extract_features(audio_source)
    features_scaled = scaler.transform([features])
    features_final = np.expand_dims(features_scaled, axis=2)
    
    prediction = model.predict(features_final)[0]
    predicted_label = le.inverse_transform([np.argmax(prediction)])[0]
    confidence = np.max(prediction) * 100
    return predicted_label, confidence, prediction

st.title("🎙️ Speech Emotion Recognition System")
st.markdown("High-Accuracy Emotion Detection using **MFCC + Chroma + Mel-Spectrogram** & **Deep Conv1D**.")

tab1, tab2 = st.tabs(["📁 Upload Audio (.wav)", "🎤 Record Live Voice"])

with tab1:
    uploaded_file = st.file_uploader("Ek .wav audio file upload karein", type=["wav"])
    if uploaded_file is not None:
        st.audio(uploaded_file, format='audio/wav')
        if st.button("Detect Emotion", key="btn1"):
            with st.spinner("Analyzing audio..."):
                emotion, conf, probs = predict_emotion(uploaded_file)
                st.success(f"**Detected Emotion:** {emotion.upper()} ({conf:.2f}% confidence)")
                
                prob_df = pd.DataFrame({
                    'Emotion': [e.capitalize() for e in le.classes_],
                    'Probability (%)': probs * 100
                }).set_index('Emotion')
                st.bar_chart(prob_df)

with tab2:
    recorded_audio = st.audio_input("Mic icon par click karke 3-4 second kuch bolein")
    if recorded_audio is not None:
        if st.button("Detect Live Emotion", key="btn2"):
            with st.spinner("Analyzing voice..."):
                emotion, conf, probs = predict_emotion(recorded_audio)
                st.success(f"**Detected Emotion:** {emotion.upper()} ({conf:.2f}% confidence)")
                
                prob_df = pd.DataFrame({
                    'Emotion': [e.capitalize() for e in le.classes_],
                    'Probability (%)': probs * 100
                }).set_index('Emotion')
                st.bar_chart(prob_df)