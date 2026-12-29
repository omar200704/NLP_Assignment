import streamlit as st
import numpy as np
import pickle
import json
import tensorflow as tf
import torch
import re
import nltk
import emoji
import contractions
from transformers import AutoTokenizer,AutoModelForSequenceClassification
from tensorflow.keras.preprocessing.sequence import pad_sequences
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'@\w+', '', text)
    text = emoji.demojize(text)
    text = contractions.fix(text)
    text = text.replace('#', '')
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    negations = {'not', 'no', 'nor', 'never'}
    stop_words = stop_words - negations
    tokens = [word for word in tokens if word not in stop_words]
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(word)for word in tokens]
    return ' '.join(tokens)

lstm_model = tf.keras.models.load_model('saved_models/lstm_model.keras')
rnn_model = tf.keras.models.load_model('saved_models/rnn_model.keras')

with open('saved_models/keras_tokenizer.pkl', 'rb') as file:
    tokenizer = pickle.load(file)

with open('saved_models/label_encoder.pkl', 'rb') as file:
    encoder = pickle.load(file)

with open('saved_models/sequence_config.json', 'r') as file:
    config = json.load(file)

max_length = config['max_len']

bert_path = 'saved_models/bert_sentiment_model'
bert_tokenizer = AutoTokenizer.from_pretrained(bert_path)
bert_model = AutoModelForSequenceClassification.from_pretrained(bert_path,device_map=None,low_cpu_mem_usage=False)

bert_model.eval()

st.title("Sentiment Analysis App")
st.write("Enter a tweet to predict its sentiment")
text = st.text_area("Enter your text")
model_choice = st.selectbox("Choose Model",["LSTM", "RNN", "DistilBERT"])
predict = st.button("Predict")

if predict:
    if text.strip() == "":
        st.warning("Please enter text.")
    else:
        if model_choice == "LSTM":
            sequence = tokenizer.texts_to_sequences([preprocess_text(text)])
            padded = pad_sequences(sequence,maxlen=max_length)
            prediction = lstm_model.predict(padded,verbose=0)

        elif model_choice == "RNN":
            sequence = tokenizer.texts_to_sequences([preprocess_text(text)])
            padded = pad_sequences(sequence,maxlen=max_length)
            prediction = rnn_model.predict(padded,verbose=0)

        else:
            inputs = bert_tokenizer(text,return_tensors="pt",truncation=True,padding=True,max_length=128)
            with torch.no_grad():
                outputs = bert_model(**inputs)
                prediction = torch.softmax(outputs.logits,dim=1).numpy()

        predicted_class = np.argmax(prediction)
        sentiment = encoder.inverse_transform([predicted_class])[0]
        st.write("Predicted Sentiment:",sentiment)
        st.write("Confidence:",f"{np.max(prediction) * 100:.2f}%")


