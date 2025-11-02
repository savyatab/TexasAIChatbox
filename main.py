import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam
import numpy as np
import nltk
from nltk.stem import LancasterStemmer
import random
import json
import pickle

stemmer = LancasterStemmer()
nltk.download('punkt')  # Correct tokenizer

# Load intents
with open('intents.json') as file:
    data = json.load(file)

# Preprocess data
try:
    with open("data.pickle", "rb") as f:
        words, labels, training, output = pickle.load(f)
except:
    words = []
    labels = []
    docs_x = []
    docs_y = []

    for intent in data["intents"]:
        for pattern in intent["patterns"]:
            wrds = nltk.word_tokenize(pattern)
            words.extend(wrds)
            docs_x.append(wrds)
            docs_y.append(intent["tag"])
        if intent["tag"] not in labels:
            labels.append(intent["tag"])

    words = [stemmer.stem(w.lower()) for w in words if w != "?"]
    words = sorted(list(set(words)))
    labels = sorted(labels)

    training = []
    output = []

    out_empty = [0] * len(labels)

    for x, doc in enumerate(docs_x):
        bag = [1 if stemmer.stem(w.lower()) in [stemmer.stem(t.lower()) for t in doc] else 0 for w in words]
        training.append(bag)
        output_row = out_empty[:]
        output_row[labels.index(docs_y[x])] = 1
        output.append(output_row)

    training = np.array(training)
    output = np.array(output)

    with open("data.pickle", "wb") as f:
        pickle.dump((words, labels, training, output), f)

# Build Keras model
model = Sequential([
    Dense(12, input_shape=(len(training[0]),), activation='relu'),
    Dense(12, activation='relu'),
    Dense(len(output[0]), activation='softmax')
])

model.compile(loss='categorical_crossentropy', optimizer=Adam(learning_rate=0.01), metrics=['accuracy'])

# Train or load model
try:
    model.load_weights("model_weights.weights.h5")  # Updated filename
except:
    model.fit(training, output, epochs=200, batch_size=12, verbose=1)
    model.save_weights("model_weights.weights.h5")  # Updated filename

# Helper function
def bag_of_words(s, words):
    bag = [0] * len(words)
    s_words = nltk.word_tokenize(s)
    s_words = [stemmer.stem(word.lower()) for word in s_words]

    for i, w in enumerate(words):
        if w in s_words:
            bag[i] = 1
    return np.array(bag)

# Chat function
def chat():
    print("Start talking with the Bot of Texas College! (type 'quit' to exit)")
    while True:
        inp = input("YOU: ")
        if inp.lower() == "quit":
            break

        bow = bag_of_words(inp, words)
        results = model.predict(np.array([bow]))[0]
        results_index = np.argmax(results)
        tag = labels[results_index]

        if results[results_index] > 0.4:
            for tg in data["intents"]:
                if tg["tag"] == tag:
                    responses = tg["responses"]
                    print("BOT:", random.choice(responses))
        else:
            print("BOT: Sorry, I didn't understand that.")

# Run chatbot
chat()
