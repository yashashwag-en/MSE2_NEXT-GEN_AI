#!/usr/bin/env python3

import json
import os
import pickle
import random
import sys
import numpy as np
import nltk
from nltk.stem import WordNetLemmatizer
from sklearn.preprocessing import LabelEncoder

# Download required NLTK data
for resource in ("punkt", "wordnet"):
    nltk.download(resource, quiet=True)

# ── CONFIG ───────────────────────────────────────────────
HIDDEN_SIZE = 64
LEARNING_RATE = 0.005
EPOCHS = 600
CONFIDENCE_THRESHOLD = 0.5   # ✅ Fixed
INTENTS_FILE = "intents.json"
MODEL_DIR = "model_artifacts"
# ─────────────────────────────────────────────────────────

lemmatizer = WordNetLemmatizer()


# ── PREPROCESSING ─────────────────────────────────────────

def preprocess(text: str):
    tokens = nltk.word_tokenize(text.lower())
    # ✅ KEEP WORDS (NOT digits)
    tokens = [lemmatizer.lemmatize(tok) for tok in tokens if tok.isalpha()]
    return tokens


def build_vocabulary(intents):
    vocab = set()

    for intent in intents["intents"]:
        for pattern in intent["patterns"]:
            tokens = preprocess(pattern)
            vocab.update(tokens)

    if len(vocab) == 0:
        raise ValueError("❌ Vocabulary is empty — preprocessing is wrong!")

    return {w: i for i, w in enumerate(sorted(vocab))}


def _one_hot(idx, size):
    vec = np.zeros((size, 1))
    vec[idx] = 1.0   # ✅ FIXED
    return vec


def tokens_to_vectors(tokens, vocab):
    size = len(vocab)
    vecs = [_one_hot(vocab[t], size) for t in tokens if t in vocab]

    if not vecs:
        return [np.zeros((size, 1))]

    return vecs


# ── MODEL ────────────────────────────────────────────────

class VanillaRNN:
    def __init__(self, input_size, hidden_size, output_size, lr):
        if input_size == 0:
            raise ValueError("❌ Input size is 0 → vocab failed")

        self.lr = lr
        self.hidden_size = hidden_size

        self.Wxh = np.random.randn(hidden_size, input_size) * np.sqrt(2 / input_size)
        self.Whh = np.random.randn(hidden_size, hidden_size) * np.sqrt(2 / hidden_size)
        self.Why = np.random.randn(output_size, hidden_size) * np.sqrt(2 / hidden_size)

        self.bh = np.zeros((hidden_size, 1))
        self.by = np.zeros((output_size, 1))

    def forward(self, inputs):
        h = np.zeros((self.hidden_size, 1))
        self.last_inputs = inputs
        self.last_hs = {0: h}

        for i, x in enumerate(inputs):
            h = np.tanh(self.Wxh @ x + self.Whh @ h + self.bh)
            self.last_hs[i + 1] = h

        y = self.Why @ h + self.by
        return softmax(y)

    def backward(self, probs, target):
        n = len(self.last_inputs)

        d_y = probs.copy()
        d_y[target] -= 1

        d_Why = d_y @ self.last_hs[n].T
        d_by = d_y

        d_Wxh = np.zeros_like(self.Wxh)
        d_Whh = np.zeros_like(self.Whh)
        d_bh = np.zeros_like(self.bh)

        d_h = self.Why.T @ d_y

        for t in reversed(range(n)):
            # ✅ FIXED TANH DERIVATIVE
            temp = (1 - self.last_hs[t + 1] ** 2) * d_h

            d_bh += temp
            d_Wxh += temp @ self.last_inputs[t].T
            d_Whh += temp @ self.last_hs[t].T

            d_h = self.Whh.T @ temp

        for d in [d_Wxh, d_Whh, d_Why, d_bh, d_by]:
            np.clip(d, -5, 5, out=d)

        self.Wxh -= self.lr * d_Wxh
        self.Whh -= self.lr * d_Whh
        self.Why -= self.lr * d_Why
        self.bh -= self.lr * d_bh
        self.by -= self.lr * d_by

        return -np.log(probs[target, 0] + 1e-8)


def softmax(x):
    x = x - np.max(x)
    e = np.exp(x)
    return e / np.sum(e)


# ── TRAINING ─────────────────────────────────────────────

def prepare_data(intents, vocab, encoder):
    data = []
    classes = list(encoder.classes_)

    for intent in intents["intents"]:
        idx = classes.index(intent["tag"])

        for pattern in intent["patterns"]:
            tokens = preprocess(pattern)
            vecs = tokens_to_vectors(tokens, vocab)
            data.append((vecs, idx))

    return data


def train(intents):
    print("Building vocab...")
    vocab = build_vocabulary(intents)

    tags = [i["tag"] for i in intents["intents"]]
    encoder = LabelEncoder()
    encoder.fit(tags)

    data = prepare_data(intents, vocab, encoder)

    print("Vocab size:", len(vocab))
    print("Samples:", len(data))

    rnn = VanillaRNN(len(vocab), HIDDEN_SIZE, len(tags), LEARNING_RATE)

    for epoch in range(EPOCHS):
        random.shuffle(data)
        loss = 0
        correct = 0

        for x, y in data:
            probs = rnn.forward(x)
            loss += rnn.backward(probs, y)

            if np.argmax(probs) == y:
                correct += 1

        if epoch % 100 == 0:
            print(f"Epoch {epoch} | Loss {loss/len(data):.4f} | Acc {correct/len(data):.2%}")

    os.makedirs(MODEL_DIR, exist_ok=True)

    rnn.save = lambda path: np.savez(
        path,
        Wxh=rnn.Wxh, Whh=rnn.Whh, Why=rnn.Why,
        bh=rnn.bh, by=rnn.by
    )

    rnn.save(os.path.join(MODEL_DIR, "model.npz"))

    with open(os.path.join(MODEL_DIR, "vocab.pkl"), "wb") as f:
        pickle.dump(vocab, f)

    with open(os.path.join(MODEL_DIR, "encoder.pkl"), "wb") as f:
        pickle.dump(encoder, f)

    return rnn, vocab, encoder


# ── CHAT ────────────────────────────────────────────────

def predict(text, rnn, vocab, encoder):
    tokens = preprocess(text)
    vecs = tokens_to_vectors(tokens, vocab)

    probs = rnn.forward(vecs)
    idx = np.argmax(probs)

    return encoder.classes_[idx], probs[idx][0]


def get_response(tag, intents):
    for i in intents["intents"]:
        if i["tag"] == tag:
            return random.choice(i["responses"])
    return "I don't understand."


def chat(intents, rnn, vocab, encoder):
    print("\nChatbot ready! Type 'exit'\n")

    while True:
        msg = input("You: ")

        if msg.lower() in ["exit", "quit"]:
            break

        tag, conf = predict(msg, rnn, vocab, encoder)

        print(f"(confidence: {conf:.2f})")

        if conf < CONFIDENCE_THRESHOLD:
            print("Bot: I don't understand\n")
        else:
            print("Bot:", get_response(tag, intents), "\n")


# ── MAIN ────────────────────────────────────────────────

def main():
    with open(INTENTS_FILE) as f:
        intents = json.load(f)

    rnn, vocab, encoder = train(intents)
    chat(intents, rnn, vocab, encoder)


if __name__ == "__main__":
    main()