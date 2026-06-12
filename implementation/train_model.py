from pathlib import Path
import pickle

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from tensorflow.keras.models import Sequential

from tensorflow.keras.layers import (
    Embedding,
    GRU,
    Dense,
    Dropout
)

from tensorflow.keras.preprocessing.text import Tokenizer

from tensorflow.keras.preprocessing.sequence import (
    pad_sequences
)

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR /
    "data" /
    "ag_news_processed.csv"
)

MODELS_DIR = (
    BASE_DIR /
    "models"
)

MODELS_DIR.mkdir(
    exist_ok=True
)

df = pd.read_csv(DATA_PATH)

X = df["text"]

y = df["category"]

# ===================================
# Label Encoding
# ===================================

encoder = LabelEncoder()

y = encoder.fit_transform(y)

pickle.dump(
    encoder,
    open(
        MODELS_DIR /
        "label_encoder.pkl",
        "wb"
    )
)

# ===================================
# Tokenizer
# ===================================

VOCAB_SIZE = 15000

tokenizer = Tokenizer(
    num_words=VOCAB_SIZE,
    oov_token="<OOV>"
)

tokenizer.fit_on_texts(X)

pickle.dump(
    tokenizer,
    open(
        MODELS_DIR /
        "tokenizer.pkl",
        "wb"
    )
)

X = tokenizer.texts_to_sequences(X)

MAX_LENGTH = 200

X = pad_sequences(
    X,
    maxlen=MAX_LENGTH,
    padding="post"
)

# ===================================
# Split
# ===================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ===================================
# GRU MODEL
# ===================================

model = Sequential()

model.add(
    Embedding(
        VOCAB_SIZE,
        128,
        input_length=MAX_LENGTH
    )
)

model.add(
    GRU(
        128
    )
)

model.add(
    Dropout(0.3)
)

model.add(
    Dense(
        64,
        activation="relu"
    )
)

model.add(
    Dense(
        4,
        activation="softmax"
    )
)

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

model.fit(
    X_train,
    y_train,
    validation_split=0.1,
    epochs=5,
    batch_size=64
)

model.save(
    MODELS_DIR /
    "gru_model.keras"
)

print(
    "Model Saved Successfully"
)