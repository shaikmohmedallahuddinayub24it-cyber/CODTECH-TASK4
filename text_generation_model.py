import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# -----------------------
# IMPROVED DATASET
# -----------------------
data = [
    "education improves knowledge skills and thinking ability",
    "modern education uses digital tools and technology",
    "students learn better with practical applications",
    "artificial intelligence improves smart learning systems",
    "machine learning helps prediction and decision making",
    "data science extracts useful insights from data",
    "deep learning models improve accuracy of predictions",
    "neural networks are inspired by human brain structure",
    "technology transforms education and learning systems",
    "online platforms make education accessible worldwide",
    "python is widely used in artificial intelligence",
    "automation improves productivity in industries",
    "big data helps organizations make better decisions",
    "learning new skills improves career opportunities"
]

# -----------------------
# TOKENIZATION
# -----------------------
tokenizer = Tokenizer()
tokenizer.fit_on_texts(data)

total_words = len(tokenizer.word_index) + 1

input_sequences = []

for line in data:
    token_list = tokenizer.texts_to_sequences([line])[0]
    for i in range(1, len(token_list)):
        input_sequences.append(token_list[:i+1])

max_len = max(len(x) for x in input_sequences)

input_sequences = pad_sequences(input_sequences, maxlen=max_len, padding='pre')

X = input_sequences[:, :-1]
y = input_sequences[:, -1]

# -----------------------
# MODEL
# -----------------------
model = Sequential([
    Embedding(total_words, 64, input_length=max_len-1),
    LSTM(150),
    Dense(total_words, activation='softmax')
])

model.compile(loss='sparse_categorical_crossentropy', optimizer='adam')
model.fit(X, y, epochs=200, verbose=1)

# -----------------------
# IMPROVED GENERATION FUNCTION
# -----------------------
def generate_text(seed_text, next_words=6, temperature=1.4):
    used = set()

    for _ in range(next_words):
        token_list = tokenizer.texts_to_sequences([seed_text])[0]
        token_list = pad_sequences([token_list], maxlen=max_len-1, padding='pre')

        preds = model.predict(token_list, verbose=0)[0]

        # temperature scaling
        preds = np.log(preds + 1e-8) / temperature
        preds = np.exp(preds) / np.sum(np.exp(preds))

        # repetition penalty
        for i in used:
            if i < len(preds):
                preds[i] *= 0.01

        preds = preds / np.sum(preds)

        next_index = np.random.choice(len(preds), p=preds)

        next_word = tokenizer.index_word.get(next_index, "")

        # avoid repetition in sentence
        if next_word in seed_text.split():
            continue

        seed_text += " " + next_word
        used.add(next_index)

    return seed_text

# -----------------------
# RUN PROJECT
# -----------------------
seed_text = input("Enter a topic: ")
result = generate_text(seed_text, next_words=6)

print("\nGenerated Text:\n")
print(result)
