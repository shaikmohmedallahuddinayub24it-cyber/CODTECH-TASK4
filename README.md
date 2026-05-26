# CODTECH TASK-4

## LSTM Text Generation using Deep Learning

This project demonstrates text generation using an LSTM (Long Short-Term Memory) neural network built with TensorFlow and Keras. The model learns patterns from text data and generates new meaningful sentences based on a given input seed.

---

## Objective
To build a deep learning model capable of learning word sequences and generating human-like text using LSTM architecture.

---

## Model Architecture
- Embedding Layer for word representation
- LSTM Layer with 100 units
- Dense Output Layer with Softmax activation

---

## Workflow
1. Data preprocessing and tokenization
2. Converting text into sequences
3. Padding sequences for uniform input size
4. Building LSTM neural network
5. Training the model on text corpus
6. Generating new text using seed input

---

## Training Details
- Epochs: 100
- Loss Function: Sparse Categorical Crossentropy
- Optimizer: Adam

---

## Example Output

Input:
artificial intelligence

Generated Output:
artificial intelligence helps connects better world learning

---

## Technologies Used
- Python
- TensorFlow
- Keras
- NumPy

---

## How to Run
1. Open the notebook in Google Colab
2. Run all cells in order
3. Enter a seed text when prompted
4. View generated text output

---

## Project Purpose
This project is part of the CODTECH internship tasks and demonstrates the use of LSTM neural networks for natural language processing and text generation.
