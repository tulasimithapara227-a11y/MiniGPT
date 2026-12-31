# 🤖 MiniGPT – Custom GPT Language Model

A custom GPT-style text generation chatbot built using Python, PyTorch and Transformer Architecture.

## 📌 About the Project

MiniGPT is a learning-scale Generative AI project that demonstrates how a simplified GPT-style language model works.

It uses character-level tokenization, causal self-attention and Transformer blocks to learn patterns from text and generate new text.

## ✨ Features

- Character-level Tokenization
- Causal Self-Attention Mechanism
- Multi-Head Attention
- Transformer Architecture
- Custom GPT Model Training
- AI Text Generation
- Interactive Streamlit Chatbot
- Conversation History
- Model Evaluation using Loss and Perplexity

## 🛠️ Technologies Used

- Python 3.12
- PyTorch
- NumPy
- Streamlit
- Deep Learning
- Transformer Architecture
- Git and GitHub

## 📂 Project Structure

```text
MiniGPT/
├── dataset/
│   └── input.txt
├── tokenizer/
│   └── tokenizer.py
├── model/
│   ├── attention.py
│   └── gpt_model.py
├── training/
│   └── train.py
├── chatbot/
│   └── generate.py
├── dashboard/
│   └── app.py
├── evaluation/
│   └── evaluate.py
├── saved_model/
│   └── model.pth
├── requirements.txt
└── README.md
```

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd MiniGPT
```

### 2. Create virtual environment

```bash
python -m venv venv
```

### 3. Activate environment

Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

## 🚀 How to Run

### Train the model

```bash
python -m training.train
```

### Generate text

```bash
python -m chatbot.generate
```

### Launch the chatbot

```bash
python -m streamlit run dashboard/app.py
```

## 📊 Model Evaluation

The project evaluates the trained model using:

- Validation Loss
- Perplexity
- Total Model Parameters

## 🎯 Learning Outcomes

- Understanding GPT architecture
- Implementing Transformer blocks
- Learning self-attention mechanisms
- Training a language model using PyTorch
- Building an interactive AI chatbot
- Understanding the Generative AI workflow

## 🔮 Future Improvements

- Improve training dataset
- Add larger training corpus
- Improve text generation quality
- Add downloadable chat history
- Deploy chatbot online
- Experiment with larger Transformer models

## 👩‍💻 Author

**Computer Engineering Student**

### ⭐ MiniGPT

Built with Python, PyTorch and a passion for Artificial Intelligence and Machine Learning.

If you find this project interesting, consider giving it a star!
