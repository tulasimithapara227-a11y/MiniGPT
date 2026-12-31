
import torch
import torch.nn as nn
import torch.optim as optim

from tokenizer.tokenizer import CharTokenizer
from model.gpt_model import GPTLanguageModel


# 1. Configuration
BATCH_SIZE = 16
BLOCK_SIZE = 64
MAX_ITERATIONS = 500
LEARNING_RATE = 0.001

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Training device:", DEVICE)


# 2. Load dataset
with open("dataset/input.txt", "r", encoding="utf-8") as file:
    text = file.read()

if len(text) <= BLOCK_SIZE + 1:
    raise ValueError("Dataset is too small for training.")


# 3. Initialize tokenizer
tokenizer = CharTokenizer(text)

vocab_size = tokenizer.vocab_size

print("Dataset characters:", len(text))
print("Vocabulary size:", vocab_size)


# 4. Encode complete dataset
data = torch.tensor(
    tokenizer.encode(text),
    dtype=torch.long
)

# 5. Split training and validation data
split_index = int(0.9 * len(data))

train_data = data[:split_index]
val_data = data[split_index:]


# 6. Create training batches
def get_batch(split):

    source = train_data if split == "train" else val_data

    ix = torch.randint(
        len(source) - BLOCK_SIZE - 1,
        (BATCH_SIZE,)
    )

    x = torch.stack([
        source[i:i + BLOCK_SIZE] for i in ix
    ])

    y = torch.stack([
        source[i + 1:i + BLOCK_SIZE + 1] for i in ix
    ])

    return x.to(DEVICE), y.to(DEVICE)


# 7. Create GPT model
model = GPTLanguageModel(
    vocab_size=vocab_size,
    n_embd=128,
    block_size=BLOCK_SIZE,
    num_heads=4,
    num_layers=4,
    dropout=0.1
).to(DEVICE)

print(
    "Model parameters:",
    sum(p.numel() for p in model.parameters())
)


# 8. Optimizer
optimizer = optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)


# 9. Training loop
for iteration in range(MAX_ITERATIONS):

    model.train()

    x, y = get_batch("train")

    logits, loss = model(x, y)

    optimizer.zero_grad(set_to_none=True)

    loss.backward()

    optimizer.step()

    if iteration % 50 == 0:

        print(
            f"Iteration {iteration}: "
            f"Training Loss = {loss.item():.4f}"
        )


# 10. Save trained model
model.eval()

import os
os.makedirs("saved_model", exist_ok=True)

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "vocab_size": vocab_size,
        "chars": tokenizer.chars,
        "n_embd": 128,
        "block_size": BLOCK_SIZE,
        "num_heads": 4,
        "num_layers": 4
    },
    "saved_model/model.pth"
)

print("\nTraining completed successfully!")
print("Model saved at saved_model/model.pth")
