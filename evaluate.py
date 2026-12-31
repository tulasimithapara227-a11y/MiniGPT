
import torch
import math

from tokenizer.tokenizer import CharTokenizer
from model.gpt_model import GPTLanguageModel

# Device
device = "cuda" if torch.cuda.is_available() else "cpu"

# Load dataset
with open("dataset/input.txt", "r", encoding="utf-8") as f:
    text = f.read()

# Load trained checkpoint
checkpoint = torch.load(
    "saved_model/model.pth",
    map_location=device,
    weights_only=False
)

# Recreate tokenizer
tokenizer = CharTokenizer("".join(checkpoint["chars"]))

# Recreate model
model = GPTLanguageModel(
    vocab_size=checkpoint["vocab_size"],
    n_embd=checkpoint["n_embd"],
    block_size=checkpoint["block_size"],
    num_heads=checkpoint["num_heads"],
    num_layers=checkpoint["num_layers"]
).to(device)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# Prepare validation data
data = torch.tensor(
    tokenizer.encode(text),
    dtype=torch.long
)

split = int(0.9 * len(data))
val_data = data[split:]

block_size = checkpoint["block_size"]

if len(val_data) <= block_size:
    raise ValueError("Validation dataset is too small.")

# Calculate validation loss
losses = []

with torch.no_grad():
    for i in range(20):
        start = torch.randint(
            0, len(val_data) - block_size - 1, (1,)
        ).item()

        x = val_data[start:start + block_size].unsqueeze(0).to(device)
        y = val_data[start + 1:start + block_size + 1].unsqueeze(0).to(device)

        logits, loss = model(x, y)
        losses.append(loss.item())

average_loss = sum(losses) / len(losses)
perplexity = math.exp(min(average_loss, 20))

print("\n===== MiniGPT Evaluation =====")
print("Validation Loss:", round(average_loss, 4))
print("Perplexity:", round(perplexity, 4))
print("Device:", device)
print("Model Parameters:", sum(p.numel() for p in model.parameters()))
print("==============================")
