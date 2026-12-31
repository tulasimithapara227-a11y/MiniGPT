
import torch

from tokenizer.tokenizer import CharTokenizer
from model.gpt_model import GPTLanguageModel


# 1. Select device
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# 2. Load trained checkpoint
checkpoint = torch.load(
    "saved_model/model.pth",
    map_location=DEVICE,
    weights_only=False
)


# 3. Recreate tokenizer
tokenizer = CharTokenizer(
    "".join(checkpoint["chars"])
)


# 4. Create GPT model with training configuration
model = GPTLanguageModel(
    vocab_size=checkpoint["vocab_size"],
    n_embd=checkpoint["n_embd"],
    block_size=checkpoint["block_size"],
    num_heads=checkpoint["num_heads"],
    num_layers=checkpoint["num_layers"]
).to(DEVICE)


# 5. Load trained weights
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()


print("\n================================")
print("       MiniGPT Text Generator")
print("================================")
print("Type 'exit' to close the chatbot.")


# 6. Generate text
while True:

    prompt = input("\nYou: ")

    if prompt.lower() == "exit":
        print("MiniGPT closed. Goodbye!")
        break

    if not prompt:
        print("Please enter a prompt.")
        continue

    try:
        encoded = tokenizer.encode(prompt)

        input_tensor = torch.tensor(
            [encoded],
            dtype=torch.long,
            device=DEVICE
        )

        with torch.no_grad():

            output = model.generate(
                input_tensor,
                max_new_tokens=100
            )

        generated_text = tokenizer.decode(
            output[0].tolist()
        )

        print("\nMiniGPT:", generated_text)

    except KeyError:
        print("Some characters are not present in the training vocabulary.")
