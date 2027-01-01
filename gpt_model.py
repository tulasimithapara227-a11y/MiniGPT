
import torch
import torch.nn as nn

from model.attention import TransformerBlock


class GPTLanguageModel(nn.Module):

    def __init__(
        self,
        vocab_size,
        n_embd=128,
        block_size=128,
        num_heads=4,
        num_layers=4,
        dropout=0.1
    ):

        super().__init__()

        self.block_size = block_size

        # Token embedding
        self.token_embedding = nn.Embedding(
            vocab_size, n_embd
        )

        # Positional embedding
        self.position_embedding = nn.Embedding(
            block_size, n_embd
        )

        # Transformer blocks
        self.blocks = nn.Sequential(
            *[
                TransformerBlock(
                    n_embd,
                    num_heads,
                    block_size,
                    dropout
                )
                for _ in range(num_layers)
            ]
        )

        self.final_layer_norm = nn.LayerNorm(n_embd)

        # Output prediction layer
        self.language_head = nn.Linear(
            n_embd, vocab_size
        )

    def forward(self, idx, targets=None):

        B, T = idx.shape

        if T > self.block_size:
            raise ValueError("Input exceeds block size")

        token_emb = self.token_embedding(idx)

        positions = torch.arange(
            T, device=idx.device
        )

        position_emb = self.position_embedding(positions)

        x = token_emb + position_emb

        x = self.blocks(x)

        x = self.final_layer_norm(x)

        logits = self.language_head(x)

        loss = None

        if targets is not None:

            B, T, C = logits.shape

            logits = logits.view(B * T, C)
            targets = targets.view(B * T)

            loss = nn.functional.cross_entropy(
                logits, targets
            )

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):

        self.eval()

        for _ in range(max_new_tokens):

            idx_crop = idx[:, -self.block_size:]

            logits, loss = self(idx_crop)

            logits = logits[:, -1, :]

            probabilities = torch.softmax(
                logits, dim=-1
            )

            next_token = torch.multinomial(
                probabilities, num_samples=1
            )

            idx = torch.cat(
                (idx, next_token), dim=1
            )

        return idx


if __name__ == "__main__":

    model = GPTLanguageModel(
        vocab_size=50
    )

    sample = torch.randint(0, 50, (1, 10))

    logits, loss = model(sample)

    print("GPT Model created successfully!")
    print("Input shape:", sample.shape)
    print("Output shape:", logits.shape)
    print("Parameters:", sum(
        p.numel() for p in model.parameters()
    ))
