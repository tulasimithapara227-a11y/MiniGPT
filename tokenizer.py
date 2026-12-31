
class CharTokenizer:

    def __init__(self, text):
        self.chars = sorted(list(set(text)))

        self.stoi = {
            ch: i for i, ch in enumerate(self.chars)
        }

        self.itos = {
            i: ch for i, ch in enumerate(self.chars)
        }

        self.vocab_size = len(self.chars)

    def encode(self, text):
        return [self.stoi[ch] for ch in text]

    def decode(self, tokens):
        return ''.join(
            self.itos[token] for token in tokens
        )


# Test tokenizer
if __name__ == "__main__":

    text = "hello world"

    tokenizer = CharTokenizer(text)

    encoded = tokenizer.encode("hello")
    decoded = tokenizer.decode(encoded)

    print("Original text:", "hello")
    print("Encoded:", encoded)
    print("Decoded:", decoded)
    print("Vocabulary size:", tokenizer.vocab_size)
