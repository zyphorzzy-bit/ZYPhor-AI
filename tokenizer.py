class ZYPhorTokenizer:
    def __init__(self):
        self.vocab_size = 256

    def encode(self, text):
        return list(text.encode("utf-8"))

    def decode(self, tokens):
        return bytes(
            tokens
        ).decode("utf-8", errors="replace")

    def save(self, path):
        with open(path, "w", encoding="utf-8") as file:
            file.write("ZYPhor Byte Tokenizer v1")

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as file:
            file.read()
        return cls()
