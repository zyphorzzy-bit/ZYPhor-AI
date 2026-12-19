
import json
import torch

from model import ZYPhorAI
from tokenizer import ZYPhorTokenizer


def load_model():
    with open("config.json", "r", encoding="utf-8") as file:
        config = json.load(file)

    checkpoint = torch.load(
        "zyphor_model.pt",
        map_location="cpu",
        weights_only=True
    )

    model = ZYPhorAI(
        vocab_size=config["vocab_size"],
        embedding_dim=config["embedding_dim"],
        num_layers=config["num_layers"],
        num_heads=config["num_heads"],
        context_length=config["context_length"],
        dropout=config["dropout"]
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, config


@torch.no_grad()
def generate(model, tokenizer, prompt, config, max_tokens=100):
    tokens = tokenizer.encode(prompt)

    input_ids = torch.tensor(
        [tokens[-config["context_length"]:]],
        dtype=torch.long
    )

    for _ in range(max_tokens):
        input_ids = input_ids[:, -config["context_length"]:]

        logits = model(input_ids)

        next_token = torch.argmax(
            logits[:, -1, :],
            dim=-1,
            keepdim=True
        )

        input_ids = torch.cat(
            [input_ids, next_token],
            dim=1
        )

    return tokenizer.decode(input_ids[0].tolist())


def main():
    model, config = load_model()
    tokenizer = ZYPhorTokenizer()

    print("ZYPhor AI carregada. Digite sair para encerrar.")

    while True:
        prompt = input("Você: ")

        if prompt.lower() == "sair":
            break

        response = generate(
            model,
            tokenizer,
            prompt,
            config
        )

        print("ZYPhor AI:", response)


if __name__ == "__main__":
    main()
