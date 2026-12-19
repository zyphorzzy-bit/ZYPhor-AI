import json
import torch
import torch.nn as nn

from model import ZYPhorAI
from tokenizer import ZYPhorTokenizer


def main():
    torch.manual_seed(42)

    with open("config.json", "r", encoding="utf-8") as f:
        config = json.load(f)

    with open("data.txt", "r", encoding="utf-8") as f:
        text = f.read()

    tokenizer = ZYPhorTokenizer()
    tokens = torch.tensor(
        tokenizer.encode(text),
        dtype=torch.long
    )

    if len(tokens) < 2:
        raise ValueError("A base de treinamento está vazia.")

    model = ZYPhorAI(
        vocab_size=config["vocab_size"],
        embedding_dim=config["embedding_dim"],
        num_layers=config["num_layers"],
        num_heads=config["num_heads"],
        context_length=config["context_length"],
        dropout=config["dropout"]
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"]
    )

    criterion = nn.CrossEntropyLoss()

    model.train()

    for epoch in range(config["epochs"]):
        optimizer.zero_grad()

        inputs = tokens[:-1].unsqueeze(0)
        targets = tokens[1:].unsqueeze(0)

        outputs = model(inputs)

        loss = criterion(
            outputs.reshape(-1, config["vocab_size"]),
            targets.reshape(-1)
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0
        )

        optimizer.step()

        print(
            f"Época {epoch + 1}/{config['epochs']} "
            f"| Perda: {loss.item():.4f}"
        )

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": config
        },
        "zyphor_model.pt"
    )

    print("ZYPhor AI: treinamento concluído!")


if __name__ == "__main__":
    main()
