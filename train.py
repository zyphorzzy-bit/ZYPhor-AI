
import json
import torch
import torch.nn as nn

from model import ZYPhorAI
from tokenizer import ZYPhorTokenizer


def main():
    torch.manual_seed(42)

    with open("config.json", encoding="utf-8") as f:
        config = json.load(f)

    with open("data.txt", encoding="utf-8") as f:
        text = f.read()

    tokenizer = ZYPhorTokenizer()
    tokens = torch.tensor(tokenizer.encode(text), dtype=torch.long)

    context = config["context_length"]

    if len(tokens) <= context:
        raise ValueError(
            "Adicione mais texto ao data.txt para treinar."
        )

    model = ZYPhorAI(
        vocab_size=config["vocab_size"],
        embedding_dim=config["embedding_dim"],
        num_layers=config["num_layers"],
        num_heads=config["num_heads"],
        context_length=context,
        dropout=config["dropout"]
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"]
    )

    criterion = nn.CrossEntropyLoss()

    batch_size = config["batch_size"]
    steps_per_epoch = 20

    model.train()

    for epoch in range(config["epochs"]):
        total_loss = 0

        for step in range(steps_per_epoch):
            starts = torch.randint(
                0,
                len(tokens) - context,
                (batch_size,)
            )

            inputs = torch.stack([
                tokens[start:start + context]
                for start in starts
            ])

            targets = torch.stack([
                tokens[start + 1:start + context + 1]
                for start in starts
            ])

            optimizer.zero_grad()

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

            total_loss += loss.item()

        average_loss = total_loss / steps_per_epoch

        print(
            f"Época {epoch + 1}/{config['epochs']} "
            f"| Perda: {average_loss:.4f}"
        )

    torch.save({
        "model_state_dict": model.state_dict(),
        "config": config
    }, "zyphor_model.pt")

    print("Treinamento concluído!")


if __name__ == "__main__":
    main()
