import json
import torch
import torch.nn as nn
from model import ZYPhorTransformer
from tokenizer import ZYPhorTokenizer

with open("config.json", "r", encoding="utf-8") as f:
    config = json.load(f)

torch.manual_seed(config["seed"])

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Dispositivo:", device)

tokenizer = ZYPhorTokenizer()

with open("data.txt", "r", encoding="utf-8") as f:
    text = f.read()

tokens = torch.tensor(tokenizer.encode(text), dtype=torch.long)

context = config["context_length"]

if len(tokens) <= context:
    raise ValueError("Base de treinamento pequena demais.")

model = ZYPhorTransformer(config).to(device)
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=config["learning_rate"]
)
criterion = nn.CrossEntropyLoss()

steps_per_epoch = 100
epochs = config["epochs"]

for epoch in range(epochs):
    model.train()
    total_loss = 0

    for step in range(steps_per_epoch):
        start = torch.randint(0, len(tokens) - context - 1, (1,)).item()

        x = tokens[start:start + context].unsqueeze(0).to(device)
        y = tokens[start + 1:start + context + 1].unsqueeze(0).to(device)

        optimizer.zero_grad()

        output = model(x)
        loss = criterion(
            output.reshape(-1, config["vocab_size"]),
            y.reshape(-1)
        )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / steps_per_epoch
    print(f"Época {epoch + 1}/{epochs} - Loss: {average_loss:.4f}")

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "config": config
    },
    "zyphor_model.pt"
)

print("Treinamento concluído!")
print("Modelo salvo em zyphor_model.pt")
