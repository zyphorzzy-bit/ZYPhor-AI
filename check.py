import json
import torch

from model import ZYPhorAI
from tokenizer import ZYPhorTokenizer


def main():
    print("================================")
    print("       ZYPhor AI CHECK")
    print("================================")

    with open("config.json", encoding="utf-8") as file:
        config = json.load(file)

    tokenizer = ZYPhorTokenizer()

    assert config["vocab_size"] == tokenizer.vocab_size

    model = ZYPhorAI(
        vocab_size=config["vocab_size"],
        embedding_dim=config["embedding_dim"],
        num_layers=config["num_layers"],
        num_heads=config["num_heads"],
        context_length=config["context_length"],
        dropout=config["dropout"]
    )

    sample = tokenizer.encode("Olá ZYPhor AI!")

    tokens = torch.tensor([sample], dtype=torch.long)

    with torch.no_grad():
        output = model(tokens)

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print("Configuração: OK")
    print("Tokenizador: OK")
    print("Modelo: OK")
    print("Entrada:", tokens.shape)
    print("Saída:", output.shape)
    print("Parâmetros:", total_parameters)
    print("ZYPhor AI pronta para testes!")


if __name__ == "__main__":
    main()
