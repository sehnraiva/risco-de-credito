"""Cria uma base de clientes fictícios para treinar o modelo de crédito."""
import numpy as np
import pandas as pd

VARIAVEIS = ["renda", "comprometimento_renda", "atrasos_12m", "uso_limite", "meses_emprego"]


def gerar_clientes(quantidade=8000, semente=42):
    """Cada linha é um cliente que já pegou crédito. A coluna inadimplente diz o que aconteceu."""
    sorteio = np.random.default_rng(semente)
    clientes = pd.DataFrame({
        "renda": sorteio.lognormal(mean=8.1, sigma=0.5, size=quantidade).round(2),
        "comprometimento_renda": sorteio.beta(2, 4, size=quantidade).round(3),
        "atrasos_12m": sorteio.poisson(0.6, size=quantidade),
        "uso_limite": sorteio.beta(2, 2.5, size=quantidade).round(3),
        "meses_emprego": sorteio.exponential(36, size=quantidade).round(),
    })
    # Regra escondida: o modelo não vê esta conta, só o resultado dela
    pontos = (
        -3.7
        - 0.5 * np.log(clientes["renda"] / 3300)
        + 2.4 * clientes["comprometimento_renda"]
        + 0.65 * clientes["atrasos_12m"]
        + 1.5 * clientes["uso_limite"]
        - 0.012 * clientes["meses_emprego"]
        + sorteio.normal(0, 0.6, size=quantidade)  # o que nenhuma base consegue explicar
    )
    chance = 1 / (1 + np.exp(-pontos))
    clientes["inadimplente"] = (sorteio.random(quantidade) < chance).astype(int)
    return clientes
