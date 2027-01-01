"""Treina um modelo de risco de crédito e mede quanto ele ajuda na aprovação.

Uso: python modelo.py
"""
import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dados import VARIAVEIS, gerar_clientes

AZUL, CINZA, TEXTO, TEXTO_CLARO = "#257de0", "#c9ced6", "#191919", "#666666"
FAIXAS = ["A", "B", "C", "D", "E"]
plt.rcParams.update({
    "svg.fonttype": "none",
    "svg.hashsalt": "fixo",
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 11,
    "text.color": TEXTO,
    "xtick.color": TEXTO_CLARO,
    "ytick.color": TEXTO_CLARO,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.edgecolor": CINZA,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
})


def porcento(valor):
    """Escreve 0.123 como '12,3%'."""
    return f"{valor * 100:.1f}%".replace(".", ",")


def treinar(clientes):
    """Separa 30% dos clientes para o teste. O modelo nunca vê esses clientes no treino."""
    treino, teste = train_test_split(
        clientes, test_size=0.3, random_state=42, stratify=clientes["inadimplente"]
    )
    modelo = make_pipeline(StandardScaler(), LogisticRegression())
    modelo.fit(treino[VARIAVEIS], treino["inadimplente"])
    return modelo, treino, teste


def dar_nota(modelo, clientes):
    """Transforma a chance de calote em uma nota de 0 a 1000. Nota alta é risco baixo."""
    chance = modelo.predict_proba(clientes[VARIAVEIS])[:, 1]
    return pd.Series(((1 - chance) * 1000).round(), index=clientes.index)


def separar_faixas(nota_treino, nota_teste):
    """Divide em cinco faixas, de A (melhor) a E (pior), com cortes definidos só no treino."""
    cortes = nota_treino.quantile([0.2, 0.4, 0.6, 0.8]).tolist()
    return pd.cut(nota_teste, [-np.inf, *cortes, np.inf], labels=FAIXAS[::-1])


def comparar_com_regra_simples(teste, nota):
    """Aprova a mesma quantidade de gente com a regra e com o modelo e compara o calote."""
    aprovados_regra = teste[teste["atrasos_12m"] == 0]
    melhores_notas = nota.sort_values(ascending=False).index[: len(aprovados_regra)]
    return {
        "aprovacao": len(aprovados_regra) / len(teste),
        "regra": aprovados_regra["inadimplente"].mean(),
        "modelo": teste.loc[melhores_notas, "inadimplente"].mean(),
    }


def grafico_barras(valores, titulo, arquivo, destaque):
    figura, eixo = plt.subplots(figsize=(8, 0.5 * len(valores) + 1.1))
    cores = [AZUL if nome in destaque else CINZA for nome in valores.index]
    eixo.barh(valores.index, valores, color=cores, height=0.68)
    for posicao, valor in enumerate(valores):
        eixo.annotate(porcento(valor), (valor, posicao), xytext=(6, 0),
                      textcoords="offset points", va="center", weight="bold")
    eixo.invert_yaxis()
    eixo.set_xticks([])
    eixo.spines["bottom"].set_visible(False)
    eixo.set_xlim(0, valores.max() * 1.15)
    eixo.tick_params(axis="y", labelsize=11, labelcolor=TEXTO)
    eixo.set_title(titulo, loc="left", fontsize=12, weight="bold")
    figura.tight_layout()
    figura.savefig(arquivo, metadata={"Date": None})
    plt.close(figura)


def main():
    modelo, treino, teste = treinar(gerar_clientes())
    nota = dar_nota(modelo, teste)
    calote = teste["inadimplente"]

    falsos, verdadeiros, _ = roc_curve(calote, -nota)
    faixas = separar_faixas(dar_nota(modelo, treino), nota)
    por_faixa = calote.groupby(faixas, observed=True).mean().reindex(FAIXAS)
    comparacao = comparar_com_regra_simples(teste, nota)

    grafico_barras(por_faixa.rename(lambda faixa: f"Faixa {faixa}"),
                   "Clientes que não pagaram, por faixa de nota (dados fictícios)",
                   "imagens/faixas.svg", destaque=["Faixa E"])
    grafico_barras(pd.Series({"Regra: nenhum atraso": comparacao["regra"],
                              "Modelo": comparacao["modelo"]}),
                   f"Calote entre os aprovados, aprovando {porcento(comparacao['aprovacao'])} dos pedidos (dados fictícios)",
                   "imagens/comparacao.svg", destaque=["Modelo"])

    pesos = pd.Series(modelo[-1].coef_[0], index=VARIAVEIS).sort_values()
    print(f"Clientes no teste: {len(teste)} | calote geral: {porcento(calote.mean())}")
    print(f"AUC: {roc_auc_score(calote, -nota):.3f} | KS: {(verdadeiros - falsos).max():.3f}")
    print("Calote por faixa:", {f: porcento(v) for f, v in por_faixa.items()})
    print("Regra simples x modelo:", {n: porcento(v) for n, v in comparacao.items()})
    print("Peso de cada variável (positivo aumenta o risco):")
    print(pesos.round(2).to_string())


if __name__ == "__main__":
    main()
