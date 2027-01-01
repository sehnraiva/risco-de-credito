# Risco de crédito

![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![Pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)

Um banco pode recusar todo mundo que já atrasou uma conta. É simples, mas perde cliente bom e deixa passar cliente ruim. Testei se um modelo faz melhor **aprovando o mesmo número de pessoas**.

![Calote entre os aprovados: 8,1% com a regra, 6,5% com o modelo](imagens/comparacao.svg)

Fez: o calote entre os aprovados caiu de 8,1% para 6,5%.

Os clientes são inventados, porque dado de crédito de verdade é sigiloso. O que vale aqui é o método, não o número.

## Como ele decide

O modelo olha renda, dívidas, atrasos, uso do limite e tempo de emprego, e dá uma nota de 0 a 1000. Dividindo os clientes em cinco faixas pela nota, a diferença fica clara:

![Calote por faixa de nota, de 4,8% na faixa A a 27,0% na faixa E](imagens/faixas.svg)

Usei regressão logística, e não um modelo mais complicado, porque dá para explicar cada decisão. O que mais pesa contra é o número de atrasos. O que mais ajuda é o tempo de emprego.

| No teste (30% dos clientes, que o modelo nunca viu) | |
| --- | --- |
| AUC | 0,713 |
| KS | 0,312 |

## Rodando

```bash
pip install -r requirements.txt
python modelo.py
python -m pytest
```

`dados.py` cria os clientes e `modelo.py` faz o resto.

## Se fosse para valer

Faltaria conferir se o modelo prejudica algum grupo de pessoas e acompanhar se ele continua acertando com o passar dos meses.
