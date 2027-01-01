import pandas as pd
from sklearn.metrics import roc_auc_score

from dados import gerar_clientes
from modelo import dar_nota, separar_faixas, treinar

MODELO, TREINO, TESTE = treinar(gerar_clientes())
NOTA = dar_nota(MODELO, TESTE)


def test_mesma_semente_gera_os_mesmos_clientes():
    pd.testing.assert_frame_equal(gerar_clientes(100), gerar_clientes(100))


def test_nenhum_cliente_do_teste_aparece_no_treino():
    assert set(TREINO.index).isdisjoint(TESTE.index)


def test_modelo_e_melhor_que_um_chute():
    assert roc_auc_score(TESTE["inadimplente"], -NOTA) > 0.65


def test_nota_fica_entre_0_e_1000():
    assert NOTA.between(0, 1000).all()


def test_calote_aumenta_da_faixa_a_para_a_e():
    faixas = separar_faixas(dar_nota(MODELO, TREINO), NOTA)
    calote = TESTE["inadimplente"].groupby(faixas, observed=True).mean()
    assert calote["A"] < calote["C"] < calote["E"]
