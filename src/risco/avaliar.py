"""Avaliação walk-forward: XGBoost vs regra simples vs baseline estático (rua/nível)."""
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.risco.modelo import FEATS, HOR, JAN, carregar, novo_modelo, prec_at, snapshot

N_TESTES = 12  # quantas fotos recentes usar como teste, uma de cada vez


def main():
    mov, aj, end = carregar()

    t = mov["data_hora"].min().normalize() + pd.Timedelta(days=JAN)
    ts = []
    while t + pd.Timedelta(days=HOR) <= mov["data_hora"].max():
        ts.append(t)
        t += pd.Timedelta(days=7)
    snaps = [snapshot(x, mov, aj, end) for x in ts]

    linhas = []
    for s in snaps[-N_TESTES:]:
        t_teste = s["t"].iloc[0]
        # Treino só com fotos cujo "futuro" já terminou antes do teste (sem vazamento)
        treino = pd.concat(
            [x for x in snaps if x["t"].iloc[0] <=
                t_teste - pd.Timedelta(days=HOR)]
        )
        teste = s.copy()

        modelo = novo_modelo().fit(treino[FEATS], treino["alvo"])
        teste["xgb"] = modelo.predict_proba(teste[FEATS])[:, 1]
        teste["regra"] = teste["ajustes_prev"] + teste["short_picks"]

        taxa = treino.groupby(["rua_cod", "nivel"])[
            "alvo"].mean().rename("estatico")
        teste = teste.merge(
            taxa, on=["rua_cod", "nivel"], how="left").fillna({"estatico": 0})

        linha = {"taxa_base": teste["alvo"].mean()}
        for nome in ["xgb", "regra", "estatico"]:
            linha[f"auc_{nome}"] = roc_auc_score(teste["alvo"], teste[nome])
            linha[f"p20_{nome}"] = prec_at(teste, nome)
        linhas.append(linha)

    df = pd.DataFrame(linhas)
    resumo = pd.DataFrame({"media": df.mean(), "desvio": df.std()}).round(3)
    print(f"\nAvaliação em {len(df)} fotos de teste (walk-forward)\n")
    print(resumo.to_string())
    print("\nLeitura: compare auc_xgb com auc_estatico. Se a diferença for menor que o desvio,")
    print("o ML não acrescenta nada além do mapa fixo de risco por rua e nível.")


if __name__ == "__main__":
    main()
