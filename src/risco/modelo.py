"""Modelo XGBoost: prevê probabilidade de divergência nos próximos 15 dias."""
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

RAW = Path("data/raw")
OUT = Path("data/processed")
JAN, HOR = 30, 15  # janela de atributos e horizonte do alvo (dias)
FEATS = ["rua_cod", "modulo", "nivel", "n_mov", "short_picks", "bip_canceladas",
         "pct_novato", "pct_noite", "mov_alto_giro", "ajustes_prev"]


def carregar():
    mov = pd.read_csv(RAW / "movimentacoes.csv", parse_dates=["data_hora"])
    aj = pd.read_csv(RAW / "ajustes.csv", parse_dates=["data_hora"])
    end = pd.read_csv(RAW / "enderecos.csv")
    skus = pd.read_csv(RAW / "skus.csv")
    mov = mov.merge(skus, on="sku", how="left")
    mov["noite"] = mov["turno"].eq("noite")
    mov["alto_giro"] = mov["giro"].eq("alto")
    return mov, aj, end


def snapshot(t, mov, aj, end, com_alvo=True):
    d = pd.Timedelta(days=1)
    m = mov[(mov["data_hora"] >= t - JAN * d) & (mov["data_hora"] < t)]
    a = aj[(aj["data_hora"] >= t - JAN * d) & (aj["data_hora"] < t)]

    f = end.set_index("endereco")[["modulo", "nivel"]].copy()
    f["rua_cod"] = end.set_index("endereco")["rua"].map(lambda r: ord(r) - 65)
    g = m.groupby("endereco")
    f["n_mov"] = g.size()
    f["short_picks"] = g["short_pick"].sum()
    f["bip_canceladas"] = g["bipagem_cancelada"].sum()
    f["pct_novato"] = g["novato"].mean()
    f["pct_noite"] = g["noite"].mean()
    f["mov_alto_giro"] = g["alto_giro"].sum()
    f["ajustes_prev"] = a.groupby("endereco").size()
    f = f.fillna(0)

    if com_alvo:
        fut = aj[(aj["data_hora"] >= t) & (aj["data_hora"] < t + HOR * d)]
        f["alvo"] = f.index.isin(fut["endereco"]).astype(int)
    f["t"] = t
    return f.reset_index()


def prec_at(df, col, k=20):
    return df.sort_values(col, ascending=False).head(k)["alvo"].mean()


def novo_modelo():
    return XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                         subsample=0.8, eval_metric="logloss")


def main():
    mov, aj, end = carregar()
    t0 = mov["data_hora"].min().normalize() + pd.Timedelta(days=JAN)
    ts = []
    t = t0
    while t + pd.Timedelta(days=HOR) <= mov["data_hora"].max():
        ts.append(t)
        t += pd.Timedelta(days=7)

    snaps = [snapshot(t, mov, aj, end) for t in ts]
    treino = pd.concat([s for s in snaps[:-1] if s["t"].iloc[0] <= snaps[-1]["t"].iloc[0] - pd.Timedelta(days=HOR)])
    teste = snaps[-1].copy()
    print(
        f"Fotos: {len(snaps)} | treino: {len(treino)} linhas | teste: {len(teste)} linhas")

    modelo = novo_modelo().fit(treino[FEATS], treino["alvo"])
    teste["prob"] = modelo.predict_proba(teste[FEATS])[:, 1]
    teste["regra"] = teste["ajustes_prev"] + teste["short_picks"]

    print(f"\nTaxa base de divergência no teste: {teste['alvo'].mean():.1%}")
    print(f"AUC  XGBoost: {roc_auc_score(teste['alvo'], teste['prob']):.3f} | "
          f"regra simples: {roc_auc_score(teste['alvo'], teste['regra']):.3f}")
    print(f"Precisão no top 20  XGBoost: {prec_at(teste, 'prob'):.0%} | "
          f"regra simples: {prec_at(teste, 'regra'):.0%}")

    imp = pd.Series(modelo.feature_importances_,
                    index=FEATS).sort_values(ascending=False)
    print("\nImportância das variáveis:\n", imp.round(3).to_string())

    # Modelo final: treina com tudo e prevê o próximo período
    todas = pd.concat(snaps)
    final = novo_modelo().fit(todas[FEATS], todas["alvo"])
    agora = mov["data_hora"].max() + pd.Timedelta(seconds=1)
    prox = snapshot(agora, mov, aj, end, com_alvo=False)
    prox["prob_divergencia"] = final.predict_proba(prox[FEATS])[:, 1]
    OUT.mkdir(parents=True, exist_ok=True)
    prox.sort_values("prob_divergencia", ascending=False).to_csv(
        OUT / "risco_ml.csv", index=False)
    print("\nTop 10 para o próximo período:\n",
          prox.nlargest(10, "prob_divergencia")[["endereco", "prob_divergencia"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
