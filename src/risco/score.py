"""Score de risco por endereço, baseado em regras (MVP, sem ML ainda)."""
from pathlib import Path

import pandas as pd

RAW = Path("data/raw")
OUT = Path("data/processed")

# Pesos do score (somam 1.0). Ajuste conforme a realidade da operação.
PESOS = {
    "ajustes_30d": 0.35,
    "short_picks_30d": 0.25,
    "mov_alto_giro_30d": 0.15,
    "bip_canceladas_30d": 0.10,
    "pct_novato": 0.10,
    "pct_noite": 0.05,
}


def carregar():
    mov = pd.read_csv(RAW / "movimentacoes.csv", parse_dates=["data_hora"])
    ajustes = pd.read_csv(RAW / "ajustes.csv", parse_dates=["data_hora"])
    enderecos = pd.read_csv(RAW / "enderecos.csv")
    skus = pd.read_csv(RAW / "skus.csv")
    return mov, ajustes, enderecos, skus


def calcular_score(mov, ajustes, enderecos, skus, janela_dias=90):
    ref = max(mov["data_hora"].max(), ajustes["data_hora"].max())
    ini = ref - pd.Timedelta(days=janela_dias)

    m = mov[mov["data_hora"] >= ini].merge(skus, on="sku", how="left")
    a = ajustes[ajustes["data_hora"] >= ini]

    f = enderecos.set_index("endereco")[["rua", "modulo", "nivel"]].copy()
    f["ajustes_30d"] = a.groupby("endereco").size()
    f["short_picks_30d"] = m.groupby("endereco")["short_pick"].sum()
    f["bip_canceladas_30d"] = m.groupby("endereco")["bipagem_cancelada"].sum()
    f["pct_novato"] = m.groupby("endereco")["novato"].mean()
    f["pct_noite"] = m.assign(noite=m["turno"].eq("noite")).groupby("endereco")["noite"].mean()
    f["mov_alto_giro_30d"] = m[m["giro"] == "alto"].groupby("endereco").size()
    f = f.fillna(0)

    ranks = f[list(PESOS)].rank(pct=True)
    f["score"] = sum(ranks[c] * w for c, w in PESOS.items()) * 100
    f["score_grupo"] = f.groupby(["rua", "nivel"])["score"].transform("mean")
    f["score"] = 0.6 * f["score"] + 0.4 * f["score_grupo"]
    return f.sort_values("score", ascending=False).reset_index()


def main():
    mov, ajustes, enderecos, skus = carregar()
    risco = calcular_score(mov, ajustes, enderecos, skus)

    OUT.mkdir(parents=True, exist_ok=True)
    risco.to_csv(OUT / "risco_enderecos.csv", index=False)

    print("\nTop 20 endereços para auditar no turno:\n")
    print(risco.head(20)[["endereco", "score", "ajustes_30d", "short_picks_30d"]].round(1).to_string(index=False))

    print("\nScore médio por rua (a rua B deveria aparecer no topo):\n")
    print(risco.groupby("rua")["score"].mean().sort_values(ascending=False).round(1).to_string())


if __name__ == "__main__":
    main()
