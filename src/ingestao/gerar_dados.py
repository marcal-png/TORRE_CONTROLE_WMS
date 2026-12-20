"""Gera dados simulados de WMS (90 dias) para desenvolver a Torre de Controle."""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
RAW = Path("data/raw")
RAW.mkdir(parents=True, exist_ok=True)

DIAS = 270
N_SKUS = 300
N_OPERADORES = 40
N_MOV = 180_000
RUAS = list("ABCDEF")

# --- Endereços: rua / módulo / nível ---
enderecos = pd.DataFrame(
    [
        {"endereco": f"{r}-{m:02d}-{n}", "rua": r, "modulo": m, "nivel": n}
        for r in RUAS
        for m in range(1, 21)
        for n in range(1, 5)
    ]
)
# Risco "escondido" por endereço (o que o modelo vai tentar descobrir)
risco_rua = {"A": 0.5, "B": 1.6, "C": 0.8, "D": 1.0, "E": 1.2, "F": 0.6}
enderecos["risco_latente"] = enderecos["rua"].map(risco_rua) * (1 + 0.15 * enderecos["nivel"])

# --- SKUs: giro ---
skus = pd.DataFrame(
    {
        "sku": [f"SKU{i:04d}" for i in range(N_SKUS)],
        "giro": rng.choice(["alto", "medio", "baixo"], N_SKUS, p=[0.2, 0.4, 0.4]),
    }
)
skus["peso_giro"] = skus["giro"].map({"alto": 3, "medio": 1.5, "baixo": 0.5})

# --- Operadores: novatos ---
operadores = pd.DataFrame(
    {
        "operador": [f"OP{i:03d}" for i in range(N_OPERADORES)],
        "novato": rng.random(N_OPERADORES) < 0.25,
    }
)

# --- Movimentações ---
datas = pd.Timestamp.today().normalize() - pd.to_timedelta(
    rng.integers(0, DIAS, N_MOV), unit="D"
)
peso_horas = np.array([1] * 6 + [3] * 6 + [4] * 6 + [3] * 6, dtype=float)
horas = rng.choice(24, N_MOV, p=peso_horas / peso_horas.sum())

mov = pd.DataFrame(
    {
        "data_hora": datas
        + pd.to_timedelta(horas, unit="h")
        + pd.to_timedelta(rng.integers(0, 60, N_MOV), unit="m"),
        "tipo": rng.choice(["putaway", "picking", "replenishment"], N_MOV, p=[0.3, 0.55, 0.15]),
        "endereco": rng.choice(enderecos["endereco"], N_MOV),
        "sku": rng.choice(skus["sku"], N_MOV, p=skus["peso_giro"] / skus["peso_giro"].sum()),
        "operador": rng.choice(operadores["operador"], N_MOV),
        "qtd": rng.integers(1, 30, N_MOV),
    }
)

h = mov["data_hora"].dt.hour
mov["turno"] = np.select([h < 6, h < 14, h < 22], ["noite", "manha", "tarde"], default="noite")

mov = mov.merge(enderecos[["endereco", "risco_latente"]], on="endereco").merge(
    operadores, on="operador"
)

# Probabilidade de erro depende de rua, nível, novato e turno da noite
p_erro = 0.01 * mov["risco_latente"]
p_erro *= np.where(mov["novato"], 2.0, 1.0)
p_erro *= np.where(mov["turno"] == "noite", 1.5, 1.0)
mov["erro"] = rng.random(len(mov)) < p_erro

mov["short_pick"] = (mov["tipo"] == "picking") & mov["erro"] & (rng.random(len(mov)) < 0.6)
mov["bipagem_cancelada"] = rng.random(len(mov)) < (0.02 + 0.03 * mov["erro"])

# --- Ajustes de estoque (divergências encontradas) ---
aj = mov[mov["erro"]].sample(frac=0.7, random_state=1)
ajustes = pd.DataFrame(
    {
        "data_hora": aj["data_hora"] + pd.to_timedelta(rng.integers(1, 72, len(aj)), unit="h"),
        "endereco": aj["endereco"],
        "sku": aj["sku"],
        "diferenca_qtd": rng.choice([-5, -3, -2, -1, 1, 2, 3], len(aj)),
    }
)

mov.drop(columns=["risco_latente", "erro"]).to_csv(RAW / "movimentacoes.csv", index=False)
ajustes.to_csv(RAW / "ajustes.csv", index=False)
enderecos.drop(columns=["risco_latente"]).to_csv(RAW / "enderecos.csv", index=False)
skus[["sku", "giro"]].to_csv(RAW / "skus.csv", index=False)

print(f"movimentacoes: {len(mov)} | ajustes: {len(ajustes)} | enderecos: {len(enderecos)}")
