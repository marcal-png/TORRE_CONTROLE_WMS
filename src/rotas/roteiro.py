"""Roteirização da contagem cíclica com OR-Tools (menor caminho por auditor)."""
import argparse
import math
from pathlib import Path

import pandas as pd
from ortools.constraint_solver import pywrapcp, routing_enums_pb2

OUT = Path("data/processed")

# --- Layout do armazém (AJUSTE com as medidas reais) ---
LARG_RUA = 6.0      # metros entre uma rua e a próxima
LARG_MODULO = 1.5   # metros de cada módulo ao longo da rua
N_MODULOS = 20
Y_MAX = N_MODULOS * LARG_MODULO
DOCA = (0.0, 0.0)   # início e fim da rota (frente da rua A)


def coords(endereco):
    rua, modulo, _nivel = endereco.split("-")
    return (ord(rua) - 65) * LARG_RUA, int(modulo) * LARG_MODULO


def distancia(a, b):
    (x1, y1), (x2, y2) = a, b
    if x1 == x2:  # mesma rua: anda direto
        return abs(y1 - y2)
    via_frente = y1 + y2
    via_fundo = (Y_MAX - y1) + (Y_MAX - y2)
    return abs(x1 - x2) + min(via_frente, via_fundo)


def dist_sequencia(seq):
    """Distância percorrida visitando os endereços na ordem dada (ida e volta à doca)."""
    pts = [DOCA] + [coords(e) for e in seq] + [DOCA]
    return sum(distancia(a, b) for a, b in zip(pts, pts[1:]))


def rotear(enderecos, n_auditores=1, tempo_s=5):
    pontos = [DOCA] + [coords(e) for e in enderecos]
    n = len(pontos)
    dist = [[int(round(distancia(a, b) * 10)) for b in pontos]
            for a in pontos]  # decímetros

    manager = pywrapcp.RoutingIndexManager(n, n_auditores, 0)
    routing = pywrapcp.RoutingModel(manager)

    def custo(i, j):
        return dist[manager.IndexToNode(i)][manager.IndexToNode(j)]

    cb = routing.RegisterTransitCallback(custo)
    routing.SetArcCostEvaluatorOfAllVehicles(cb)

    if n_auditores > 1:  # equilibra o tempo: minimiza a rota mais longa
        routing.AddDimension(cb, 0, 1_000_000, True, "distancia")
        routing.GetDimensionOrDie(
            "distancia").SetGlobalSpanCostCoefficient(100)

    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    params.time_limit.seconds = tempo_s
    sol = routing.SolveWithParameters(params)
    if sol is None:
        raise RuntimeError("Não foi possível encontrar uma rota.")

    rotas = []
    for v in range(n_auditores):
        idx = routing.Start(v)
        ordem, total = [], 0
        while not routing.IsEnd(idx):
            no = manager.IndexToNode(idx)
            prox = sol.Value(routing.NextVar(idx))
            total += dist[no][manager.IndexToNode(prox)]
            if no != 0:
                ordem.append(enderecos[no - 1])
            idx = prox
        rotas.append({"auditor": v + 1, "enderecos": ordem,
                     "distancia_m": total / 10})
    return rotas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=20,
                    help="quantos endereços da fila")
    ap.add_argument("--auditores", type=int, default=1)
    args = ap.parse_args()

    df = pd.read_csv(OUT / "risco_enderecos.csv").head(args.top)
    fila = df["endereco"].tolist()
    score = df.set_index("endereco")["score"]

    rotas = rotear(fila, args.auditores)

    linhas = []
    for r in rotas:
        print(
            f"\nAuditor {r['auditor']}: {len(r['enderecos'])} endereços, {r['distancia_m']:.0f} m")
        print("  " + " → ".join(["DOCA"] + r["enderecos"] + ["DOCA"]))
        for ordem, e in enumerate(r["enderecos"], 1):
            linhas.append({"auditor": r["auditor"], "ordem": ordem, "endereco": e,
                           "score": round(score[e], 1)})

    otimizado = sum(r["distancia_m"] for r in rotas)
    # Comparação: percorrer na ordem da fila de prioridade, repartindo entre os auditores
    ingenuo = sum(dist_sequencia(fila[i::args.auditores])
                  for i in range(args.auditores))
    print(f"\nDistância total na ordem da fila: {ingenuo:.0f} m")
    print(f"Distância total otimizada:        {otimizado:.0f} m")
    print(f"Economia: {(1 - otimizado / ingenuo):.0%}")

    pd.DataFrame(linhas).to_csv(OUT / "rotas.csv", index=False)


if __name__ == "__main__":
    main()
