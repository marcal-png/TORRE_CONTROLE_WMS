from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Torre de Controle ICQA", layout="wide")
st.title("Torre de Controle ICQA")

ARQ = Path("data/processed/risco_enderecos.csv")
ARQ_ML = Path("data/processed/risco_ml.csv")

if not ARQ.exists():
    st.error("Rode primeiro: python -m src.risco.score")
    st.stop()

df = pd.read_csv(ARQ)

# --- Filtros ---
st.sidebar.header("Filtros")
todas = sorted(df["rua"].unique())
ruas = st.sidebar.multiselect("Rua", todas, default=todas)
top_n = st.sidebar.slider("Endereços na fila do turno", 5, 50, 20)
dff = df[df["rua"].isin(ruas)]

aba_regras, aba_ml = st.tabs(["Score por regras", "Modelo de ML"])

with aba_regras:
    c1, c2, c3 = st.columns(3)
    c1.metric("Endereços monitorados", len(dff))
    c2.metric("Score médio", f"{dff['score'].mean():.1f}")
    c3.metric("Ajustes (janela)", int(dff["ajustes_30d"].sum()))

    esq, dir_ = st.columns([1, 1.3])

    with esq:
        st.subheader(f"Fila de auditoria: top {top_n}")
        fila = dff.head(top_n)[["endereco", "score",
                                "ajustes_30d", "short_picks_30d"]].round(1)
        st.dataframe(fila, hide_index=True, use_container_width=True)
        st.download_button("Baixar fila (CSV)", fila.to_csv(
            index=False), "fila_turno.csv")

    with dir_:
        st.subheader("Mapa de calor: rua × módulo")
        pivot = dff.pivot_table(
            index="rua", columns="modulo", values="score", aggfunc="mean")
        fig = px.imshow(pivot, color_continuous_scale="YlOrRd", aspect="auto",
                        labels=dict(x="Módulo", y="Rua", color="Score"))
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Score médio por rua")
    st.bar_chart(dff.groupby("rua")[
                 "score"].mean().sort_values(ascending=False))

with aba_ml:
    if not ARQ_ML.exists():
        st.info("Rode primeiro: python -m src.risco.modelo")
    else:
        ml = pd.read_csv(ARQ_ML)
        ml["rua"] = ml["endereco"].str[0]
        ml = ml[ml["rua"].isin(ruas)].sort_values(
            "prob_divergencia", ascending=False)
        st.subheader(
            f"Probabilidade de divergência nos próximos 15 dias: top {top_n}")
        fila_ml = ml.head(
            top_n)[["endereco", "prob_divergencia", "ajustes_prev", "short_picks"]]
        fila_ml["prob_divergencia"] = (
            fila_ml["prob_divergencia"] * 100).round(1)
        st.dataframe(fila_ml.rename(columns={"prob_divergencia": "prob_%"}),
                     hide_index=True, use_container_width=True)
