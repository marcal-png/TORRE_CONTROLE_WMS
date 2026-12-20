# Torre de Controle ICQA

Protótipo de uma torre de controle para o time de ICQA (acuracidade de inventário) de um armazém de fulfillment. O projeto prioriza quais endereços devem ser auditados no turno, monta a rota de menor caminho para cada auditor e mostra tudo em um painel.

> **Status:** MVP funcional rodando com **dados simulados**. A entrada de dados reais do WMS ainda não foi feita.

## O que já funciona

| Módulo | O que faz | Arquivo |
|---|---|---|
| Dados simulados | Gera 270 dias de movimentações, ajustes, endereços e SKUs, com padrões de risco embutidos | `src/ingestao/gerar_dados.py` |
| Score de risco | Nota de 0 a 100 por endereço, por regras, com suavização pela média do grupo (rua + nível) | `src/risco/score.py` |
| Modelo de ML | XGBoost que estima a probabilidade de divergência nos próximos 15 dias | `src/risco/modelo.py` |
| Avaliação | Walk-forward comparando XGBoost, regra simples e baseline estático por rua/nível | `src/risco/avaliar.py` |
| Roteirização | OR-Tools: menor caminho para 1 ou N auditores, equilibrando pela distância | `src/rotas/roteiro.py` |
| Painel | Streamlit com fila priorizada, mapa de calor, aba de ML e rotas do turno | `app/main.py` |

## Estrutura

```
torre-controle/
├── app/main.py            # painel Streamlit
├── data/
│   ├── raw/               # CSVs de entrada (fora do Git)
│   └── processed/         # saídas: risco, ML, rotas (fora do Git)
├── notebooks/
├── src/
│   ├── ingestao/          # geração/leitura de dados
│   ├── risco/             # score, modelo e avaliação
│   ├── rotas/             # roteirização
│   ├── anomalias/         # (planejado)
│   └── alertas/           # (planejado)
├── tests/
├── requirements.txt
└── .env.example
```

## Como rodar

Requer Python 3.10+.

```bash
# 1. Ambiente
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Dados e score
python src/ingestao/gerar_dados.py
python -m src.risco.score

# 3. Modelo de ML e avaliação
python -m src.risco.modelo
python -m src.risco.avaliar

# 4. Rotas (exemplo: 20 endereços, 2 auditores)
python -m src.rotas.roteiro --top 20 --auditores 2

# 5. Painel
streamlit run app/main.py
```

Rode sempre a partir da raiz do projeto. O painel precisa que `score.py` (e, para a aba de ML, `modelo.py`) tenham sido executados antes.

## Como o score funciona

Para cada endereço, nos últimos 90 dias, são calculados: ajustes de estoque, short-picks, bipagens canceladas, movimentações de itens de alto giro, proporção de operadores novatos e proporção de movimentação no turno da noite. Cada indicador vira um ranking percentual e entra com um peso (os pesos ficam no topo de `score.py`). O resultado final mistura o score do endereço (60%) com a média do seu grupo rua + nível (40%), o que reduz o ruído em endereços com poucos eventos.

## Resultados (dados simulados)

Avaliação walk-forward em 12 períodos, sempre treinando só com o passado:

| Método | AUC médio | Precisão no top 20 |
|---|---|---|
| Baseline estático (rua + nível) | 0,598 | 33% |
| XGBoost | 0,590 | 31% |
| Regra simples (ajustes + short-picks recentes) | 0,522 | 25% |
| Taxa base (acaso) | n/a | 21,5% |

**Leitura:** o XGBoost empata com um mapa fixo de risco por rua e nível. Isso era esperado, porque o simulador embute risco estático por rua e nível. Não prova que o ML seja inútil com dados reais, e o `avaliar.py` serve de teste justo quando eles chegarem.

Na roteirização, a rota otimizada reduziu a distância total em cerca de 65% (1 auditor) em relação a percorrer a fila na ordem de risco. Essa referência é fraca, pois a fila não é ordenada por posição, então o ganho real sobre uma varredura por rua deve ser menor.

## Premissas e limitações

- **Dados simulados.** Nenhum resultado aqui vale para a operação real.
- **Layout do armazém assumido:** ruas A a F paralelas, 20 módulos por rua, doca na frente da rua A, travessia livre na frente e no fundo. As medidas estão no topo de `roteiro.py` (`LARG_RUA`, `LARG_MODULO`, `DOCA`) e devem ser ajustadas.
- A rota considera só a distância caminhada, não o tempo de contagem em cada endereço nem a altura do nível.
- Todos os endereços da fila são tratados como obrigatórios.

## Próximos passos

- [ ] Entrada de dados reais do WMS (CSV ou banco) e reavaliação do ML
- [ ] Detecção de anomalias (Isolation Forest) para short-picks suspeitos
- [ ] Alertas por bot (Telegram, Slack ou Teams)
- [ ] Incluir tempo de contagem e peso do score na roteirização
- [ ] Testes automatizados em `tests/`

## Segurança

Dados do WMS são da empresa. As pastas `data/raw/` e `data/processed/` e o arquivo `.env` estão no `.gitignore` e não devem ser versionados.# TORRE_CONTROLE_WMS
