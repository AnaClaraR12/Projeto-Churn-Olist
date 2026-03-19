# Projeto Churn Olist

## Índice
- [Visão Geral](#visão-geral)
- [Funcionalidades Principais](#funcionalidades-principais)
- [Tecnologias Utilizadas](#tecnologias-utilizadas)
- [Guia de Início Rápido](#guia-de-início-rápido)
  - [Pré-requisitos](#pré-requisitos)
  - [Instalação](#instalação)
- [Como Usar](#como-usar)
  - [Configuração](#configuração)
  - [Executando o projeto](#executando-o-projeto)
- [Arquitetura do Sistema](#arquitetura-do-sistema)
- [Decisões de Design](#decisões-de-design)
- [Resultados Obtidos](#resultados-obtidos)
- [Exemplos Práticos](#exemplos-práticos)


## Visão Geral
Este projeto implementa um pipeline completo de modelagem de churn com dados da Olist, cobrindo:
- construção da base analítica (ABT) a partir de dados relacionais;
- engenharia de atributos orientada a comportamento de compra;
- treino e comparação de múltiplos modelos de classificação;
- avaliação em treino, teste e base OOT (Out Of Time);
- inferência simplificada no arquivo `teste.py`.

O objetivo é estimar a probabilidade de churn de cada cliente e apoiar priorização de ações de retenção.

## Funcionalidades Principais
- **Construção da ABT**: merge entre clientes, pedidos e itens para consolidar comportamento por `customer_unique_id`.
- **Feature engineering**:
  - `recencia`: dias desde a última compra;
  - `frequencia`: quantidade de pedidos únicos;
  - `valor_total` e `frete_total`;
  - `proporcao_frete = frete_total / valor_total`;
  - `cidade_reduzida` com agrupamento para reduzir cardinalidade.
- **Pipeline de modelagem**:
  - discretização supervisionada com `DecisionTreeDiscretiser`;
  - codificação categórica com `OneHotEncoder`;
  - busca de hiperparâmetros com `GridSearchCV`.
- **Múltiplos modelos**:
  - `RandomForestClassifier`;
  - `LogisticRegression`;
  - `AdaBoostClassifier`.
- **Avaliação completa**:
  - métricas `accuracy` e `roc_auc`;
  - curva ROC para treino, teste e OOT;
  - artefatos e histórico de experimentos no MLflow.
- **Inferência simplificada**:
  - `teste.py` carrega modelo local (`model.pkl` ou `.pkl` mais recente em `mlartifacts`) e executa predição em amostra.

## Tecnologias Utilizadas
- Python 3.10+ (recomendado)
- Pandas
- Scikit-learn
- Feature-engine
- Matplotlib
- MLflow
- SQLite (store local do MLflow)

## Guia de Início Rápido

### Pré-requisitos
- Python instalado
- Ambiente virtual configurado
- Dependências do projeto instaladas
- Arquivos CSV disponíveis na pasta `dados/`

### Instalação
```bash
python -m venv .venv
.venv\Scripts\activate
pip install pandas scikit-learn feature-engine matplotlib mlflow
```

## Como Usar

### Configuração
As configurações principais do projeto estão em variáveis no código:
- Em `treino.py`:
  - `FAST_MODE`: alterna entre iteração rápida e execução final;
  - `ENABLE_MLFLOW`: definido com base no `FAST_MODE`.
- Em `teste.py`:
  - carregamento de modelo local por `model.pkl` ou fallback em `mlartifacts`.

Variáveis de ambiente opcionais recomendadas:
- `MLFLOW_TRACKING_URI` (ex.: `http://127.0.0.1:5001`)

### Executando o projeto
1. **Treinar modelo**
```bash
python treino.py
```

2. **(Opcional) Subir servidor MLflow para monitoramento**
```bash
mlflow ui --port 5001 --backend-store-uri sqlite:///mlflow.db
```

3. **Rodar inferência**
```bash
python teste.py
```

## Arquitetura do Sistema
Fluxo principal:
1. **Ingestão**: leitura de dados brutos Olist em `dados/`.
2. **Transformação**: join e agregações para ABT por cliente.
3. **Modelagem** (`treino.py`):
   - split treino/teste/OOT;
   - engenharia e pipeline;
   - busca de hiperparâmetros;
   - avaliação e geração de curvas.
4. **Persistência de artefatos**:
   - métricas e gráficos em `mlartifacts/`;
   - metadados em `mlflow.db`;
   - modelo local em formato `.pkl` (quando exportado).
5. **Inferência** (`teste.py`): reconstrução mínima da ABT e predição.

## Decisões de Design
- **ABT por cliente único** para capturar padrão de consumo consolidado.
- **Target baseado em recência** (`recencia > 90`) como proxy de churn.
- **Cidade reduzida (top N + outros)** para equilibrar informação e dimensionalidade.
- **Discretização supervisionada** para capturar não linearidades e melhorar separação por faixas.
- **Comparação de três famílias de modelos** para balancear performance e interpretabilidade.
- **Modo rápido e modo final** para acelerar ciclos de desenvolvimento sem perder rigor no fechamento.
- **Inferência desacoplada de MLflow** no `teste.py` para simplicidade operacional local.

## Resultados Obtidos
As curvas ROC dos modelos testados estão na pasta `imagens/`:

### Random Forest
![Curva ROC Random Forest](imagens/Curva_RandomF.png)

### Regressão Logística
![Curva ROC Regressão Logística](imagens/Curva_Linear.png)

### AdaBoost
![Curva ROC AdaBoost](imagens/Curva_AdaB.png)

Observação: os valores exatos de AUC e acurácia variam conforme configuração (`FAST_MODE`), grid e run executado.

## Exemplos Práticos

### Exemplo 1: Trocar modelo no treino
No `treino.py`, selecione um único modelo por vez:
```python
# model = ensemble.RandomForestClassifier(random_state=42, n_jobs=-1)
# model = AdaBoostClassifier(random_state=42)
model = linear_model.LogisticRegression(penalty=None, random_state=42, max_iter=1000)
```

### Exemplo 2: Rodar inferência e visualizar resultado
```python
amostra["proba_churn"] = model_pipeline.predict_proba(amostra[best_features])[:, 1]
amostra["churn_previsto"] = (amostra["proba_churn"] >= 0.5).astype(int)
print(amostra[["customer_unique_id", "proba_churn", "churn_previsto"]])
```

### Exemplo 3: Diagnóstico rápido do MLflow
```bash
curl http://127.0.0.1:5001/health
```


