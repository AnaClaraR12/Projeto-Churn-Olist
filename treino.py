# %% [markdown]
# ### SEMMA -> Sample (S) - Construção da Base Relacional
# Objetivo: Unir as tabelas para identificar o cliente único e o tempo da compra.

# %%
import pandas as pd
import matplotlib.pyplot as plt
from contextlib import nullcontext

from sklearn import linear_model
from sklearn.ensemble import AdaBoostClassifier
from sklearn import metrics, model_selection, ensemble
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.feature_selection import SelectFromModel
from feature_engine.discretisation import DecisionTreeDiscretiser
from feature_engine.encoding import OneHotEncoder

# %% [markdown]
# 1. Carregando os dados com tratamento de datas (Gestão de Datas)

# %%
df_costumers = pd.read_csv('./dados/olist_customers_dataset.csv')
df_orders = pd.read_csv('./dados/olist_orders_dataset.csv',
                        parse_dates=['order_purchase_timestamp'])
df_items = pd.read_csv('./dados/olist_order_items_dataset.csv')
# %%
# Unindo as tabelas para criar a base relacional
df_final = df_costumers.merge(df_orders, on='customer_id', how='inner') \
                       .merge(df_items, on='order_id', how='inner')
# %%
df_final.columns

# %% [markdown]
# ### Criando a ABT (Analytical Base Table)
# Objetivo: Consolidar pedidos por cliente único e gerar variáveis de comportamento.

data_ref = df_final['order_purchase_timestamp'].max() + pd.Timedelta(days=1)
# 1. Agregação por Cliente Único (CPF)
df_abt = df_final.groupby('customer_unique_id').agg({
    'order_purchase_timestamp': ['max', lambda x: (data_ref - x.max()).days],
    'order_id': 'nunique',  # Frequência de pedidos
    'price': 'sum',  # Valor gasto no total
    'freight_value': 'sum',  # Valor gasto com frete
    'customer_state': 'first',
    'customer_city': 'first'
}).reset_index()
# %%
df_abt.columns = ['customer_unique_id', 'dt_ultima_compra', 'recencia',
                  'frequencia', 'valor_total', 'frete_total', 'estado', 'cidade']
df_abt.head()
# %%
# Separando a base Out of Time (OOT) - Pegando a data mais recente
# 1. Definindo o Target e a variável global
target = 'target'
df_abt[target] = (df_abt['recencia'] > 90).astype(int)

# 2. Separando o OOT (10% da base total) de forma equilibrada
df_modelagem, df_oot = model_selection.train_test_split(
    df_abt,
    test_size=0.1,
    random_state=42,
    stratify=df_abt[target]
)

# 3. Preparando as features (X) e o alvo (y) para o Treino/Teste
X = df_modelagem.drop(
    columns=[target, 'recencia', 'customer_unique_id', 'dt_ultima_compra'])
y = df_modelagem[target]

# 4. Split Final: Treino (80%) e Teste (20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"Classes no Treino: {y_train.value_counts().to_dict()}")
print(f"Classes no OOT: {df_oot[target].value_counts().to_dict()}")
# %%
print(f'Tamanho do treino: {len(X_train)}')
# %%
print(f'Tamanho do teste: {len(X_test)}')
# %%
print(f'Tamanho do OOT: {len(df_oot)}')
# %%
print(f"Proporção de churners no conjunto de treino: {y_train.mean():.2f}")
print(f"Proporção de churners no conjunto de teste: {y_test.mean():.2f}")
# %%

# %% [markdown]
# ### SEMMA -> Explore (E) - EDA
# %%
X_train.describe()
# %%
X_train['estado'].value_counts()
# %%
X_train['cidade'].value_counts()
# %%
X_train.isna().sum()
# %%
"""
X_train['proporcao_frete'] = df_modelagem['frete_total'] / \
    df_modelagem['valor_total']
"""
# %%
df_analise = X_train.copy()
df_analise['target'] = y_train
sumario = df_analise.select_dtypes(include='number').groupby(
    by='target').agg(['mean', 'median']).T
sumario
# %%

top_15_cidades = X_train['cidade'].value_counts().head(15).index
final.head()

# %% [markdown]
# ### SEMMA -> Modify (M) - Engenharia de Features e Transformações
# %%

cols_para_binning = ['frete_total', 'valor_total',
                     'proporcao_frete', 'frequencia']
best_features = ['frete_total', 'valor_total',
                 'proporcao_frete', 'frequencia', 'estado', 'cidade_reduzida']


def engine_features(df):
    df = df.copy()
    df['proporcao_frete'] = df['frete_total'] / df['valor_total']
    df['cidade_reduzida'] = df['cidade'].apply(
        lambda x: x if x in top_15_cidades else 'outros')
    return df[best_features]


X_train_eng = engine_features(X_train)
X_test_eng = engine_features(X_test)
df_oot_eng = engine_features(df_oot)

# Modo rapido para iteracao e modo final para rodar busca completa.
FAST_MODE = False
ENABLE_MLFLOW = not FAST_MODE

# model = ensemble.RandomForestClassifier(random_state=42, n_jobs=-1)
# model = AdaBoostClassifier(random_state=42)
model = linear_model.LogisticRegression(
    penalty=None, random_state=42, max_iter=1000)

if isinstance(model, ensemble.RandomForestClassifier):
    if FAST_MODE:
        params = {
            'n_estimators': [100, 200],
            'criterion': ['gini'],
            'min_samples_split': [20, 30]
        }
    else:
        params = {
            'n_estimators': [100, 200, 300, 500],
            'criterion': ['gini', 'entropy', 'log_loss'],
            'min_samples_split': [15, 20, 25, 30, 50]
        }
elif isinstance(model, AdaBoostClassifier):
    if FAST_MODE:
        params = {
            'n_estimators': [100, 200],
            'learning_rate': [0.05, 0.1]
        }
    else:
        params = {
            'n_estimators': [50, 100, 200, 300, 500],
            'learning_rate': [0.01, 0.05, 0.1, 0.5, 1.0]
        }
elif isinstance(model, linear_model.LogisticRegression):
    if FAST_MODE:
        params = {
            'penalty': ['l2'],
            'C': [0.1, 1.0],
            'solver': ['lbfgs'],
            'max_iter': [1000]
        }
    else:
        params = {
            'penalty': ['l2'],
            'C': [0.01, 0.1, 1.0, 10.0],
            'solver': ['lbfgs', 'liblinear'],
            'max_iter': [1000]
        }
else:
    raise ValueError(
        f"Modelo {type(model).__name__} nao mapeado para busca de hiperparametros.")

# %% [markdown]
# ### SEMMA -> Model (M) - Treino e Busca de Hiperparâmetros
# %%

cv_grid = 2 if FAST_MODE else 3
cv_discretiser = 2 if FAST_MODE else 3
grid_search = GridSearchCV(
    estimator=model,
    param_grid=params,
    cv=cv_grid,
    scoring='roc_auc',
    verbose=2 if FAST_MODE else 4,
    n_jobs=-1
)

passos = [
    ('discretizacao', DecisionTreeDiscretiser(
        variables=cols_para_binning, regression=False, cv=cv_discretiser)),
    ('encoder', OneHotEncoder(variables=['estado', 'cidade_reduzida']))
]

if not FAST_MODE:
    passos.append(('seletor', SelectFromModel(DecisionTreeClassifier(
        random_state=42), threshold="median")))

passos.append(('modelo_grid', grid_search))

model_pipeline = Pipeline(steps=passos)


# %%
# %%[markdown]
# ### SEMMA -> Assess (A) - Avaliação e Métricas
# %%
run_context = nullcontext()
if ENABLE_MLFLOW:
    import mlflow
    import mlflow.sklearn

    mlflow.set_tracking_uri("http://127.0.0.1:5001")
    mlflow.set_experiment("churn_experiment")
    run_context = mlflow.start_run(run_name=model.__str__())

with run_context:
    model_pipeline.fit(X_train_eng, y_train)
    print(
        f"Melhor modelo encontrado: {model_pipeline.named_steps['modelo_grid'].best_params_}")

    y_predict = model_pipeline.predict(X_train_eng)
    y_predict_proba = model_pipeline.predict_proba(X_train_eng)[:, 1]

    acc_train = metrics.accuracy_score(y_train, y_predict)
    auc_train = metrics.roc_auc_score(y_train, y_predict_proba)
    roc_train = metrics.roc_curve(y_train, y_predict_proba)

    print(f"Acurácia no treino: {acc_train:.2f}")
    print(f"AUC no treino: {auc_train:.2f}")

    y_predict = model_pipeline.predict(X_test_eng)
    y_predict_proba = model_pipeline.predict_proba(X_test_eng)[:, 1]

    acc_test = metrics.accuracy_score(y_test, y_predict)
    auc_test = metrics.roc_auc_score(y_test, y_predict_proba)
    roc_test = metrics.roc_curve(y_test, y_predict_proba)

    print(f"Acurácia no teste: {acc_test:.2f}")
    print(f"AUC no teste: {auc_test:.2f}")

    oot_predict = model_pipeline.predict(df_oot_eng)
    oot_predict_proba = model_pipeline.predict_proba(df_oot_eng)[:, 1]

    acc_oot = metrics.accuracy_score(df_oot[target], oot_predict)
    auc_oot = metrics.roc_auc_score(df_oot[target], oot_predict_proba)
    roc_oot = metrics.roc_curve(df_oot[target], oot_predict_proba)

    print(f"Acurácia no OOT: {acc_oot:.2f}")
    print(f"AUC no OOT: {auc_oot:.2f}")

    if ENABLE_MLFLOW:
        mlflow.sklearn.log_model(
            sk_model=model_pipeline,
            artifact_path="model",
        )
        mlflow.log_metrics({"acc_train": acc_train,
                           "auc_train": auc_train,
                            "acc_test": acc_test,
                            "auc_test": auc_test,
                            "acc_oot": acc_oot,
                            "auc_oot": auc_oot,
                            })

# %%

plt.plot(roc_train[0], roc_train[1], label=f"Treino: {auc_train:.2f}")
plt.plot(roc_test[0], roc_test[1], label=f"Teste: {auc_test:.2f}")
plt.plot(roc_oot[0], roc_oot[1], label=f"OOT: {auc_oot:.2f}")
plt.plot([0, 1], [0, 1], 'k--')  # Linha de base (aleatória)
plt.grid(True)
plt.title('Curva ROC - Modelo de Churn Olist')
plt.legend()
plt.show()

# %%
