

# %%
import pandas as pd
import pickle
from pathlib import Path


def build_abt_from_olist_data(data_dir: str = "./dados") -> pd.DataFrame:
    """
    Constrói uma ABT mínima por customer_unique_id a partir dos arquivos Olist.

    Retorna colunas necessárias para a engenharia de features usada no treino:
    - customer_unique_id, recencia, frequencia, valor_total, frete_total, estado, cidade
    """
    df_costumers = pd.read_csv(f"{data_dir}/olist_customers_dataset.csv")
    df_orders = pd.read_csv(
        f"{data_dir}/olist_orders_dataset.csv",
        parse_dates=["order_purchase_timestamp"],
    )
    df_items = pd.read_csv(f"{data_dir}/olist_order_items_dataset.csv")

    df_final = (
        df_costumers.merge(df_orders, on="customer_id", how="inner")
        .merge(df_items, on="order_id", how="inner")
    )

    data_ref = df_final["order_purchase_timestamp"].max() + \
        pd.Timedelta(days=1)

    df_abt = (
        df_final.groupby("customer_unique_id")
        .agg(
            dt_ultima_compra=("order_purchase_timestamp", "max"),
            recencia=("order_purchase_timestamp",
                      lambda x: (data_ref - x.max()).days),
            frequencia=("order_id", "nunique"),
            valor_total=("price", "sum"),
            frete_total=("freight_value", "sum"),
            estado=("customer_state", "first"),
            cidade=("customer_city", "first"),
        )
        .reset_index()
    )

    return df_abt


# %%
# 1) Carrega modelo local (simples e sem dependencia do MLflow no teste)
def load_local_model():
    if Path("model.pkl").exists():
        with open("model.pkl", "rb") as f:
            return pickle.load(f)

    pkl_files = sorted(
        Path("mlartifacts").rglob("*.pkl"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not pkl_files:
        raise FileNotFoundError(
            "Nao achei model.pkl nem arquivos .pkl em mlartifacts."
        )

    print(f"Usando modelo local: {pkl_files[0]}")
    with open(pkl_files[0], "rb") as f:
        return pickle.load(f)


model_pipeline = load_local_model()


# %%
# 2) Monta ABT mínima a partir dos CSVs da pasta ./dados
df_abt = build_abt_from_olist_data("./dados")

# Top 15 cidades
top_15_cidades = df_abt["cidade"].value_counts().head(15).index

# Engenharia de features igual ao treino
df_abt = df_abt.copy()
df_abt["proporcao_frete"] = df_abt["frete_total"] / df_abt["valor_total"]
df_abt["cidade_reduzida"] = df_abt["cidade"].apply(
    lambda x: x if x in top_15_cidades else "outros"
)

best_features = [
    "frete_total",
    "valor_total",
    "proporcao_frete",
    "frequencia",
    "estado",
    "cidade_reduzida",
]


# %%
# 3) Amostra + predição
amostra = df_abt.sample(5, random_state=42).copy()

amostra["proba_churn"] = model_pipeline.predict_proba(amostra[best_features])[
    :, 1]
amostra["churn_previsto"] = (amostra["proba_churn"] >= 0.5).astype(int)

resultado = amostra[
    [
        "customer_unique_id",
        "recencia",
        "frequencia",
        "valor_total",
        "frete_total",
        "estado",
        "cidade",
        "proba_churn",
        "churn_previsto",
    ]
]
resultado
# %%
