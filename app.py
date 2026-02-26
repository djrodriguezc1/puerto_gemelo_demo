import io
import os
from dataclasses import dataclass
from typing import Dict, Tuple, List, Optional

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression


# ============================================================
# Config
# ============================================================
st.set_page_config(
    page_title="Gemelo Digital PoC — Operación + Finanzas + ML",
    layout="wide",
)

# ============================================================
# Definiciones
# ============================================================
REQUIRED_COLS = {
    "ship_class", "moves", "Month", "Week", "day_of_week", "hour", "weather_index",
    "service_time_h", "waiting_time_h",
}

GLOSSARY = {
    "ship_class": "Categoría del buque: feeder / intermediate / neopanamax.",
    "moves": "Movimientos estimados de grúa (proxy de carga: más moves ⇒ más operación).",
    "service_time_h": "Horas de servicio (operación en muelle).",
    "waiting_time_h": "Horas de espera (cola) antes de atender el buque.",
    "turnaround_time_h": "Tiempo total en puerto: waiting + service.",
    "is_congested": "Congestión (0/1): waiting_time_h > umbral (configurable).",
    "weather_index": "Índice 0–1 de severidad climática (alto ⇒ más demoras).",
    "day_of_week": "Día semana (0=Lun, …, 6=Dom).",
    "hour": "Hora de arribo (0–23).",
    "revenue_usd": "Ingreso estimado (USD) por llamada (si viene en el CSV).",
    "cost_usd": "Costo estimado (USD) por llamada (si viene en el CSV).",
    "margin_usd": "Margen estimado (USD) por llamada (si viene en el CSV).",
    "calibration_port": "Puerto usado como referencia/calibración (si aplica).",
}


@dataclass
class EconParams:
    # Ingresos
    base_fee_feeder: float
    base_fee_intermediate: float
    base_fee_neopanamax: float
    fee_per_move: float
    fee_per_service_hour: float
    # Costos
    cost_wait_hour: float
    cost_service_hour: float
    cost_weather_factor: float


@dataclass
class Policy:
    name: str
    demand_factor: float
    efficiency_factor: float
    fixed_cost_usd: float


# ============================================================
# Helpers
# ============================================================
def _safe_float(x, default: float = 0.0) -> float:
    try:
        v = float(x)
        if np.isfinite(v):
            return v
        return default
    except Exception:
        return default


def validate_dataset(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    missing = sorted(list(REQUIRED_COLS - set(df.columns)))
    return (len(missing) == 0), missing


@st.cache_data(show_spinner=False)
def generate_synthetic_dataset(n_calls: int = 4000, seed: int = 42) -> pd.DataFrame:
    """
    Genera un dataset sintético autocontenido (mismo esquema esperado).
    Útil si el usuario no tiene el CSV a mano.
    """
    rng = np.random.default_rng(seed)

    ship_class = rng.choice(["feeder", "intermediate", "neopanamax"], size=n_calls, p=[0.55, 0.35, 0.10])

    moves = np.zeros(n_calls)
    for i, c in enumerate(ship_class):
        if c == "feeder":
            moves[i] = rng.normal(650, 220)
        elif c == "intermediate":
            moves[i] = rng.normal(1600, 450)
        else:
            moves[i] = rng.normal(3600, 900)
    moves = np.clip(moves, 80, 7000).round().astype(int)

    Year = rng.choice([2024, 2025], size=n_calls, p=[0.45, 0.55])
    Month = rng.integers(1, 13, size=n_calls)
    Week = rng.integers(1, 53, size=n_calls)
    day_of_week = rng.integers(0, 7, size=n_calls)
    hour = np.clip(np.round(rng.normal(14, 5, size=n_calls)), 0, 23).astype(int)

    weather_index = rng.beta(2, 6, size=n_calls)

    class_factor = np.where(ship_class == "feeder", 0.9, np.where(ship_class == "intermediate", 1.0, 1.15))
    moves_factor = 1.0 + (moves / 2000.0) * 0.08
    weather_factor = 1.0 + weather_index * 0.35

    base_service = 2.6 * class_factor * moves_factor * weather_factor
    service_time_h = rng.lognormal(mean=np.log(base_service) - 0.5 * (0.28**2), sigma=0.28)
    service_time_h = np.clip(service_time_h, 0.3, 40)

    peak = np.isin(hour, [6, 7, 8, 9, 13, 14, 15, 16]).astype(float)
    base_wait = 0.55 * (1.0 + 0.25 * peak) * (1.0 + weather_index * 0.60)
    waiting_time_h = rng.lognormal(mean=np.log(base_wait) - 0.5 * (0.55**2), sigma=0.55)
    waiting_time_h = np.clip(waiting_time_h, 0.0, 30)

    turnaround_time_h = service_time_h + waiting_time_h

    return pd.DataFrame({
        "demo_port": "Cartagena (sintético)",
        "calibration_port": "Global",
        "country": "CO",
        "Year": Year,
        "Month": Month,
        "Week": Week,
        "ship_class": ship_class,
        "moves": moves,
        "day_of_week": day_of_week,
        "hour": hour,
        "weather_index": weather_index,
        "service_time_h": service_time_h,
        "waiting_time_h": waiting_time_h,
        "turnaround_time_h": turnaround_time_h,
    })


def load_dataset(uploaded_file) -> Optional[pd.DataFrame]:
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file)
    default_path = "cartagena_vessel_calls_sintetico.csv"
    if os.path.exists(default_path):
        return pd.read_csv(default_path)
    return None


def _make_preprocessor() -> ColumnTransformer:
    # IMPORTANTE: cada Pipeline debe tener SU propia instancia del preprocessor
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["ship_class"]),
            ("num", "passthrough", ["moves", "Month", "Week", "day_of_week", "hour", "weather_index"]),
        ]
    )


@st.cache_resource(show_spinner=False)
def train_models(df: pd.DataFrame, congestion_threshold_h: float, random_state: int = 42):
    """
    Entrena:
    - wait_model: regresión waiting_time_h
    - serv_model: regresión service_time_h
    - cong_model: clasificación is_congested (waiting > threshold)
    Retorna modelos + métricas + sigmas residuales para Monte Carlo.
    """
    data = df.copy()
    data["is_congested"] = (data["waiting_time_h"] > congestion_threshold_h).astype(int)

    feature_cols = ["ship_class", "moves", "Month", "Week", "day_of_week", "hour", "weather_index"]
    X = data[feature_cols].copy()
    y_wait = data["waiting_time_h"].copy()
    y_serv = data["service_time_h"].copy()
    y_cong = data["is_congested"].copy()

    X_train, X_test, y_wait_train, y_wait_test, y_serv_train, y_serv_test, y_cong_train, y_cong_test = train_test_split(
        X, y_wait, y_serv, y_cong,
        test_size=0.25,
        random_state=random_state,
        stratify=y_cong,
    )

    wait_model = Pipeline(steps=[
        ("preprocess", _make_preprocessor()),
        ("model", RandomForestRegressor(
            n_estimators=220,
            random_state=random_state,
            n_jobs=-1,
            min_samples_leaf=3,
        )),
    ])

    serv_model = Pipeline(steps=[
        ("preprocess", _make_preprocessor()),
        ("model", RandomForestRegressor(
            n_estimators=220,
            random_state=random_state,
            n_jobs=-1,
            min_samples_leaf=3,
        )),
    ])

    cong_model = Pipeline(steps=[
        ("preprocess", _make_preprocessor()),
        ("model", LogisticRegression(max_iter=1200)),
    ])

    wait_model.fit(X_train, y_wait_train)
    serv_model.fit(X_train, y_serv_train)
    cong_model.fit(X_train, y_cong_train)

    pred_wait = wait_model.predict(X_test)
    pred_serv = serv_model.predict(X_test)
    prob_cong = cong_model.predict_proba(X_test)[:, 1]

    metrics = {
        "MAE_wait_h": float(mean_absolute_error(y_wait_test, pred_wait)),
        "R2_wait": float(r2_score(y_wait_test, pred_wait)),
        "MAE_serv_h": float(mean_absolute_error(y_serv_test, pred_serv)),
        "R2_serv": float(r2_score(y_serv_test, pred_serv)),
        "AUC_cong": float(roc_auc_score(y_cong_test, prob_cong)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }

    sigma_wait = float(np.std((y_wait_test.to_numpy() - pred_wait)))
    sigma_serv = float(np.std((y_serv_test.to_numpy() - pred_serv)))

    feature_names = wait_model.named_steps["preprocess"].get_feature_names_out()

    return {
        "feature_cols": feature_cols,
        "wait_model": wait_model,
        "serv_model": serv_model,
        "cong_model": cong_model,
        "metrics": metrics,
        "sigma_wait": sigma_wait,
        "sigma_serv": sigma_serv,
        "feature_names": feature_names,
        "X_base": X,
    }


def compute_financials(
    ship_class: np.ndarray,
    moves: np.ndarray,
    service_h: np.ndarray,
    waiting_h: np.ndarray,
    weather_index: np.ndarray,
    econ: EconParams,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    base_fee = np.select(
        [ship_class == "feeder", ship_class == "intermediate", ship_class == "neopanamax"],
        [econ.base_fee_feeder, econ.base_fee_intermediate, econ.base_fee_neopanamax],
        default=econ.base_fee_intermediate,
    ).astype(float)

    revenue = base_fee + moves.astype(float) * econ.fee_per_move + service_h.astype(float) * econ.fee_per_service_hour
    cost = waiting_h.astype(float) * econ.cost_wait_hour + service_h.astype(float) * econ.cost_service_hour + weather_index.astype(float) * econ.cost_weather_factor
    margin = revenue - cost
    return revenue, cost, margin


def apply_policy_predictions(
    X: pd.DataFrame,
    models: dict,
    econ: EconParams,
    demand_factor: float,
    efficiency_factor: float,
    eff_impacts_wait_alpha: float,
) -> pd.DataFrame:
    """
    Aplica política sobre X:
    - demanda: escala moves
    - eficiencia: reduce servicio y (parcialmente) la espera
    """
    Xp = X.copy()
    Xp["moves"] = np.clip(Xp["moves"] * float(demand_factor), 50, None)

    feature_cols = models["feature_cols"]

    pred_wait = models["wait_model"].predict(Xp[feature_cols])
    pred_serv = models["serv_model"].predict(Xp[feature_cols])

    pred_serv_adj = np.clip(pred_serv * float(efficiency_factor), 0.0, None)

    alpha = float(np.clip(eff_impacts_wait_alpha, 0.0, 1.0))
    pred_wait_adj = np.clip(pred_wait * (1.0 - alpha * (1.0 - float(efficiency_factor))), 0.0, None)

    pred_turn = pred_wait_adj + pred_serv_adj

    prob_cong = models["cong_model"].predict_proba(Xp[feature_cols])[:, 1]
    ratio = pred_wait_adj / (pred_wait + 1e-9)
    prob_cong_adj = np.clip(prob_cong * ratio, 0.0, 1.0)

    revenue, cost, margin = compute_financials(
        ship_class=Xp["ship_class"].to_numpy(),
        moves=Xp["moves"].to_numpy(),
        service_h=pred_serv_adj,
        waiting_h=pred_wait_adj,
        weather_index=Xp["weather_index"].to_numpy(),
        econ=econ,
    )

    out = Xp.copy()
    out["pred_waiting_h"] = pred_wait_adj
    out["pred_service_h"] = pred_serv_adj
    out["pred_turnaround_h"] = pred_turn
    out["prob_congestion"] = prob_cong_adj
    out["pred_revenue_usd"] = revenue
    out["pred_cost_usd"] = cost
    out["pred_margin_usd"] = margin
    return out


def evaluate_policies_deterministic(
    X: pd.DataFrame,
    models: dict,
    econ: EconParams,
    policies: List[Policy],
    eff_impacts_wait_alpha: float,
) -> pd.DataFrame:
    rows = []
    for pol in policies:
        out = apply_policy_predictions(
            X=X,
            models=models,
            econ=econ,
            demand_factor=pol.demand_factor,
            efficiency_factor=pol.efficiency_factor,
            eff_impacts_wait_alpha=eff_impacts_wait_alpha,
        )
        margin_total = float(out["pred_margin_usd"].sum() - pol.fixed_cost_usd)
        rows.append({
            "Política": pol.name,
            "Demanda_factor": pol.demand_factor,
            "Eficiencia_factor": pol.efficiency_factor,
            "Costo_fijo_USD": pol.fixed_cost_usd,
            "Espera_mean_h": float(out["pred_waiting_h"].mean()),
            "Servicio_mean_h": float(out["pred_service_h"].mean()),
            "Turn_mean_h": float(out["pred_turnaround_h"].mean()),
            "P(cong)_mean": float(out["prob_congestion"].mean()),
            "Margen_total_USD": margin_total,
        })
    det = pd.DataFrame(rows).sort_values("Margen_total_USD", ascending=False).reset_index(drop=True)
    det.insert(0, "Ranking_det", np.arange(1, len(det) + 1))
    return det


def monte_carlo_policies(
    X: pd.DataFrame,
    models: dict,
    econ: EconParams,
    policies: List[Policy],
    mc_runs: int,
    seed: int,
    eff_impacts_wait_alpha: float,
    demand_noise_sigma: float = 0.05,
    weather_noise_sigma: float = 0.05,
    sample_size: int = 1200,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(int(seed))
    N_total = len(X)
    n = int(min(max(200, sample_size), N_total))
    idx = rng.choice(np.arange(N_total), size=n, replace=False)
    Xs = X.iloc[idx].reset_index(drop=True)

    scale = N_total / n

    sigma_wait = float(models["sigma_wait"])
    sigma_serv = float(models["sigma_serv"])
    feature_cols = models["feature_cols"]

    rows = []

    for run in range(1, int(mc_runs) + 1):
        demand_shock = rng.normal(1.0, demand_noise_sigma, size=n)
        weather_shock = rng.normal(0.0, weather_noise_sigma, size=n)

        for pol in policies:
            Xp = Xs.copy()
            Xp["moves"] = np.clip(Xp["moves"] * pol.demand_factor * demand_shock, 50, None)
            Xp["weather_index"] = np.clip(Xp["weather_index"] + weather_shock, 0.0, 1.0)

            pred_wait = models["wait_model"].predict(Xp[feature_cols])
            pred_serv = models["serv_model"].predict(Xp[feature_cols])

            # Eficiencia
            pred_serv = np.clip(pred_serv * pol.efficiency_factor, 0.0, None)
            alpha = float(np.clip(eff_impacts_wait_alpha, 0.0, 1.0))
            pred_wait = np.clip(pred_wait * (1.0 - alpha * (1.0 - pol.efficiency_factor)), 0.0, None)

            # Ruido residual (incertidumbre del modelo)
            pred_wait = np.clip(pred_wait + rng.normal(0.0, max(sigma_wait, 1e-9), size=n), 0.0, None)
            pred_serv = np.clip(pred_serv + rng.normal(0.0, max(sigma_serv, 1e-9), size=n), 0.0, None)

            prob_cong = models["cong_model"].predict_proba(Xp[feature_cols])[:, 1]
            prob_cong = np.clip(prob_cong * (pred_wait / (pred_wait.mean() + 1e-9)), 0.0, 1.0)

            revenue, cost, margin = compute_financials(
                ship_class=Xp["ship_class"].to_numpy(),
                moves=Xp["moves"].to_numpy(),
                service_h=pred_serv,
                waiting_h=pred_wait,
                weather_index=Xp["weather_index"].to_numpy(),
                econ=econ,
            )

            rows.append({
                "run": run,
                "policy": pol.name,
                "margin_total_usd": float(margin.sum() * scale - pol.fixed_cost_usd),
                "p_cong_mean": float(prob_cong.mean()),
                "wait_mean_h": float(pred_wait.mean()),
                "turn_mean_h": float((pred_wait + pred_serv).mean()),
            })

    mc = pd.DataFrame(rows)

    pivot = mc.pivot(index="run", columns="policy", values="margin_total_usd").dropna()
    winners = pivot.idxmax(axis=1)
    win_prob = winners.value_counts(normalize=True)

    summary = []
    for pol in policies:
        x = mc.loc[mc["policy"] == pol.name, "margin_total_usd"].to_numpy()
        summary.append({
            "Política": pol.name,
            "Margen_total_mean": float(np.mean(x)),
            "Margen_total_p10": float(np.quantile(x, 0.10)),
            "Margen_total_p90": float(np.quantile(x, 0.90)),
            "P(margen<0)": float(np.mean(x < 0)),
            "P_ganar": float(win_prob.get(pol.name, 0.0)),
            "P(cong)_mean": float(mc.loc[mc["policy"] == pol.name, "p_cong_mean"].mean()),
            "Espera_mean_h": float(mc.loc[mc["policy"] == pol.name, "wait_mean_h"].mean()),
            "Turn_mean_h": float(mc.loc[mc["policy"] == pol.name, "turn_mean_h"].mean()),
        })

    summary_df = pd.DataFrame(summary).sort_values("P_ganar", ascending=False).reset_index(drop=True)
    summary_df.insert(0, "Ranking_MC", np.arange(1, len(summary_df) + 1))
    return mc, summary_df


def plot_hist_overlay(df: pd.DataFrame, value_col: str, group_col: str, title: str, xlabel: str):
    fig = plt.figure()
    for g in df[group_col].unique():
        x = df.loc[df[group_col] == g, value_col].to_numpy()
        plt.hist(x, bins=30, alpha=0.6, label=str(g))
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Frecuencia")
    plt.legend()
    plt.tight_layout()
    return fig


# ============================================================
# UI
# ============================================================
st.title("Gemelo Digital PoC — Operación + Finanzas + ML (Cartagena, sintético)")
st.caption("Dashboard Streamlit: datos sintéticos + modelos ML + escenarios + Monte Carlo (riesgo).")

with st.sidebar:
    st.header("1) Datos")
    uploaded = st.file_uploader("Cargar CSV (opcional)", type=["csv"])
    use_generator = st.checkbox("Si no tengo CSV, generar dataset de ejemplo", value=False)

    st.divider()
    st.header("2) Operación (umbral + supuestos)")
    congestion_threshold = st.slider("Umbral congestión (h espera)", 0.25, 5.0, 1.0, step=0.25)
    eff_wait_alpha = st.slider("Impacto eficiencia en espera (alpha)", 0.0, 1.0, 0.5, step=0.05)
    st.caption("PoC: eficiencia reduce servicio y también una fracción de la espera (alpha).")

    st.divider()
    st.header("3) Finanzas (USD) — supuestos editables")
    st.subheader("Ingresos")
    base_fee_feeder = st.number_input("Tarifa base feeder (USD)", value=18000, step=1000)
    base_fee_inter = st.number_input("Tarifa base intermediate (USD)", value=32000, step=1000)
    base_fee_neo = st.number_input("Tarifa base neopanamax (USD)", value=65000, step=1000)
    fee_per_move = st.number_input("Fee por movimiento (USD/move)", value=22, step=1)
    fee_per_service_hour = st.number_input("Fee por hora de servicio (USD/h)", value=850, step=50)

    st.subheader("Costos")
    cost_wait_hour = st.number_input("Costo por hora de espera (USD/h)", value=900, step=50)
    cost_service_hour = st.number_input("Costo por hora de servicio (USD/h)", value=420, step=20)
    cost_weather_factor = st.number_input("Costo clima (USD * weather_index)", value=8000, step=500)

    econ = EconParams(
        base_fee_feeder=_safe_float(base_fee_feeder, 18000),
        base_fee_intermediate=_safe_float(base_fee_inter, 32000),
        base_fee_neopanamax=_safe_float(base_fee_neo, 65000),
        fee_per_move=_safe_float(fee_per_move, 22),
        fee_per_service_hour=_safe_float(fee_per_service_hour, 850),
        cost_wait_hour=_safe_float(cost_wait_hour, 900),
        cost_service_hour=_safe_float(cost_service_hour, 420),
        cost_weather_factor=_safe_float(cost_weather_factor, 8000),
    )

    st.divider()
    st.header("4) Escenario (gemelo)")
    scenario_demand = st.slider("Factor demanda (escala moves)", 0.7, 1.2, 1.0, step=0.01)
    scenario_eff = st.slider("Factor eficiencia (↓ servicio)", 0.7, 1.1, 1.0, step=0.01)

    st.divider()
    st.header("5) Monte Carlo (A/B/C)")
    mc_runs = st.slider("Corridas MC (N)", 50, 1000, 300, step=50)
    mc_seed = st.number_input("Seed", min_value=0, value=123, step=1)
    mc_sample = st.slider("Muestra para MC (performance)", 300, 4000, 1200, step=100)
    st.caption("PoC: MC usa una muestra aleatoria y escala totales para ser rápido.")


# ----------------------------
# Cargar datos
# ----------------------------
df_raw = load_dataset(uploaded)
if df_raw is None and use_generator:
    df_raw = generate_synthetic_dataset(n_calls=4000, seed=42)

if df_raw is None:
    st.warning(
        "No se cargó un dataset. Sube un CSV o marca 'generar dataset de ejemplo'. "
        "También puedes poner un CSV junto al script con nombre 'cartagena_vessel_calls_sintetico.csv'."
    )
    st.stop()

df = df_raw.copy()
for c in ["moves","Month","Week","day_of_week","hour","weather_index","service_time_h","waiting_time_h"]:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
df = df.dropna(subset=list(REQUIRED_COLS)).reset_index(drop=True)
df["is_congested"] = (df["waiting_time_h"] > float(congestion_threshold)).astype(int)
if "turnaround_time_h" not in df.columns:
    df["turnaround_time_h"] = df["service_time_h"] + df["waiting_time_h"]

ok, missing = validate_dataset(df)
if not ok:
    st.error(f"El dataset no tiene columnas requeridas: {missing}")
    st.stop()

# Baseline financiero usando los supuestos editables (para que sea comparable con el gemelo)
rev0, cost0, mar0 = compute_financials(
    ship_class=df["ship_class"].to_numpy(),
    moves=df["moves"].to_numpy(),
    service_h=df["service_time_h"].to_numpy(),
    waiting_h=df["waiting_time_h"].to_numpy(),
    weather_index=df["weather_index"].to_numpy(),
    econ=econ,
)

# Entrenar modelos
with st.spinner("Entrenando modelos ML (espera/servicio + P(congestión))..."):
    models = train_models(df, congestion_threshold_h=float(congestion_threshold), random_state=42)

X_base = models["X_base"]


# ============================================================
# Tabs
# ============================================================
tab_data, tab_ml, tab_twin = st.tabs(["📊 Datos & KPIs", "🤖 ML (Predicción)", "🧭 Gemelo (Escenarios + Riesgo)"])

with tab_data:
    st.subheader("KPIs baseline (observado + finanzas con supuestos)")
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Buques (calls)", f"{len(df):,}")
    k2.metric("Espera prom (h)", f"{df['waiting_time_h'].mean():.2f}")
    k3.metric("Servicio prom (h)", f"{df['service_time_h'].mean():.2f}")
    k4.metric("Turnaround prom (h)", f"{df['turnaround_time_h'].mean():.2f}")
    k5.metric("P(congestión)", f"{df['is_congested'].mean()*100:.1f}%")
    k6.metric("Margen total (USD)", f"${float(mar0.sum()):,.0f}")

    st.divider()

    c1, c2 = st.columns([1.25, 1.0])
    with c1:
        st.markdown("### Vista rápida de datos")
        st.dataframe(df.head(25), use_container_width=True)
    with c2:
        st.markdown("### Distribución por clase")
        class_counts = df["ship_class"].value_counts().rename_axis("ship_class").reset_index(name="count")
        st.bar_chart(class_counts.set_index("ship_class"))

    st.divider()
    st.markdown("### Glosario + distribución")
    col_sel, col_plot = st.columns([1.0, 1.3])
    with col_sel:
        var_list = sorted(list(GLOSSARY.keys()))
        default_idx = var_list.index("waiting_time_h") if "waiting_time_h" in var_list else 0
        var = st.selectbox("Variable", options=var_list, index=default_idx)
        st.info(GLOSSARY.get(var, ""))
    with col_plot:
        if var in df.columns:
            fig = plt.figure()
            if df[var].dtype == "object":
                counts = df[var].value_counts().head(15)
                plt.bar(counts.index.astype(str), counts.values)
                plt.xticks(rotation=45, ha="right")
                plt.ylabel("Frecuencia")
            else:
                x = df[var].dropna().to_numpy()
                plt.hist(x, bins=30)
                plt.ylabel("Frecuencia")
            plt.title(var)
            plt.tight_layout()
            st.pyplot(fig, clear_figure=True)

    st.divider()
    st.markdown("### Tendencia semanal (promedios)")
    if {"Year","Week"}.issubset(df.columns):
        ts = df.groupby(["Year","Week"], as_index=False).agg(
            waiting_mean=("waiting_time_h","mean"),
            service_mean=("service_time_h","mean"),
            cong_rate=("is_congested","mean"),
        )
        ts["YearWeek"] = ts["Year"].astype(str) + "-W" + ts["Week"].astype(int).astype(str).str.zfill(2)
        ts = ts.sort_values(["Year","Week"])
        st.line_chart(ts.set_index("YearWeek")[["waiting_mean","service_mean"]])
        st.line_chart(ts.set_index("YearWeek")[["cong_rate"]])

    st.divider()
    st.markdown("### Exportar dataset (el que estás usando ahora)")
    csv_data = df.to_csv(index=False).encode("utf-8")
    st.download_button("Descargar dataset (CSV)", csv_data, file_name="dataset_poc_cartagena.csv", mime="text/csv")


with tab_ml:
    st.subheader("Métricas del modelo (holdout)")
    m = models["metrics"]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("MAE espera (h)", f"{m['MAE_wait_h']:.3f}")
    c2.metric("R² espera", f"{m['R2_wait']:.3f}")
    c3.metric("MAE servicio (h)", f"{m['MAE_serv_h']:.3f}")
    c4.metric("R² servicio", f"{m['R2_serv']:.3f}")
    c5.metric("AUC congestión", f"{m['AUC_cong']:.3f}")
    st.caption(f"Train: {m['n_train']:,} | Test: {m['n_test']:,} | σ_wait≈{models['sigma_wait']:.3f}h | σ_serv≈{models['sigma_serv']:.3f}h")

    st.divider()
    st.markdown("### Importancia de variables (RandomForest) — interpretación rápida")
    wait_rf = models["wait_model"].named_steps["model"]
    feat_names = models["feature_names"]
    importances = pd.DataFrame({"feature": feat_names, "importance": wait_rf.feature_importances_})
    top_imp = importances.sort_values("importance", ascending=False).head(12).reset_index(drop=True)
    st.dataframe(top_imp, use_container_width=True)
    fig_imp = plt.figure()
    plt.barh(top_imp["feature"][::-1], top_imp["importance"][::-1])
    plt.xlabel("Importancia")
    plt.title("Top variables (espera)")
    plt.tight_layout()
    st.pyplot(fig_imp, clear_figure=True)

    st.divider()
    st.markdown("### Predicción para un buque hipotético (demo comercial)")
    colA, colB = st.columns([1.0, 1.2])

    with colA:
        ship_class = st.selectbox("Clase de buque", ["feeder","intermediate","neopanamax"], index=1)
        moves = st.slider("Moves (movimientos)", 80, 7000, 1600, step=10)
        month = st.slider("Mes", 1, 12, 6)
        week = st.slider("Semana", 1, 52, 25)
        dow = st.slider("Día semana (0=Lun..6=Dom)", 0, 6, 2)
        hour = st.slider("Hora arribo", 0, 23, 14)
        weather = st.slider("Weather index (0..1)", 0.0, 1.0, 0.25, step=0.01)

    X_one = pd.DataFrame([{
        "ship_class": ship_class,
        "moves": moves,
        "Month": month,
        "Week": week,
        "day_of_week": dow,
        "hour": hour,
        "weather_index": weather,
    }])

    pred_wait = float(models["wait_model"].predict(X_one)[0])
    pred_serv = float(models["serv_model"].predict(X_one)[0])
    prob_cong = float(models["cong_model"].predict_proba(X_one)[:, 1][0])

    rev, cost, mar = compute_financials(
        ship_class=X_one["ship_class"].to_numpy(),
        moves=X_one["moves"].to_numpy(),
        service_h=np.array([pred_serv]),
        waiting_h=np.array([pred_wait]),
        weather_index=X_one["weather_index"].to_numpy(),
        econ=econ,
    )

    with colB:
        st.markdown("#### Resultados predictivos")
        k1, k2, k3 = st.columns(3)
        k1.metric("Espera (h)", f"{pred_wait:.2f}")
        k2.metric("Servicio (h)", f"{pred_serv:.2f}")
        k3.metric("P(congestión)", f"{prob_cong*100:.1f}%")

        st.markdown("#### Estimación financiera (1 buque)")
        k4, k5, k6 = st.columns(3)
        k4.metric("Ingreso (USD)", f"${float(rev[0]):,.0f}")
        k5.metric("Costo (USD)", f"${float(cost[0]):,.0f}")
        k6.metric("Margen (USD)", f"${float(mar[0]):,.0f}")


with tab_twin:
    st.subheader("Escenario interactivo (gemelo) — operación + finanzas (predicho)")
    st.caption("Demanda escala moves. Eficiencia reduce servicio y parte de la espera (alpha).")

    scenario_df = apply_policy_predictions(
        X=X_base,
        models=models,
        econ=econ,
        demand_factor=float(scenario_demand),
        efficiency_factor=float(scenario_eff),
        eff_impacts_wait_alpha=float(eff_wait_alpha),
    )

    s1, s2, s3, s4, s5 = st.columns(5)
    s1.metric("Espera pred (h)", f"{scenario_df['pred_waiting_h'].mean():.2f}")
    s2.metric("Servicio pred (h)", f"{scenario_df['pred_service_h'].mean():.2f}")
    s3.metric("Turnaround pred (h)", f"{scenario_df['pred_turnaround_h'].mean():.2f}")
    s4.metric("P(cong) pred", f"{scenario_df['prob_congestion'].mean()*100:.1f}%")
    s5.metric("Margen total (USD)", f"${scenario_df['pred_margin_usd'].sum():,.0f}")

    st.divider()
    c1, c2 = st.columns([1.25, 1.0])
    with c1:
        st.markdown("### Tabla de predicciones (muestra)")
        show_cols = [
            "ship_class","moves","weather_index",
            "pred_waiting_h","pred_service_h","prob_congestion",
            "pred_revenue_usd","pred_cost_usd","pred_margin_usd"
        ]
        st.dataframe(scenario_df[show_cols].head(25), use_container_width=True)

        csv_scen = scenario_df[show_cols].to_csv(index=False).encode("utf-8")
        st.download_button("Descargar predicciones escenario (CSV)", csv_scen, file_name="poc_predicciones_escenario.csv", mime="text/csv")
    with c2:
        st.markdown("### Distribución margen (predicho)")
        fig = plt.figure()
        plt.hist(scenario_df["pred_margin_usd"].to_numpy(), bins=30)
        plt.xlabel("Margen (USD)")
        plt.ylabel("Frecuencia")
        plt.tight_layout()
        st.pyplot(fig, clear_figure=True)

        st.markdown("### Distribución P(congestión)")
        fig2 = plt.figure()
        plt.hist(scenario_df["prob_congestion"].to_numpy(), bins=30)
        plt.xlabel("Probabilidad")
        plt.ylabel("Frecuencia")
        plt.tight_layout()
        st.pyplot(fig2, clear_figure=True)

    st.divider()
    st.markdown("## A/B/C — 3 alternativas con probabilidades (Monte Carlo)")
    st.caption("1) tabla determinística rápida  2) Monte Carlo: probabilidad de ganar por margen.")

    colp1, colp2, colp3 = st.columns(3)
    with colp1:
        st.markdown("**A (Base)**")
        A_d = st.number_input("A demanda", value=1.00, step=0.01, format="%.2f")
        A_e = st.number_input("A eficiencia", value=1.00, step=0.01, format="%.2f")
        A_fix = st.number_input("A costo fijo (USD)", value=0, step=1000)
    with colp2:
        st.markdown("**B (Ventanas)**")
        B_d = st.number_input("B demanda", value=0.90, step=0.01, format="%.2f")
        B_e = st.number_input("B eficiencia", value=1.00, step=0.01, format="%.2f")
        B_fix = st.number_input("B costo fijo (USD)", value=20000, step=1000)
    with colp3:
        st.markdown("**C (Eficiencia)**")
        C_d = st.number_input("C demanda", value=1.00, step=0.01, format="%.2f")
        C_e = st.number_input("C eficiencia", value=0.90, step=0.01, format="%.2f")
        C_fix = st.number_input("C costo fijo (USD)", value=30000, step=1000)

    policies = [
        Policy("A (Base)", float(A_d), float(A_e), float(A_fix)),
        Policy("B (Ventanas)", float(B_d), float(B_e), float(B_fix)),
        Policy("C (Eficiencia)", float(C_d), float(C_e), float(C_fix)),
    ]

    det_df = evaluate_policies_deterministic(
        X=X_base,
        models=models,
        econ=econ,
        policies=policies,
        eff_impacts_wait_alpha=float(eff_wait_alpha),
    )
    st.markdown("### Ranking determinístico (rápido, sin incertidumbre)")
    st.dataframe(det_df, use_container_width=True)

    st.divider()
    run_mc = st.button("▶️ Ejecutar Monte Carlo y rankear por probabilidad (margen)")

    if run_mc:
        with st.spinner("Corriendo Monte Carlo..."):
            mc_df, summary_df = monte_carlo_policies(
                X=X_base,
                models=models,
                econ=econ,
                policies=policies,
                mc_runs=int(mc_runs),
                seed=int(mc_seed),
                eff_impacts_wait_alpha=float(eff_wait_alpha),
                sample_size=int(mc_sample),
            )

        st.success("Listo: ranking probabilístico + distribuciones.")

        left, right = st.columns([1.2, 1.0])
        with left:
            st.markdown("### Ranking Monte Carlo (probabilidad de ganar + riesgo)")
            st.dataframe(summary_df, use_container_width=True)
            csv_sum = summary_df.to_csv(index=False).encode("utf-8")
            st.download_button("Descargar resumen MC (CSV)", csv_sum, file_name="poc_ranking_mc.csv", mime="text/csv")
        with right:
            top = summary_df.iloc[0]
            st.markdown("### Resumen del ganador")
            st.metric("Política", top["Política"])
            st.metric("P_ganar", f"{top['P_ganar']*100:.1f}%")
            st.metric("Margen mean", f"${top['Margen_total_mean']:,.0f}")
            st.metric("P(margen<0)", f"{top['P(margen<0)']*100:.1f}%")

        st.divider()
        st.markdown("### Distribución de margen por política (Monte Carlo)")
        fig = plot_hist_overlay(mc_df, "margin_total_usd", "policy", "Margen total (USD) por política", "Margen total (USD)")
        st.pyplot(fig, clear_figure=True)

        st.markdown("### Distribución de P(congestión) promedio por política (Monte Carlo)")
        fig2 = plot_hist_overlay(mc_df, "p_cong_mean", "policy", "P(congestión) promedio por política", "P(congestión)")
        st.pyplot(fig2, clear_figure=True)

        st.divider()
        csv_mc = mc_df.to_csv(index=False).encode("utf-8")
        st.download_button("Descargar detalle Monte Carlo (CSV)", csv_mc, file_name="poc_montecarlo_detalle.csv", mime="text/csv")
    else:
        st.info("Pulsa el botón para correr Monte Carlo y obtener probabilidades A/B/C.")
