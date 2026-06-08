"""ShelfSense — Streamlit dashboard.

Self-contained: reads the precomputed serving artifacts directly so the live demo never
depends on a separate API being up. SHAP and the Claude briefing run on demand (behind
buttons) so the default render is fast and needs no heavy deps or API key.
"""

from __future__ import annotations

import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from shelfsense.config import settings

st.set_page_config(page_title="ShelfSense", page_icon="🛒", layout="wide")
ART = settings.artifacts
PROC = settings.data_processed


@st.cache_data(show_spinner=False)
def load() -> dict:
    d = {"serving": pd.read_parquet(ART / "serving.parquet")}
    d["serving"]["date"] = pd.to_datetime(d["serving"]["date"])
    d["alerts"] = pd.read_parquet(ART / "alerts.parquet")
    d["stores"] = pd.read_parquet(PROC / "stores.parquet") if (PROC / "stores.parquet").exists() else pd.DataFrame()
    d["segments"] = pd.read_csv(ART / "segments.csv") if (ART / "segments.csv").exists() else pd.DataFrame()
    d["uplift"] = json.loads((ART / "uplift.json").read_text()) if (ART / "uplift.json").exists() else {}
    d["meta"] = json.loads((PROC / "metadata.json").read_text()) if (PROC / "metadata.json").exists() else {}
    fm = ART / "forecast_metrics.json"
    d["fmetrics"] = json.loads(fm.read_text()) if fm.exists() else {}
    bi = ART / "uplift_by_item.csv"
    d["uplift_by_item"] = pd.read_csv(bi) if bi.exists() else pd.DataFrame()
    return d


@st.cache_resource(show_spinner=False)
def _stockout_model():
    import joblib

    return joblib.load(ART / "stockout_model.joblib")


@st.cache_data(show_spinner=False)
def _latest_features() -> pd.DataFrame:
    return pd.read_parquet(ART / "latest_features.parquet")


def _shap_reasons(store_id: str, item_id: str, top: int = 6) -> list[dict]:
    from shelfsense.models.explain import explain_prediction

    lf = _latest_features()
    row = lf[(lf["store_id"] == store_id) & (lf["item_id"] == item_id)]
    so = _stockout_model()
    x = row[so["features"]].copy()
    for col in ("dow", "month"):
        if col in x.columns:
            x[col] = x[col].astype(int)
    return explain_prediction(so["model"], x, top=top)


if not (ART / "serving.parquet").exists():
    st.error("No serving artifacts found. Run `python scripts/build_serving.py` first.")
    st.stop()

D = load()
serving = D["serving"]

st.title("🛒 ShelfSense — Retail Demand & Inventory Intelligence")
if D["meta"].get("data_is_real"):
    st.success(f"Running on **real** data · source: {D['meta'].get('source')}")
else:
    st.warning(f"Demo on **synthetic** data · source: {D['meta'].get('source', 'synthetic')} — "
               "every figure is honestly labelled; models & pipeline are production-shaped.")

store = st.sidebar.selectbox("Store", sorted(serving["store_id"].unique()))
items = sorted(serving.loc[serving["store_id"] == store, "item_id"].unique())
item = st.sidebar.selectbox("Product", items)
sub = serving[(serving["store_id"] == store) & (serving["item_id"] == item)].sort_values("date")

t_fc, t_risk, t_geo, t_promo, t_alerts, t_brief = st.tabs(
    ["📈 Forecast", "⚠️ Risk & Why", "🗺️ Stores & Segments", "🎯 Promo uplift", "🔴 Live alerts", "📝 Daily briefing"]
)

with t_fc:
    fig = go.Figure()
    fig.add_scatter(x=sub["date"], y=sub["units"], name="Actual", mode="lines", line={"color": "#1f77b4"})
    fig.add_scatter(x=sub["date"], y=sub["forecast"], name="Forecast", mode="lines", line={"color": "#ff7f0e"})
    fig.update_layout(title=f"{store} · {item} — daily demand", height=430, margin={"t": 40})
    st.plotly_chart(fig, use_container_width=True)
    fm = D["fmetrics"]
    if fm.get("table"):
        best = min(fm["table"], key=lambda r: r["rmse"])
        c1, c2, c3 = st.columns(3)
        c1.metric("Winning model", fm.get("winner", best["model"]))
        c2.metric("MAE vs seasonal-naive", f"{best['rel_mae_vs_snaive']:.2f}×",
                  help="<1.0 means it beats the last-week baseline")
        c3.metric("Walk-forward RMSE", f"{best['rmse']:.2f}")

with t_risk:
    last = sub.iloc[-1]
    c1, c2 = st.columns(2)
    c1.metric("Stockout risk (latest)", f"{last['stockout_proba']:.1%}")
    c2.metric("Anomaly score (latest)", f"{last['anomaly_score']:.2f}")
    fig = go.Figure()
    fig.add_scatter(x=sub["date"], y=sub["stockout_proba"], name="Stockout prob.", line={"color": "#d62728"})
    fig.add_scatter(x=sub["date"], y=sub["anomaly_score"], name="Anomaly score", yaxis="y2",
                    line={"color": "#9467bd"})
    fig.update_layout(height=360, margin={"t": 30},
                      yaxis2={"overlaying": "y", "side": "right", "showgrid": False})
    st.plotly_chart(fig, use_container_width=True)
    st.caption("**Why is this flagged?** SHAP reason-codes from the stockout model.")
    if st.button("Explain latest with SHAP"):
        try:
            rdf = pd.DataFrame(_shap_reasons(store, item)).sort_values("shap")
            st.plotly_chart(px.bar(rdf, x="shap", y="feature", orientation="h",
                                   color="shap", color_continuous_scale="RdBu",
                                   title="Top drivers (positive pushes risk up)"),
                            use_container_width=True)
        except Exception as exc:  # noqa: BLE001
            st.info(f"SHAP needs the 'explain' extra installed: {exc}")

with t_geo:
    seg = D["segments"]
    stores_df = D["stores"]
    if not seg.empty and not stores_df.empty and {"lat", "lon"}.issubset(stores_df.columns):
        m = stores_df.merge(seg[["store_id", "cluster"]], on="store_id", how="left")
        m["cluster"] = m["cluster"].fillna(-1).astype(int).astype(str)
        fig = px.scatter_mapbox(m.dropna(subset=["lat", "lon"]), lat="lat", lon="lon",
                                color="cluster", hover_name="store_id", zoom=8, height=430)
        fig.update_layout(mapbox_style="open-street-map", margin={"l": 0, "r": 0, "t": 0, "b": 0})
        st.plotly_chart(fig, use_container_width=True)
    if not seg.empty:
        st.plotly_chart(px.scatter(seg, x="pc1", y="pc2", color=seg["cluster"].astype(str),
                                   hover_name="store_id", title="Store archetypes (PCA + KMeans)"),
                        use_container_width=True)

with t_promo:
    o = D["uplift"].get("overall", {})
    if o:
        st.metric("Adjusted promo lift", f"{o['lift_pct']}%",
                  help=f"95% CI {o['ci_low_pct']}–{o['ci_high_pct']}%")
        st.caption(f"Naive ratio **{o['naive_lift_pct']}%** vs adjusted **{o['lift_pct']}%** — "
                   f"regression removes seasonality confounding (p={o['p_value']:.1e}).")
    if not D["uplift_by_item"].empty:
        st.dataframe(D["uplift_by_item"].sort_values("lift_pct", ascending=False), use_container_width=True)

with t_alerts:
    st.caption("Top restock / spoilage alerts (latest day). The API streams these over a WebSocket.")
    alerts = D["alerts"].sort_values("score", ascending=False)

    @st.fragment(run_every=2)
    def _live():
        n = st.session_state.get("alert_i", 0)
        st.session_state["alert_i"] = n + 1
        if len(alerts):
            row = alerts.iloc[n % len(alerts)]
            st.metric(f"🔴 {row['type'].upper()} — {row['store_id']} · {row['item_id']}",
                      f"score {row['score']:.2f}")

    _live()
    st.dataframe(alerts, use_container_width=True, height=300)

with t_brief:
    st.caption("Plain-English daily briefing for a store manager (Claude when a key is set, template otherwise).")
    if st.button("Generate daily briefing"):
        from shelfsense.llm.briefing import build_facts, generate_briefing

        facts = build_facts(serving, D["alerts"], D["uplift"])
        text, src = generate_briefing(facts)
        st.markdown(text)
        st.caption(f"source: {src}")
