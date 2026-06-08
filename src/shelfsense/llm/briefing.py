"""Daily store briefing — Claude when a key is present, a templated fallback otherwise.

The fallback means the demo always produces a sensible briefing (no key, no network),
and the Claude path layers natural language on top of the same honest facts.
"""

from __future__ import annotations

import json

import pandas as pd

from ..config import settings

PROMPT = (
    "You are a retail operations analyst writing a short daily briefing for a store "
    "manager. Using ONLY the facts in this JSON, write 4-6 crisp bullet points covering "
    "the biggest stockout risks, any anomalies, the demand outlook, and one concrete "
    "action for today. Be specific and brief.\n\nFACTS:\n{facts}"
)


def build_facts(serving: pd.DataFrame, alerts: pd.DataFrame, uplift: dict) -> dict:
    serving = serving.copy()
    serving["date"] = pd.to_datetime(serving["date"])
    latest_day = serving["date"].max()
    latest = serving[serving["date"] == latest_day]
    stock = alerts[alerts["type"] == "stockout"].nlargest(3, "score")
    anom = alerts[alerts["type"] == "anomaly"].nlargest(3, "score")
    return {
        "date": str(latest_day.date()),
        "stores": int(serving["store_id"].nunique()),
        "products": int(serving["item_id"].nunique()),
        "avg_daily_forecast": round(float(latest["forecast"].mean()), 2),
        "n_stockout_alerts": int((alerts["type"] == "stockout").sum()),
        "top_stockout_risks": [
            {"store": r.store_id, "product": r.item_id, "risk": round(float(r.score), 3)}
            for r in stock.itertuples()
        ],
        "n_anomalies": int((alerts["type"] == "anomaly").sum()),
        "top_anomalies": [
            {"store": r.store_id, "product": r.item_id, "score": round(float(r.score), 3)}
            for r in anom.itertuples()
        ],
        "promo_lift_pct": uplift.get("overall", {}).get("lift_pct"),
    }


def template_briefing(facts: dict) -> str:
    lines = [f"### Daily briefing — {facts['date']}", ""]
    lines.append(
        f"- **Demand outlook:** ~{facts['avg_daily_forecast']} units/product/day "
        f"across {facts['stores']} stores and {facts['products']} products."
    )
    if facts["top_stockout_risks"]:
        top = facts["top_stockout_risks"][0]
        lines.append(
            f"- **Top stockout risk:** {top['store']} · {top['product']} "
            f"({top['risk']:.0%}). {facts['n_stockout_alerts']} items flagged — prioritise restock."
        )
    if facts["n_anomalies"]:
        lines.append(f"- **Anomalies:** {facts['n_anomalies']} unusual demand/spoilage signals to review.")
    if facts.get("promo_lift_pct") is not None:
        lines.append(
            f"- **Promotions:** adjusted lift ~{facts['promo_lift_pct']}% — promos are working; "
            "protect stock on promoted lines."
        )
    lines.append("- **Action:** clear the top stockout list before midday; investigate flagged anomalies.")
    return "\n".join(lines)


def generate_briefing(facts: dict, model: str | None = None) -> tuple[str, str]:
    """Return (markdown, source). source notes whether Claude or the template produced it."""
    key = settings.anthropic_api_key
    if not key:
        return template_briefing(facts), "template (no ANTHROPIC_API_KEY)"
    try:
        import anthropic

        client = anthropic.Anthropic(api_key=key)
        chosen = model or settings.claude_model
        msg = client.messages.create(
            model=chosen,
            max_tokens=400,
            messages=[{"role": "user", "content": PROMPT.format(facts=json.dumps(facts))}],
        )
        return msg.content[0].text, f"Claude ({chosen})"
    except Exception as exc:  # noqa: BLE001
        return template_briefing(facts) + f"\n\n_(Claude unavailable: {exc})_", "template (fallback)"
