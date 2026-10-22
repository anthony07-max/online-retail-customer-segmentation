"""Customer segmentation dashboard. Run: streamlit run app/streamlit_app.py"""
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PROC = Path(__file__).resolve().parents[1] / "data" / "processed"
st.set_page_config(page_title="Online retail: segmentation, retention and CLV", layout="wide")


@st.cache_data
def load():
    return (pd.read_csv(PROC / "customers_rfm_clv.csv"), pd.read_csv(PROC / "monthly_kpis.csv", parse_dates=["month"]),
            pd.read_csv(PROC / "cohort_retention.csv", parse_dates=["cohort"]), pd.read_csv(PROC / "rfm_segment_profiles.csv"),
            json.loads((PROC / "key_findings.json").read_text()))


cust, kpis, coh, seg, kf = load()
st.title("Online Retail II: customer segmentation, retention and lifetime value")
st.caption("UK online gift wholesaler/retailer, Dec 2009 to Dec 2011 (UCI Online Retail II, CC BY 4.0). Built by Anthony Adusei-Poku (@anthony07-max).")

countries = ["All"] + sorted(cust.country.unique())
country = st.sidebar.selectbox("Country", countries)
segs = st.sidebar.multiselect("RFM segments", sorted(cust.segment.unique()), default=sorted(cust.segment.unique()))
c = cust[cust.segment.isin(segs)]
if country != "All":
    c = c[c.country == country]

m = st.columns(5)
m[0].metric("Customers", f"{len(c):,}")
m[1].metric("Lifetime revenue", f"£{c.monetary.sum()/1e6:.2f}m")
m[2].metric("Avg orders", f"{c.frequency.mean():.1f}")
m[3].metric("Predicted 12-month CLV", f"£{c.clv_12m.sum()/1e6:.2f}m")
m[4].metric("Mean P(alive)", f"{c.p_alive.mean():.2f}")

t1, t2, t3, t4 = st.tabs(["Segments", "Cohort retention", "Trading KPIs", "Customer lookup"])
with t1:
    g = c.groupby("segment").agg(customers=("customer_id", "size"), revenue=("monetary", "sum"), clv_12m=("clv_12m", "sum"),
                                 recency=("recency_days", "median"), orders=("frequency", "median")).reset_index()
    col1, col2 = st.columns(2)
    col1.plotly_chart(px.treemap(g, path=["segment"], values="revenue", color="recency", color_continuous_scale="RdYlGn_r",
                                 title="Lifetime revenue by segment (colour = median recency, days)"), width="stretch")
    col2.plotly_chart(px.scatter(c, x="recency_days", y="monetary", color="cluster_name", log_y=True, opacity=0.5,
                                 hover_data=["customer_id", "frequency", "segment"], title="k-means clusters"), width="stretch")
    st.dataframe(seg[["segment", "customers", "customer_share_pct", "revenue_share_pct", "avg_recency_days", "avg_orders",
                      "avg_spend", "recommended_action"]].round(1), hide_index=True, width="stretch")
with t2:
    h = coh[coh.cohort < "2011-12-01"].pivot(index="cohort", columns="months_since", values="retention")
    h.index = h.index.strftime("%Y-%m")
    st.plotly_chart(px.imshow(h * 100, color_continuous_scale="YlGnBu", zmax=50, aspect="auto", text_auto=".0f",
                              labels={"x": "Months since first purchase", "y": "Cohort", "color": "% active"}, height=700), width="stretch")
with t3:
    k = kpis[kpis.month < "2011-12-01"]
    metric = st.selectbox("KPI", ["revenue", "orders", "active_customers", "new_customers", "avg_order_value"])
    st.plotly_chart(px.bar(k, x="month", y=metric), width="stretch")
with t4:
    cid = st.number_input("Customer ID", value=int(c.customer_id.iloc[0]) if len(c) else 12346, step=1)
    st.dataframe(cust[cust.customer_id == cid], hide_index=True, width="stretch")
    st.write("Top 20 customers by predicted 12-month CLV (current filters)")
    st.dataframe(c.nlargest(20, "clv_12m"), hide_index=True, width="stretch")
