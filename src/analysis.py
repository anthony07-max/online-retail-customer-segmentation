"""RFM segmentation, k-means clustering, cohort retention and CLV for UCI Online Retail II."""
import json
from pathlib import Path

import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

import clv

ROOT = Path(__file__).resolve().parents[1]
INTERIM, PROC, CHARTS, SQL = ROOT / "data" / "interim", ROOT / "data" / "processed", ROOT / "charts", ROOT / "sql"
CHARTS.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3, "font.size": 10})
F = {}
SEG_MAP = {  # widely used RFM segment grid on Recency score x Frequency score (1-5)
    r"[1-2][1-2]": "Hibernating", r"[1-2][3-4]": "At Risk", r"[1-2]5": "Can't Lose Them",
    r"3[1-2]": "About to Sleep", r"33": "Need Attention", r"[3-4][4-5]": "Loyal Customers",
    r"41": "Promising", r"51": "New Customers", r"[4-5][2-3]": "Potential Loyalists", r"5[4-5]": "Champions",
}
ACTIONS = {
    "Champions": "Reward and retain: early access, loyalty tier, ask for reviews and referrals. Do not discount.",
    "Loyal Customers": "Upsell higher-value ranges and bundles; membership or volume pricing.",
    "Potential Loyalists": "Nurture to a second/third order: onboarding series, recommendations from past baskets.",
    "New Customers": "Welcome journey and a timed second-order incentive within 30 days.",
    "Promising": "Build habit: replenishment reminders and seasonal catalogue.",
    "Need Attention": "Limited-time personalised offers based on previous categories.",
    "About to Sleep": "Reactivation email with best-sellers; low-cost incentive.",
    "At Risk": "High-priority win-back: personal outreach, account manager call for wholesale buyers.",
    "Can't Lose Them": "Urgent win-back for formerly frequent buyers: survey why they left, tailored offer.",
    "Hibernating": "Low-cost automated reactivation only; suppress from expensive campaigns.",
}


def q(con, name):
    return con.execute((SQL / f"{name}.sql").read_text()).df()


def gbp(x):
    return f"£{x/1e6:.2f}m" if abs(x) >= 1e6 else f"£{x:,.0f}"


def main():
    tx = pd.read_parquet(INTERIM / "transactions.parquet")
    tx_all = pd.read_parquet(INTERIM / "transactions_all.parquet")
    con = duckdb.connect()
    con.register("tx", tx); con.register("tx_all", tx_all)

    # ---------------- KPIs ----------------
    k = q(con, "monthly_kpis"); k.to_csv(PROC / "monthly_kpis.csv", index=False)
    full = k[(k.month >= "2009-12-01") & (k.month < "2011-12-01")]
    y1, y2 = full[full.month < "2010-12-01"], full[full.month >= "2010-12-01"]
    F["kpis"] = {"revenue_total": round(float(tx.revenue.sum())), "customers": int(tx.customer_id.nunique()),
                 "orders": int(tx.invoice.nunique()), "aov": round(float(tx.groupby("invoice").revenue.sum().mean()), 2),
                 "revenue_dec09_nov10": round(float(y1.revenue.sum())), "customers_dec09_nov10": int(tx[tx.invoice_date < "2010-12-01"].customer_id.nunique()),
                 "customers_dec10_nov11": int(tx[(tx.invoice_date >= "2010-12-01") & (tx.invoice_date < "2011-12-01")].customer_id.nunique()),
                 "revenue_dec10_nov11": round(float(y2.revenue.sum())),
                 "peak_month": str(k.loc[k.revenue.idxmax(), "month"])[:7], "peak_revenue": round(float(k.revenue.max()))}
    countries = q(con, "country_kpis"); countries.to_csv(PROC / "country_kpis.csv", index=False)
    F["uk_revenue_share_pct"] = round(100 * float(countries.loc[countries.country == "United Kingdom", "revenue"].sum() / countries.revenue.sum()), 1)
    ret = q(con, "returns"); ret.to_csv(PROC / "monthly_cancellations.csv", index=False)
    F["cancel_rate_overall_pct"] = round(100 * float(ret.cancelled_value.sum() / ret.gross_sales.sum()), 1)

    fig, ax1 = plt.subplots(figsize=(11, 4.2))
    kk = k[k.month < "2011-12-01"]
    ax1.bar(kk.month, kk.revenue / 1e3, width=20, color="#2a6f97", label="Revenue (£k)")
    ax1.set_ylabel("Revenue (£k)")
    ax2 = ax1.twinx(); ax2.plot(kk.month, kk.active_customers, color="#e76f51", marker="o", ms=3, label="Active customers")
    ax2.plot(kk.month, kk.new_customers, color="#f4a261", ls="--", marker="o", ms=3, label="New customers")
    ax2.set_ylabel("Customers"); ax2.grid(False)
    h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax1.legend(h1 + h2, l1 + l2, loc="upper left")
    ax1.set_title("Monthly revenue and customers (identified customers, Dec 2009 to Nov 2011)", weight="bold")
    fig.tight_layout(); fig.savefig(CHARTS / "01_monthly_kpis.png"); plt.close(fig)

    # ---------------- RFM ----------------
    rfm = q(con, "rfm")
    rfm["R"] = pd.qcut(rfm.recency_days.rank(method="first"), 5, labels=[5, 4, 3, 2, 1]).astype(int)
    rfm["F"] = pd.qcut(rfm.frequency.rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    rfm["M"] = pd.qcut(rfm.monetary.rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    rfm["rfm_score"] = rfm.R.astype(str) + rfm.F.astype(str) + rfm.M.astype(str)
    rfm["segment"] = (rfm.R.astype(str) + rfm.F.astype(str)).replace(SEG_MAP, regex=True)
    seg = rfm.groupby("segment").agg(customers=("customer_id", "size"), revenue=("monetary", "sum"),
                                     avg_recency_days=("recency_days", "mean"), avg_orders=("frequency", "mean"),
                                     avg_spend=("monetary", "mean"), median_spend=("monetary", "median")).sort_values("revenue", ascending=False)
    seg["customer_share_pct"] = 100 * seg.customers / seg.customers.sum()
    seg["revenue_share_pct"] = 100 * seg.revenue / seg.revenue.sum()
    seg["recommended_action"] = seg.index.map(ACTIONS)
    seg.round(2).to_csv(PROC / "rfm_segment_profiles.csv")
    F["rfm_segments"] = seg.drop(columns="recommended_action").round(1).to_dict("index")
    top20 = rfm.monetary.sort_values(ascending=False)
    F["top20pct_revenue_share"] = round(100 * float(top20.head(int(len(top20) * 0.2)).sum() / top20.sum()), 1)
    F["one_time_buyers_pct"] = round(100 * float((rfm.frequency == 1).mean()), 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    s2 = seg.sort_values("customers")
    axes[0].barh(s2.index, s2.customer_share_pct, color="#adb5bd", label="% of customers")
    axes[0].barh(s2.index, s2.revenue_share_pct, height=0.4, color="#2a6f97", label="% of revenue")
    axes[0].legend(); axes[0].set_xlabel("%"); axes[0].set_title("RFM segments: customers vs revenue")
    grid = rfm.pivot_table(index="R", columns="F", values="monetary", aggfunc="mean").sort_index(ascending=False)
    im = axes[1].imshow(grid.values, cmap="Blues")
    axes[1].set_xticks(range(5), grid.columns); axes[1].set_yticks(range(5), grid.index)
    axes[1].set_xlabel("Frequency score"); axes[1].set_ylabel("Recency score"); axes[1].grid(False)
    for i in range(5):
        for j in range(5):
            v = grid.values[i, j]
            axes[1].text(j, i, f"£{v:,.0f}" if not np.isnan(v) else "", ha="center", va="center", fontsize=8,
                         color="white" if v > 0.45 * np.nanmax(grid.values) else "black")
    axes[1].set_title("Average lifetime spend by R and F score")
    fig.tight_layout(); fig.savefig(CHARTS / "02_rfm_segments.png"); plt.close(fig)

    # ---------------- k-means ----------------
    X = np.log1p(rfm[["recency_days", "frequency", "monetary"]].clip(lower=0))
    Xs = StandardScaler().fit_transform(X)
    sil, inertia = {}, {}
    for kk_ in range(2, 9):
        km = KMeans(kk_, n_init=20, random_state=42).fit(Xs)
        inertia[kk_] = km.inertia_
        sil[kk_] = silhouette_score(Xs, km.labels_, sample_size=4000, random_state=42)
    best_k = max((k_ for k_ in sil if k_ >= 3), key=sil.get)
    km = KMeans(best_k, n_init=50, random_state=42).fit(Xs)
    rfm["cluster"] = km.labels_
    prof = rfm.groupby("cluster").agg(customers=("customer_id", "size"), recency_days=("recency_days", "median"),
                                      orders=("frequency", "median"), spend=("monetary", "median"), revenue=("monetary", "sum"))
    # name clusters by value rank (spend x orders) and recency
    prof["value_rank"] = (prof.spend.rank() + prof.orders.rank() - prof.recency_days.rank())
    prof = prof.sort_values("value_rank", ascending=False)
    names_by_k = {3: ["High-value regulars", "Mid-value occasional", "Lapsed low-value"],
                  4: ["High-value regulars", "Recent mid-value", "Lapsing mid-value", "Lapsed low-value"],
                  5: ["High-value regulars", "Recent mid-value", "Recent new / low", "Lapsing mid-value", "Lapsed low-value"]}
    names = names_by_k.get(best_k, [f"Cluster {i+1}" for i in range(best_k)])
    if best_k in (4, 5):  # disambiguate recent vs lapsing among middle clusters by recency
        mid = prof.iloc[1:-1].sort_values("recency_days")
        order = [prof.index[0]] + list(mid.index) + [prof.index[-1]]
        prof = prof.loc[order]
    prof["name"] = names
    prof["revenue_share_pct"] = 100 * prof.revenue / prof.revenue.sum()
    prof["customer_share_pct"] = 100 * prof.customers / prof.customers.sum()
    rfm["cluster_name"] = rfm.cluster.map(prof.name)
    prof.round(1).to_csv(PROC / "kmeans_cluster_profiles.csv")
    F["kmeans"] = {"k": best_k, "silhouette": {k_: round(v, 3) for k_, v in sil.items()},
                   "profiles": prof.set_index("name").drop(columns="value_rank").round(1).to_dict("index")}
    # crosstab against RFM segments
    ct = pd.crosstab(rfm.segment, rfm.cluster_name)
    ct.to_csv(PROC / "segment_vs_cluster.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    axes[0].plot(list(inertia), list(inertia.values()), marker="o"); axes[0].set_title("Elbow: inertia by k"); axes[0].set_xlabel("k")
    ax0b = axes[0].twinx(); ax0b.plot(list(sil), list(sil.values()), marker="s", color="#e76f51"); ax0b.set_ylabel("Silhouette", color="#e76f51"); ax0b.grid(False)
    cmap = plt.get_cmap("tab10")
    for i, (cid, r) in enumerate(prof.iterrows()):
        g = rfm[rfm.cluster == cid]
        axes[1].scatter(g.frequency, g.monetary, s=6, alpha=0.4, color=cmap(i), label=r["name"])
        axes[2].scatter(g.recency_days, g.monetary, s=6, alpha=0.4, color=cmap(i))
    for ax, xl in ((axes[1], "Orders (log)"), (axes[2], "Recency, days")):
        ax.set_yscale("log"); ax.set_ylabel("Lifetime spend £ (log)"); ax.set_xlabel(xl)
    axes[1].set_xscale("log"); axes[1].legend(markerscale=3, fontsize=8)
    axes[1].set_title(f"k-means clusters (k={best_k})"); axes[2].set_title("Recency vs spend")
    fig.tight_layout(); fig.savefig(CHARTS / "03_kmeans_clusters.png"); plt.close(fig)

    # ---------------- cohorts ----------------
    co = q(con, "cohort_retention"); co.to_csv(PROC / "cohort_retention.csv", index=False)
    co = co[co.cohort < "2011-12-01"]
    heat = co.pivot(index="cohort", columns="months_since", values="retention")
    heat.index = pd.to_datetime(heat.index).strftime("%Y-%m")
    fig, ax = plt.subplots(figsize=(14, 8))
    im = ax.imshow(heat.values * 100, cmap="YlGnBu", aspect="auto", vmin=0, vmax=50)
    ax.set_yticks(range(len(heat)), [f"{c} (n={int(n)})" for c, n in zip(heat.index, co[co.months_since == 0].set_index("cohort").cohort_size)], fontsize=7)
    ax.set_xticks(range(heat.shape[1]), heat.columns, fontsize=7); ax.grid(False)
    ax.set_xlabel("Months since first purchase"); fig.colorbar(im, ax=ax, label="% of cohort active")
    for i in range(heat.shape[0]):
        for j in range(1, heat.shape[1]):
            v = heat.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{100*v:.0f}", ha="center", va="center", fontsize=5.5, color="white" if v > 0.3 else "black")
    ax.set_title("Monthly cohort retention (% of each acquisition cohort purchasing in month N)", weight="bold")
    fig.tight_layout(); fig.savefig(CHARTS / "04_cohort_retention_heatmap.png"); plt.close(fig)
    dec09 = heat.iloc[0]
    later = co[(co.cohort > "2009-12-01") & (co.cohort <= "2010-11-01")]
    F["cohorts"] = {"dec2009_size": int(co[(co.months_since == 0)].cohort_size.iloc[0]),
                    "dec2009_m1": round(100 * dec09[1], 1), "dec2009_m12": round(100 * dec09[12], 1), "dec2009_m23": round(100 * dec09[23], 1),
                    "later_2010_cohorts_mean_m1": round(100 * later[later.months_since == 1].retention.mean(), 1),
                    "later_2010_cohorts_mean_m3": round(100 * later[later.months_since == 3].retention.mean(), 1),
                    "later_2010_cohorts_mean_m12": round(100 * later[later.months_since == 12].retention.mean(), 1)}
    fig, ax = plt.subplots(figsize=(8, 4))
    curve = later.groupby("months_since").retention.mean()
    ax.plot(dec09.index[1:], 100 * dec09.values[1:], marker="o", ms=3, label="Dec 2009 cohort (incl. pre-existing customers)")
    ax.plot(curve.index[1:], 100 * curve.values[1:], marker="o", ms=3, label="Average of Jan to Nov 2010 cohorts")
    ax.set_xlabel("Months since first purchase"); ax.set_ylabel("% active"); ax.legend(); ax.set_title("Retention curves", weight="bold")
    fig.tight_layout(); fig.savefig(CHARTS / "05_retention_curves.png"); plt.close(fig)

    # ---------------- CLV: BG/NBD + Gamma-Gamma ----------------
    end_all = tx.invoice_date.max()
    cal_end = pd.Timestamp("2011-06-09 23:59:59")
    hold_weeks = (end_all.normalize() - cal_end.normalize()).days / 7
    cal = clv.summarise(tx, cal_end)
    p_cal = clv.fit_bgnbd(cal)
    cal["pred_hold"] = clv.bgnbd_expected(p_cal, cal, hold_weeks)
    hold = tx[(tx.invoice_date > cal_end)].copy(); hold["day"] = hold.invoice_date.dt.normalize()
    cal["actual_hold"] = hold.groupby("customer_id").day.nunique().reindex(cal.index).fillna(0)
    hold_rev = hold.groupby("customer_id").revenue.sum().reindex(cal.index).fillna(0)
    g_cal = clv.fit_gamma_gamma(cal)
    cal["pred_rev"] = cal.pred_hold * clv.gg_expected_value(g_cal, cal)
    naive = cal.x / cal["T"].clip(lower=1) * hold_weeks  # naive baseline: historical repeat rate
    F["clv_validation"] = {
        "calibration_end": "2011-06-09", "holdout_weeks": round(hold_weeks, 1), "customers": len(cal),
        "pred_total_purchases": round(float(cal.pred_hold.sum())), "actual_total_purchases": int(cal.actual_hold.sum()),
        "mae_bgnbd": round(float((cal.pred_hold - cal.actual_hold).abs().mean()), 3),
        "mae_naive_rate": round(float((naive - cal.actual_hold).abs().mean()), 3),
        "corr_purchases": round(float(np.corrcoef(cal.pred_hold, cal.actual_hold)[0, 1]), 3),
        "pred_revenue": round(float(cal.pred_rev.sum())), "actual_revenue": round(float(hold_rev.sum())),
        "corr_revenue": round(float(np.corrcoef(cal.pred_rev, hold_rev)[0, 1]), 3),
        "bgnbd_params": {k_: round(v, 4) for k_, v in p_cal.items()}, "gg_params": {k_: round(v, 4) for k_, v in g_cal.items()},
    }
    # validation chart: by calibration frequency bucket
    cal["x_bucket"] = cal.x.clip(upper=10)
    vb = cal.groupby("x_bucket")[["pred_hold", "actual_hold"]].mean()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
    axes[0].plot(vb.index, vb.actual_hold, marker="o", label="Actual"); axes[0].plot(vb.index, vb.pred_hold, marker="s", ls="--", label="BG/NBD predicted")
    axes[0].set_xlabel("Repeat purchase days in calibration (10 = 10+)"); axes[0].set_ylabel("Mean purchase days in holdout")
    axes[0].set_title(f"Holdout validation ({hold_weeks:.0f} weeks after 9 Jun 2011)"); axes[0].legend()

    full_s = clv.summarise(tx, end_all)
    p_full = clv.fit_bgnbd(full_s); g_full = clv.fit_gamma_gamma(full_s)
    full_s["exp_purchases_12m"] = clv.bgnbd_expected(p_full, full_s, 52)
    full_s["p_alive"] = clv.prob_alive(p_full, full_s)
    full_s["exp_order_value"] = clv.gg_expected_value(g_full, full_s)
    full_s["clv_12m"] = full_s.exp_purchases_12m * full_s.exp_order_value
    rfm = rfm.merge(full_s[["exp_purchases_12m", "p_alive", "exp_order_value", "clv_12m"]], left_on="customer_id", right_index=True, how="left")
    seg_clv = rfm.groupby("segment").agg(customers=("customer_id", "size"), clv_12m_total=("clv_12m", "sum"),
                                         clv_12m_mean=("clv_12m", "mean"), p_alive_mean=("p_alive", "mean")).sort_values("clv_12m_total", ascending=False)
    seg_clv["clv_share_pct"] = 100 * seg_clv.clv_12m_total / seg_clv.clv_12m_total.sum()
    seg_clv.round(2).to_csv(PROC / "segment_clv.csv")
    F["clv_12m"] = {"total": round(float(rfm.clv_12m.sum())), "median": round(float(rfm.clv_12m.median()), 2),
                    "mean": round(float(rfm.clv_12m.mean()), 2),
                    "top10pct_share": round(100 * float(rfm.clv_12m.nlargest(len(rfm) // 10).sum() / rfm.clv_12m.sum()), 1),
                    "by_segment": seg_clv.round(1).to_dict("index"),
                    "at_risk_cant_lose_clv": round(float(seg_clv.loc[[s for s in ["At Risk", "Can't Lose Them"] if s in seg_clv.index], "clv_12m_total"].sum()))}
    sc = seg_clv.sort_values("clv_12m_mean")
    axes[1].barh(sc.index, sc.clv_12m_mean, color="#2a6f97")
    for i, (v, pa) in enumerate(zip(sc.clv_12m_mean, sc.p_alive_mean)):
        axes[1].text(v, i, f" £{v:,.0f}  (P(alive) {pa:.2f})", va="center", fontsize=8)
    axes[1].set_xlabel("Mean predicted 12-month revenue per customer (£)"); axes[1].set_title("12-month CLV by RFM segment")
    axes[1].set_xlim(0, sc.clv_12m_mean.max() * 1.45)
    fig.tight_layout(); fig.savefig(CHARTS / "06_clv_validation_and_segments.png"); plt.close(fig)

    out = rfm[["customer_id", "country", "recency_days", "frequency", "monetary", "R", "F", "M", "rfm_score", "segment",
               "cluster_name", "exp_purchases_12m", "p_alive", "exp_order_value", "clv_12m"]].round(3)
    out.to_csv(PROC / "customers_rfm_clv.csv", index=False)
    (PROC / "key_findings.json").write_text(json.dumps(F, indent=2, default=str))
    print(json.dumps(F, indent=1, default=str))


if __name__ == "__main__":
    main()
