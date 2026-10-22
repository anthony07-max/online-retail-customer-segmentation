# Online retail customer segmentation: RFM, k-means, cohort retention and CLV

Who are the customers that really drive revenue, who is slipping away, and what are they worth over the next year?
This project segments **5,852 customers** of a UK-based online gift retailer and wholesaler. It uses **776,579 sales
lines** (Dec 2009 to Dec 2011) from the public UCI *Online Retail II* dataset and combines a DuckDB SQL KPI layer,
RFM scoring, k-means clustering, monthly cohort retention, and a probabilistic customer lifetime value model
(BG/NBD + Gamma-Gamma) validated on a holdout period. Every segment comes with a business recommendation,
and a Streamlit dashboard lets you explore the results.

Author: Anthony Adusei-Poku ([@anthony07-max](https://github.com/anthony07-max))

![RFM segments](charts/02_rfm_segments.png)

## Key findings

| Headline KPIs (identified customers) | |
|---|---|
| Revenue, Dec 2009 to Dec 2011 | **£17.07m** from 36,594 orders |
| Average order value | £466 |
| UK share of revenue | 83.7% |
| Cancelled value as % of gross sales | 4.2% |
| Dec 2009 to Nov 2010 vs Dec 2010 to Nov 2011 | £8.33m vs £8.23m (-1.3%), with 4,239 vs 4,293 active customers |

1. **Revenue is highly concentrated.** The top 20% of customers generate **77.2%** of revenue, and 27.6% of customers
   bought only once. Sales peak every autumn ahead of Christmas. The biggest month was November 2010 (£1.16m).
2. **RFM: 14% of customers bring in half the revenue.** *Champions* (828 customers, 14.1%) average 19.3 orders and
   £10,606 lifetime spend, and account for **51.4% of revenue**. *Loyal Customers* (19.7%) add another 27.3%.
   *Hibernating* customers are the biggest group (25.8% of customers) but contribute only 3.6% of revenue.
3. **There is a valuable group to win back.** *At Risk* (758 customers, £1.09m historical revenue) and
   *Can't Lose Them* (72 former heavy buyers averaging £6,992 each) have not ordered for 330 to 370 days on average.
   The CLV model gives *Can't Lose Them* a mean probability of still being active of only **0.30**. Their predicted
   next-12-month value is £586 each, against £6,992 historically. Together these two segments are still worth
   about **£0.38m** of predicted 12-month revenue if they can be reactivated.
4. **k-means finds four clear behavioural groups.** k = 4 was chosen on silhouette score (0.367, the best for k of 3
   or more; k = 2 scores 0.44 but only separates active from inactive customers). *High-value regulars* (20.3% of
   customers, median 13 orders, £4,892) bring in **73.5% of revenue**. *Lapsed low-value* customers (33.5%, one order,
   last seen about 400 days ago) bring in 3.6%. The middle splits into *Recent mid-value* and *Lapsing mid-value*
   customers, and the second group is the obvious retention target.
5. **About 1 in 5 new customers comes back.** New-customer cohorts acquired from January to November 2010 average
   **19.8%** active in month 1, 21.5% in month 3 and **17.9% in month 12**. The December 2009 "cohort" (951 customers)
   holds at 35% to 41%, because it includes established customers who had been buying before the data starts.
   Retention tends to rise in the autumn months for most cohorts, which shows a seasonal re-buying pattern.
6. **The CLV model holds up out of sample.** It was fitted on data to 9 June 2011 and predicted the next 26 weeks.
   It forecast **7,645 purchase days against 7,753 actual (-1.4%)**, with a customer-level correlation of 0.85 and a
   lower error than a naive run-rate baseline (MAE 1.045 vs 1.090). It under-predicted holdout revenue by 18%
   (£3.69m vs £4.52m), because the holdout includes the autumn peak and the model has no seasonality.
7. **The predicted next-12-month revenue is £8.99m.** The median customer is worth £598. The top 10% of customers
   account for 57.6% of predicted value, and Champions alone for 50.1%.

| | |
|---|---|
| ![](charts/01_monthly_kpis.png) | ![](charts/03_kmeans_clusters.png) |
| ![](charts/05_retention_curves.png) | ![](charts/06_clv_validation_and_segments.png) |

![Cohort heatmap](charts/04_cohort_retention_heatmap.png)

## Segment playbook

| Segment | Customers | % revenue | Recommended action |
|---|---|---|---|
| Champions | 828 | 51.4% | Reward and retain with early access, a loyalty tier, and requests for reviews and referrals. Do not discount. |
| Loyal Customers | 1,153 | 27.3% | Upsell higher-value ranges and bundles. Offer membership or volume pricing. |
| At Risk | 758 | 6.4% | High-priority win-back: personal outreach, and an account manager call for wholesale buyers. |
| Potential Loyalists | 710 | 4.8% | Move them to a second or third order with an onboarding series and recommendations based on past baskets. |
| Hibernating | 1,511 | 3.6% | Low-cost automated reactivation only. Leave them out of expensive campaigns. |
| Can't Lose Them | 72 | 2.9% | Urgent win-back for former heavy buyers: survey why they left and make a tailored offer. |
| Need Attention | 269 | 2.0% | Limited-time personalised offers based on the categories they bought before. |
| About to Sleep | 383 | 1.2% | Reactivation email with best-sellers and a low-cost incentive. |
| Promising | 114 | 0.2% | Build the habit with replenishment reminders and the seasonal catalogue. |
| New Customers | 54 | 0.1% | Welcome journey, plus a timed second-order incentive within 30 days. |

Full profiles: [`data/processed/rfm_segment_profiles.csv`](data/processed/rfm_segment_profiles.csv),
[`segment_clv.csv`](data/processed/segment_clv.csv) and [`kmeans_cluster_profiles.csv`](data/processed/kmeans_cluster_profiles.csv).

## Methods
- **Cleaning** ([`data_quality.csv`](data/processed/data_quality.csv)): the two workbook sheets overlap in December 2010,
  so 34,335 exact duplicate lines are removed. Postage, bank charges, Amazon fees and manual adjustments are dropped, as
  are zero-price lines. Cancellations (invoices starting with "C") are kept only for the returns KPI. Customer analysis
  uses sales lines with a customer ID, which leaves out 13.1% of sales revenue.
- **SQL layer** ([`sql/`](sql)): monthly KPIs (revenue, orders, active and new customers, AOV), RFM base table, cohort
  retention, country KPIs and the cancellation rate are all computed in DuckDB.
- **RFM:** quintile scores (1 to 5) on recency, frequency (distinct invoices) and monetary value, at a snapshot date of
  10 December 2011. Customers are mapped to ten named segments using the standard R x F grid.
- **k-means:** run on standardised log(1 + R, F, M). k from 2 to 8 is compared on inertia and silhouette, with 50 initialisations.
- **CLV:** BG/NBD (purchase frequency and dropout) and Gamma-Gamma (spend per purchase) models, written directly from
  the published likelihoods ([`src/clv.py`](src/clv.py)) and fitted by maximum likelihood with scipy. Purchases are
  counted as distinct purchase days. CLV is undiscounted predicted **revenue** over 52 weeks, not margin.

## Data source and licence
- **Online Retail II**, UCI Machine Learning Repository, dataset 502:
  <https://archive.ics.uci.edu/dataset/502/online+retail+ii>.
  Chen, D. (2012). *Online Retail II* [Dataset]. https://doi.org/10.24432/C5CG6D.
  Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
  The raw workbook is not committed (`src/download.py` fetches it). The committed files are derived, aggregated or
  customer-level summaries keyed by the dataset's anonymised customer IDs. Changes made: cleaning and aggregation as described above.

## Project structure
```
src/download.py        # fetches the UCI zip into data/raw/ (not committed)
src/clean.py           # dedupes, filters non-product lines, writes data/interim/*.parquet (not committed)
src/analysis.py        # DuckDB SQL KPIs, RFM, k-means, cohorts, CLV, charts, key_findings.json
src/clv.py             # BG/NBD + Gamma-Gamma implementation
sql/*.sql              # SQL used by analysis.py
app/streamlit_app.py   # dashboard: segments, cohort heatmap, KPIs, customer lookup
charts/                # PNG outputs
data/processed/        # small CSVs + key_findings.json used by the dashboard
```

## How to run
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./run_pipeline.sh                      # download (45 MB), clean (~30 s), analyse (~10 s)
streamlit run app/streamlit_app.py     # dashboard at http://localhost:8501
```

## Limitations
- The retailer sells a lot to wholesalers, so a few very large accounts dominate the monetary figures
  (for example, three Irish customers generate £0.59m).
- In BG/NBD, customers who have bought only once get P(alive) = 1, so one-off customers in older segments look more
  "alive" than they really are. Use their CLV as a low baseline.
- RFM quintiles are relative to this customer base and snapshot date. Segment sizes would move with a different cut-off.
- CLV is a revenue figure (quantity x unit price), before cost of goods and not net of later cancellations, so it is not profit.
