-- Recency / Frequency / Monetary per customer, measured at a snapshot one day after the last invoice
WITH snap AS (SELECT MAX(invoice_date) + INTERVAL 1 DAY AS snapshot FROM tx)
SELECT customer_id,
       ARG_MAX(country, invoice_date)                              AS country,  -- most recent country
       DATE_DIFF('day', MAX(invoice_date), (SELECT snapshot FROM snap)) AS recency_days,
       COUNT(DISTINCT invoice)                                     AS frequency,
       SUM(revenue)                                                AS monetary,
       SUM(quantity)                                               AS units,
       COUNT(DISTINCT stock_code)                                  AS distinct_products,
       MIN(invoice_date)                                           AS first_purchase,
       MAX(invoice_date)                                           AS last_purchase,
       DATE_DIFF('day', MIN(invoice_date), MAX(invoice_date))      AS tenure_days
FROM tx GROUP BY customer_id
ORDER BY customer_id;  -- fixed order so rank-based scores are reproducible
