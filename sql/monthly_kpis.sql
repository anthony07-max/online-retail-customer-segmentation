-- Monthly trading KPIs for identified customers
WITH firsts AS (SELECT customer_id, MIN(DATE_TRUNC('month', invoice_date)) AS first_month FROM tx GROUP BY customer_id)
SELECT DATE_TRUNC('month', t.invoice_date)                       AS month,
       SUM(t.revenue)                                            AS revenue,
       COUNT(DISTINCT t.invoice)                                 AS orders,
       COUNT(DISTINCT t.customer_id)                             AS active_customers,
       COUNT(DISTINCT CASE WHEN DATE_TRUNC('month', t.invoice_date) = f.first_month THEN t.customer_id END) AS new_customers,
       SUM(t.revenue) / COUNT(DISTINCT t.invoice)                AS avg_order_value
FROM tx t JOIN firsts f USING (customer_id)
GROUP BY 1 ORDER BY 1;
