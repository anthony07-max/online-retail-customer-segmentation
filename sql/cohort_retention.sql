-- Monthly acquisition cohorts: share of each cohort active N months after first purchase
WITH cm AS (
    SELECT customer_id, DATE_TRUNC('month', invoice_date) AS month FROM tx GROUP BY 1, 2
), firsts AS (
    SELECT customer_id, MIN(month) AS cohort FROM cm GROUP BY 1
), activity AS (
    SELECT f.cohort, DATE_DIFF('month', f.cohort, cm.month) AS months_since, COUNT(DISTINCT cm.customer_id) AS active
    FROM cm JOIN firsts f USING (customer_id) GROUP BY 1, 2
)
SELECT a.cohort, a.months_since, a.active, s.active AS cohort_size, a.active / s.active AS retention
FROM activity a JOIN activity s ON s.cohort = a.cohort AND s.months_since = 0
ORDER BY 1, 2;
