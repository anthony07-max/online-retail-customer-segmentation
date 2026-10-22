-- Cancellation (returns) rate by month: cancelled value as a share of gross sales value
SELECT DATE_TRUNC('month', invoice_date) AS month,
       -SUM(CASE WHEN is_cancel THEN revenue ELSE 0 END)                         AS cancelled_value,
       SUM(CASE WHEN NOT is_cancel AND quantity > 0 THEN revenue ELSE 0 END)      AS gross_sales,
       -SUM(CASE WHEN is_cancel THEN revenue ELSE 0 END)
         / SUM(CASE WHEN NOT is_cancel AND quantity > 0 THEN revenue ELSE 0 END)  AS cancel_rate
FROM tx_all WHERE customer_id IS NOT NULL GROUP BY 1 ORDER BY 1;
