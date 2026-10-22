-- Revenue and customers by country
SELECT country, COUNT(DISTINCT customer_id) AS customers, COUNT(DISTINCT invoice) AS orders,
       SUM(revenue) AS revenue, SUM(revenue) / COUNT(DISTINCT customer_id) AS revenue_per_customer
FROM tx GROUP BY country ORDER BY revenue DESC;
