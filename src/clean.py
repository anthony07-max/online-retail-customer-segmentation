"""Clean UCI Online Retail II transactions (Dec 2009 to Dec 2011).

Output: data/interim/transactions.parquet (all cleaned lines, not committed) and
data/processed/data_quality.csv (row counts at each cleaning step, committed).
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, INTERIM, PROC = ROOT / "data" / "raw", ROOT / "data" / "interim", ROOT / "data" / "processed"
NON_PRODUCT = {"POST", "DOT", "M", "C2", "BANK CHARGES", "PADS", "D", "CRUK", "S", "B", "AMAZONFEE", "ADJUST", "ADJUST2", "TEST001", "TEST002"}


def main() -> None:
    INTERIM.mkdir(parents=True, exist_ok=True); PROC.mkdir(parents=True, exist_ok=True)
    sheets = pd.read_excel(RAW / "online_retail_II.xlsx", sheet_name=None, dtype={"Invoice": str, "StockCode": str})
    df = pd.concat(sheets.values(), ignore_index=True)
    df.columns = ["invoice", "stock_code", "description", "quantity", "invoice_date", "price", "customer_id", "country"]
    steps = [("raw rows (both sheets)", len(df))]
    df = df.drop_duplicates(); steps.append(("after removing exact duplicate lines", len(df)))
    df["is_cancel"] = df.invoice.str.startswith("C")
    df["stock_code"] = df.stock_code.str.strip().str.upper()
    df = df[~df.stock_code.isin(NON_PRODUCT)]; steps.append(("after removing postage/fees/manual adjustments", len(df)))
    df = df[df.price > 0]; steps.append(("after removing zero/negative price lines", len(df)))
    df["revenue"] = df.quantity * df.price
    df["customer_id"] = df.customer_id.astype("Int64")
    df.to_parquet(INTERIM / "transactions_all.parquet", index=False)
    sales = df[(~df.is_cancel) & (df.quantity > 0)]
    steps.append(("sales lines (no cancellations, quantity > 0)", len(sales)))
    cust = sales.dropna(subset=["customer_id"])
    steps.append(("sales lines with a customer ID", len(cust)))
    cust.to_parquet(INTERIM / "transactions.parquet", index=False)
    dq = pd.DataFrame(steps, columns=["step", "rows"])
    extra = pd.DataFrame([
        ("cancellation lines (kept for returns analysis)", int(df.is_cancel.sum())),
        ("unique customers", int(cust.customer_id.nunique())),
        ("unique invoices", int(cust.invoice.nunique())),
        ("share of sales revenue without customer ID (%)", round(100 * sales[sales.customer_id.isna()].revenue.sum() / sales.revenue.sum(), 1)),
    ], columns=["step", "rows"])
    dq = pd.concat([dq, extra]).rename(columns={"rows": "value"})
    dq["value"] = dq.value.map(lambda v: str(int(v)) if float(v).is_integer() else str(v))
    dq.to_csv(PROC / "data_quality.csv", index=False)
    print(dq.to_string(index=False))
    print("date range:", cust.invoice_date.min(), "to", cust.invoice_date.max())


if __name__ == "__main__":
    main()
