"""Recreate data/sales.csv (synthetic, fixed seed). Run: python data/generate_sales.py"""
import csv
import random
from datetime import date, timedelta
from pathlib import Path

PRODUCTS = {  # name: (category, unit price)
    "Laptop": ("Electronics", 55000), "Headphones": ("Electronics", 2500),
    "Monitor": ("Electronics", 12000), "Desk": ("Furniture", 8500),
    "Chair": ("Furniture", 4500), "Notebook": ("Stationery", 120),
    "Pen Set": ("Stationery", 250),
}
REGIONS = ["North", "South", "East", "West"]
FIELDS = ["Order_ID", "Date", "Product", "Category", "Region",
          "Quantity", "Unit_Price", "Revenue", "Cost", "Profit"]


def main() -> None:
    rng = random.Random(42)
    rows = []
    for i in range(295):
        product = rng.choice(list(PRODUCTS))
        category, price = PRODUCTS[product]
        quantity = rng.randint(1, 10)
        revenue = quantity * price
        cost = round(revenue * rng.uniform(0.6, 0.85), 2)
        rows.append({
            "Order_ID": f"ORD-{1001 + i}",
            "Date": (date(2026, 1, 1) + timedelta(days=rng.randrange(334))).isoformat(),
            "Product": product, "Category": category,
            "Region": rng.choices(REGIONS, weights=[25, 22, 20, 33])[0],
            "Quantity": quantity, "Unit_Price": price, "Revenue": revenue,
            "Cost": cost, "Profit": round(revenue - cost, 2),
        })
    for i in (10, 57, 133, 204):
        rows[i]["Region"] = ""
    for i in (25, 90, 171):
        rows[i]["Cost"] = rows[i]["Profit"] = ""
    rows += [dict(rows[i]) for i in (3, 44, 88, 150, 260)]  # 5 duplicates

    with open(Path(__file__).parent / "sales.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
