import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os


# ============================================================
# CREATE OUTPUT FOLDER
# ============================================================

os.makedirs("output", exist_ok=True)


# ============================================================
# LOAD DATASET
# ============================================================

print("=" * 70)
print("RETAIL SALES ANALYSIS DASHBOARD")
print("=" * 70)

df = pd.read_csv("retail_sales.csv")


# ============================================================
# BASIC DATA INFORMATION
# ============================================================

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
df.info()


# ============================================================
# MISSING VALUES
# ============================================================

print("\n" + "=" * 70)
print("MISSING VALUES")
print("=" * 70)

print(df.isnull().sum())

print("\nTotal Missing Values:")
print(df.isnull().sum().sum())


# ============================================================
# DUPLICATES
# ============================================================

print("\n" + "=" * 70)
print("DUPLICATE ROWS")
print("=" * 70)

print(
    "Duplicates before:",
    df.duplicated().sum()
)

df = df.drop_duplicates()

print(
    "Duplicates after:",
    df.duplicated().sum()
)


# ============================================================
# DATA TYPES
# ============================================================

print("\nData Types:")
print(df.dtypes)


# ============================================================
# DATE COLUMN
# ============================================================

# Change this if your dataset uses another date column name.

if "Date" in df.columns:

    df["Date"] = pd.to_datetime(
        df["Date"],
        errors="coerce"
    )

    df["Month"] = df["Date"].dt.to_period(
        "M"
    ).astype(str)

elif "Order Date" in df.columns:

    df["Order Date"] = pd.to_datetime(
        df["Order Date"],
        errors="coerce"
    )

    df["Month"] = df["Order Date"].dt.to_period(
        "M"
    ).astype(str)


# ============================================================
# IDENTIFY SALES COLUMN
# ============================================================

sales_column = None

possible_sales_columns = [
    "Sales",
    "sales",
    "Revenue",
    "revenue",
    "Amount",
    "Amount ($)",
    "Total Sales",
    "Total_Sales"
]

for column in possible_sales_columns:

    if column in df.columns:

        sales_column = column
        break


if sales_column is None:

    print(
        "\nSales column was not automatically found."
    )

    print(
        "Available columns:",
        df.columns.tolist()
    )

    raise ValueError(
        "Please set sales_column to the correct column name."
    )


print(
    "\nSales Column:",
    sales_column
)


# ============================================================
# NUMERICAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("SALES STATISTICS")
print("=" * 70)

print(
    "\nMean Sales:",
    df[sales_column].mean()
)

print(
    "Median Sales:",
    df[sales_column].median()
)

print(
    "Minimum Sales:",
    df[sales_column].min()
)

print(
    "Maximum Sales:",
    df[sales_column].max()
)

print(
    "Standard Deviation:",
    df[sales_column].std()
)


# ============================================================
# TOTAL SALES
# ============================================================

total_sales = df[sales_column].sum()

print(
    "\nTotal Sales:",
    total_sales
)


# ============================================================
# CATEGORY ANALYSIS
# ============================================================

category_column = None

possible_category_columns = [
    "Category",
    "category",
    "Product Category",
    "Product_Category",
    "Department"
]

for column in possible_category_columns:

    if column in df.columns:

        category_column = column
        break


if category_column is not None:

    category_sales = (
        df.groupby(category_column)[sales_column]
        .sum()
        .sort_values(ascending=False)
    )

    print("\nSales by Category:")
    print(category_sales)

else:

    category_sales = None

    print(
        "\nCategory column not found."
    )


# ============================================================
# REGION ANALYSIS
# ============================================================

region_column = None

possible_region_columns = [
    "Region",
    "region",
    "State",
    "state",
    "City",
    "city"
]

for column in possible_region_columns:

    if column in df.columns:

        region_column = column
        break


if region_column is not None:

    region_sales = (
        df.groupby(region_column)[sales_column]
        .sum()
        .sort_values(ascending=False)
    )

    print("\nSales by Region:")
    print(region_sales)

else:

    region_sales = None

    print(
        "\nRegion column not found."
    )


# ============================================================
# PRODUCT ANALYSIS
# ============================================================

product_column = None

possible_product_columns = [
    "Product",
    "product",
    "Product Name",
    "Product_Name",
    "Item",
    "Item Name"
]

for column in possible_product_columns:

    if column in df.columns:

        product_column = column
        break


if product_column is not None:

    product_sales = (
        df.groupby(product_column)[sales_column]
        .sum()
        .sort_values(ascending=False)
        .head(10)
    )

    print("\nTop 10 Products:")
    print(product_sales)

else:

    product_sales = None

    print(
        "\nProduct column not found."
    )


# ============================================================
# MONTHLY SALES
# ============================================================

if "Month" in df.columns:

    monthly_sales = (
        df.groupby("Month")[sales_column]
        .sum()
    )

    print("\nMonthly Sales:")
    print(monthly_sales)

else:

    monthly_sales = None


# ============================================================
# GRAPH 1 - MONTHLY SALES
# ============================================================

if monthly_sales is not None:

    print("\nCreating Monthly Sales Chart...")

    plt.figure(figsize=(10, 5))

    monthly_sales.plot(
        marker="o"
    )

    plt.title(
        "Monthly Sales Trend"
    )

    plt.xlabel("Month")
    plt.ylabel("Sales")

    plt.xticks(rotation=45)

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        "output/monthly_sales.png"
    )

    plt.close()


# ============================================================
# GRAPH 2 - CATEGORY SALES
# ============================================================

if category_sales is not None:

    print("Creating Category Sales Chart...")

    plt.figure(figsize=(8, 5))

    category_sales.plot(
        kind="bar"
    )

    plt.title(
        "Sales by Category"
    )

    plt.xlabel("Category")
    plt.ylabel("Sales")

    plt.xticks(rotation=45)

    plt.tight_layout()

    plt.savefig(
        "output/category_sales.png"
    )

    plt.close()


# ============================================================
# GRAPH 3 - TOP PRODUCTS
# ============================================================

if product_sales is not None:

    print("Creating Top Products Chart...")

    plt.figure(figsize=(10, 6))

    product_sales.sort_values().plot(
        kind="barh"
    )

    plt.title(
        "Top 10 Products by Sales"
    )

    plt.xlabel("Sales")
    plt.ylabel("Product")

    plt.tight_layout()

    plt.savefig(
        "output/top_products.png"
    )

    plt.close()


# ============================================================
# GRAPH 4 - REGION SALES
# ============================================================

if region_sales is not None:

    print("Creating Region Sales Chart...")

    plt.figure(figsize=(8, 5))

    region_sales.plot(
        kind="bar"
    )

    plt.title(
        "Sales by Region"
    )

    plt.xlabel("Region")
    plt.ylabel("Sales")

    plt.xticks(rotation=45)

    plt.tight_layout()

    plt.savefig(
        "output/sales_by_region.png"
    )

    plt.close()


# ============================================================
# PROFIT ANALYSIS
# ============================================================

profit_column = None

possible_profit_columns = [
    "Profit",
    "profit",
    "Total Profit",
    "Total_Profit"
]

for column in possible_profit_columns:

    if column in df.columns:

        profit_column = column
        break


if profit_column is not None:

    print("\nTotal Profit:")

    print(
        df[profit_column].sum()
    )

    plt.figure(figsize=(8, 5))

    plt.scatter(
        df[sales_column],
        df[profit_column],
        alpha=0.6
    )

    plt.title(
        "Sales vs Profit"
    )

    plt.xlabel("Sales")
    plt.ylabel("Profit")

    plt.tight_layout()

    plt.savefig(
        "output/sales_profit.png"
    )

    plt.close()


# ============================================================
# CORRELATION
# ============================================================

numeric_df = df.select_dtypes(
    include=np.number
)

if len(numeric_df.columns) > 1:

    print(
        "\nCorrelation Matrix:"
    )

    print(
        numeric_df.corr()
    )


# ============================================================
# DASHBOARD
# ============================================================

print("\nCreating Dashboard...")

fig, axes = plt.subplots(
    2,
    2,
    figsize=(15, 10)
)


# Monthly sales

if monthly_sales is not None:

    axes[0, 0].plot(
        monthly_sales.index,
        monthly_sales.values,
        marker="o"
    )

    axes[0, 0].set_title(
        "Monthly Sales"
    )

    axes[0, 0].tick_params(
        axis="x",
        rotation=45
    )

else:

    axes[0, 0].text(
        0.5,
        0.5,
        "Monthly data unavailable",
        ha="center"
    )


# Category sales

if category_sales is not None:

    category_sales.plot(
        kind="bar",
        ax=axes[0, 1]
    )

    axes[0, 1].set_title(
        "Sales by Category"
    )

    axes[0, 1].tick_params(
        axis="x",
        rotation=45
    )

else:

    axes[0, 1].text(
        0.5,
        0.5,
        "Category data unavailable",
        ha="center"
    )


# Top products

if product_sales is not None:

    product_sales.sort_values().plot(
        kind="barh",
        ax=axes[1, 0]
    )

    axes[1, 0].set_title(
        "Top 10 Products"
    )

else:

    axes[1, 0].text(
        0.5,
        0.5,
        "Product data unavailable",
        ha="center"
    )


# Region

if region_sales is not None:

    region_sales.plot(
        kind="bar",
        ax=axes[1, 1]
    )

    axes[1, 1].set_title(
        "Sales by Region"
    )

    axes[1, 1].tick_params(
        axis="x",
        rotation=45
    )

else:

    axes[1, 1].text(
        0.5,
        0.5,
        "Region data unavailable",
        ha="center"
    )


fig.suptitle(
    "RETAIL SALES ANALYSIS DASHBOARD",
    fontsize=18
)

plt.tight_layout()

plt.savefig(
    "output/dashboard.png",
    dpi=150
)

plt.close()


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("RETAIL SALES ANALYSIS SUMMARY")
print("=" * 70)

print(
    "\nTotal Sales:",
    total_sales
)

print(
    "Average Sales:",
    round(
        df[sales_column].mean(),
        2
    )
)

if category_sales is not None:

    print(
        "Best Category:",
        category_sales.idxmax()
    )

if product_sales is not None:

    print(
        "Top Product:",
        product_sales.idxmax()
    )

if region_sales is not None:

    print(
        "Best Region:",
        region_sales.idxmax()
    )

print("\nGraphs saved in output folder.")

print("\nProgram completed successfully.")