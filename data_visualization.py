import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set global aesthetic style
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({'font.sans-serif': 'DejaVu Sans', 'font.size': 11})

# 1. Generate Synthetic Dataset
np.random.seed(42)
n_samples = 500

dates = pd.date_range(start="2025-01-01", periods=n_samples, freq="D")
categories = np.random.choice(["Electronics", "Clothing", "Home & Kitchen", "Books"], size=n_samples, p=[0.3, 0.3, 0.25, 0.15])
regions = np.random.choice(["North", "South", "East", "West"], size=n_samples)
sales = np.random.gamma(shape=3.0, scale=100.0, size=n_samples).round(2)
discounts = np.random.choice([0.0, 0.05, 0.10, 0.15, 0.20], size=n_samples)
profit = (sales * (1 - discounts) * np.random.uniform(0.15, 0.40, size=n_samples)).round(2)
customer_rating = np.random.choice([1, 2, 3, 4, 5], size=n_samples, p=[0.05, 0.1, 0.2, 0.4, 0.25])

df = pd.DataFrame({
    "Date": dates,
    "Category": categories,
    "Region": regions,
    "Sales": sales,
    "Discount": discounts,
    "Profit": profit,
    "Rating": customer_rating
})

# 2. Create Visualization Dashboard (2x2 Grid)
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle("E-Commerce Performance Dashboard (Data Visualization)", fontsize=18, fontweight="bold", y=0.98)

# Chart 1: Sales Trend Over Time (Line Plot)
df_monthly = df.set_index("Date").resample("ME")["Sales"].sum().reset_index()
sns.lineplot(data=df_monthly, x="Date", y="Sales", ax=axes[0, 0], marker="o", color="#2b5c8f", linewidth=2.5)
axes[0, 0].set_title("1. Monthly Revenue Trend", fontsize=14, fontweight="bold", pad=10)
axes[0, 0].set_xlabel("Date")
axes[0, 0].set_ylabel("Total Revenue ($)")
axes[0, 0].tick_params(axis='x', rotation=30)

# Chart 2: Total Sales & Profit by Category (Bar Chart)
cat_summary = df.groupby("Category")[["Sales", "Profit"]].sum().reset_index().melt(id_vars="Category")
sns.barplot(data=cat_summary, x="Category", y="value", hue="variable", ax=axes[0, 1], palette=["#4c72b0", "#55a868"])
axes[0, 1].set_title("2. Revenue vs Profit by Product Category", fontsize=14, fontweight="bold", pad=10)
axes[0, 1].set_xlabel("Product Category")
axes[0, 1].set_ylabel("Amount ($)")
axes[0, 1].legend(title="Metric")

# Chart 3: Discount vs Profitability Relationship (Scatter Plot)
sns.scatterplot(data=df, x="Sales", y="Profit", hue="Discount", palette="viridis", size="Discount", sizes=(20, 150), ax=axes[1, 0], alpha=0.8)
axes[1, 0].set_title("3. Profitability vs Sales Volume (by Discount Tier)", fontsize=14, fontweight="bold", pad=10)
axes[1, 0].set_xlabel("Sales Amount ($)")
axes[1, 0].set_ylabel("Profit ($)")

# Chart 4: Customer Satisfaction Distribution by Region (Box Plot)
sns.boxplot(data=df, x="Region", y="Rating", ax=axes[1, 1], palette="Set2")
axes[1, 1].set_title("4. Customer Satisfaction Distribution across Regions", fontsize=14, fontweight="bold", pad=10)
axes[1, 1].set_xlabel("Region")
axes[1, 1].set_ylabel("Customer Rating (1-5)")

# Adjust Layout & Export
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig("task3_dashboard_output.png", dpi=300)
plt.show()