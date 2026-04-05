import os
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

print("Starting program...")

# Create processed folder
os.makedirs("../data/processed", exist_ok=True)

# Load data
print("Loading dataset...")
df = pd.read_excel("../data/original/Online Retail.xlsx")

# Keep needed columns
df = df[['InvoiceNo', 'Description', 'Quantity']]

# Cleaning
print("Cleaning data...")
df = df.dropna(subset=['Description'])
df = df[~df['InvoiceNo'].astype(str).str.contains('C')]
df = df[df['Quantity'] > 0]
df['Description'] = df['Description'].str.strip()

# Save cleaned data
df.to_csv("../data/processed/cleaned_transactions.csv", index=False)

# Keep only top 100 most common products
print("Selecting top 100 products...")
top_products = df['Description'].value_counts().head(100).index
df = df[df['Description'].isin(top_products)]

# Create basket matrix
print("Creating basket matrix...")
basket = (
    df.groupby(['InvoiceNo', 'Description'])['Quantity']
    .sum()
    .unstack()
    .fillna(0)
)

basket = basket > 0

basket.to_csv("../data/processed/basket_matrix.csv")

print("Basket matrix shape:", basket.shape)

# Run Apriori
print("Running Apriori algorithm...")
frequent_items = apriori(
    basket,
    min_support=0.01,
    use_colnames=True
)

print("Frequent itemsets found:", len(frequent_items))

# Generate rules
print("Generating association rules...")
rules = association_rules(
    frequent_items,
    metric="lift",
    min_threshold=1
)

# Sort rules
rules = rules.sort_values(by="lift", ascending=False)

# Make readable
rules['antecedents'] = rules['antecedents'].apply(lambda x: ', '.join(list(x)))
rules['consequents'] = rules['consequents'].apply(lambda x: ', '.join(list(x)))

# Keep important columns
rules = rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']]

# Save
rules.to_csv("../data/processed/association_rules.csv", index=False)

print("\nTop 10 Rules:\n")
print(rules.head(10))

print("\nSaved files:")
print("- cleaned_transactions.csv")
print("- basket_matrix.csv")
print("- association_rules.csv")