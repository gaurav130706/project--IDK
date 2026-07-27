import pandas as pd

# Load Dataset
df = pd.read_csv("laptop_prices.csv")
print("=" * 60)
print("DATASET LOADED SUCCESSFULLY")
print("=" * 60)

# First 5 Rows
print("\nFIRST 5 ROWS")
print(df.head())

# Last 5 Rows
print("\nLAST 5 ROWS")
print(df.tail())

# Dataset Shape
print("\nDATASET SHAPE")
print(df.shape)
print(f"\nRows    : {df.shape[0]}")
print(f"Columns : {df.shape[1]}")

# Column Names
print("\nCOLUMN NAMES")
print(df.columns.tolist())

# Dataset Information
print("\nDATASET INFO")
print("=" * 60)
df.info()

# Data Types
print("\nDATA TYPES")
print(df.dtypes)

# Statistical Summary
print("\nNUMERICAL SUMMARY")
print(df.describe())
print("\nCOMPLETE SUMMARY")
print(df.describe(include="all"))

# Missing Values
print("\nMISSING VALUES")
print(df.isnull().sum())
print("\nTOTAL MISSING VALUES")
print(df.isnull().sum().sum())


# Duplicate Rows
print("\nDUPLICATE ROWS")
print(df.duplicated().sum())

# Numerical Columns
print("\nNUMERICAL COLUMNS")
numerical_columns = df.select_dtypes(
    include=["int64", "float64"]
).columns
print(list(numerical_columns))


# Categorical Columns
print("\nCATEGORICAL COLUMNS")
categorical_columns = df.select_dtypes(
    include="object"
).columns
print(list(categorical_columns))

# Unique Values
print("\nUNIQUE VALUES IN EACH COLUMN")
for column in df.columns:
    print(f"{column} : {df[column].nunique()}")


# Value Counts
print("\nVALUE COUNTS OF CATEGORICAL COLUMNS")
for column in categorical_columns:
    print("\n" + "=" * 50)
    print(column)
    print("=" * 50)
    print(df[column].value_counts())


# Check Zero Values
print("\nZERO VALUES")
for column in numerical_columns:
    zero_count = (df[column] == 0).sum()
    print(f"{column} : {zero_count}")


# Sample Records
print("\nRANDOM 10 RECORDS")
print(df.sample(10, random_state=42))


# Memory Usage
print("\nMEMORY USAGE")
memory = df.memory_usage(deep=True).sum() / 1024**2
print(f"{memory:.2f} MB")

# Correlation
print("\nCORRELATION MATRIX")
numeric_df = df.select_dtypes(include=["int64", "float64"])
print(numeric_df.corr())

# Dataset Finished
print("\n" + "=" * 60)
print("DATA EXPLORATION COMPLETED SUCCESSFULLY")
print("=" * 60)