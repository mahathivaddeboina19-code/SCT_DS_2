import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv(r"C:\\Users\\MAHATHI\\Downloads\\tested (1).csv")
print(df.columns.tolist())

print("FIRST 5 ROWS")
print(df.head())

print("SHAPE")
print(df.shape)

print("COLUMNS")
print(df.columns)

print("DATA INFO")
df.info()

print("MISSING VALUES")
print(df.isnull().sum())

print("STATISTICAL SUMMARY")
print(df.describe())

# Data Cleaning

# Fill missing Age with median
df["Age"] = df["Age"].fillna(df["Age"].median())

# Fill missing Embarked with mode
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Fill missing Fare with median (if any)
df["Fare"] = df["Fare"].fillna(df["Fare"].median())

# Cabin has too many missing values, so remove it
df.drop(columns=["Cabin"], inplace=True)

print("AFTER CLEANING")
print(df.isnull().sum())

# Exploratory Data Analysis
# Age Distribution
plt.figure(figsize=(7,5))
sns.histplot(df["Age"], bins=30, kde=True)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

# Fare Distribution
plt.figure(figsize=(7,5))
sns.histplot(df["Fare"], bins=30, kde=True)
plt.title("Fare Distribution")
plt.xlabel("Fare")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

# Survival Count
plt.figure(figsize=(6,4))
sns.countplot(x="Survived", data=df)
plt.title("Survival Count")
plt.tight_layout()
plt.show()

# Gender Distribution
plt.figure(figsize=(6,4))
sns.countplot(x="Sex", data=df)
plt.title("Gender Distribution")
plt.tight_layout()
plt.show()

# Passenger Class Distribution
plt.figure(figsize=(6,4))
sns.countplot(x="Pclass", data=df)
plt.title("Passenger Class Distribution")
plt.tight_layout()
plt.show()

# Survival by Gender
plt.figure(figsize=(6,4))
sns.countplot(x="Sex", hue="Survived", data=df)
plt.title("Survival by Gender")
plt.tight_layout()
plt.show()

# Survival by Passenger Class
plt.figure(figsize=(6,4))
sns.countplot(x="Pclass", hue="Survived", data=df)
plt.title("Survival by Passenger Class")
plt.tight_layout()
plt.show()

# Age vs Fare
plt.figure(figsize=(7,5))
sns.scatterplot(x="Age", y="Fare", hue="Survived", data=df)
plt.title("Age vs Fare")
plt.tight_layout()
plt.show()

# Correlation Heatmap
numeric_df = df.select_dtypes(include=["number"])
plt.figure(figsize=(8,6))
sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()

print("EDA COMPLETED SUCCESSFULLY!")
