import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)
import pickle

# 🔹 1. Daten laden
file_path = "C:\\Users\\User\\Desktop\\4_Machine_Learning\\01_Data\\Merged Data\\sales_matched_limited_by_results.xlsx"
df = pd.read_excel(file_path)
df.columns = df.columns.str.strip()

# Unnötige Spalten löschen
df = df.drop(columns=[
    "fb_Views",
    "fb_shop_clicks",
    "fb_Campaign name",
    "fb_Campaign Delivery"
])

# Status vereinheitlichen
df["Status_from_shipping"] = df["Status_from_shipping"].str.lower().str.strip()
df["Status_from_orders"] = df["Status_from_orders"].str.lower().str.strip()

# Versandstatus interpretieren
shipping_status_to_confirm = [
    "processed", "return", "shipped", "paid",
    "prepared", "reprogrammer", "to prepare"
]
condition = (
    df["Status_from_shipping"].isin(shipping_status_to_confirm) &
    (
        df["Status_from_orders"].isna() |
        (df["Status_from_orders"] == "")
    )
)
df.loc[condition, "Status_from_orders"] = "confirmed"

def label_shipping(x):
    if x in ["return", "rembourser"]:
        return 0
    elif x in ["paid", "processed"]:
        return 1
    else:
        return pd.NA

df["label"] = df["Status_from_shipping"].apply(label_shipping)
df_model = df[df["label"].notna()].copy()

# Zahlenspalten bereinigen
for col in [
    "fb_Amount spent (EUR)",
    "fb_CPC (all) (EUR)",
    "fb_CPC (cost per link click) (EUR)"
]:
    df_model[col] = pd.to_numeric(df_model[col], errors="coerce")
    df_model[col] = df_model[col].replace(0, np.nan)

imputer = SimpleImputer(strategy="median")
df_model["fb_CPC (all) (EUR)"] = imputer.fit_transform(df_model[["fb_CPC (all) (EUR)"]])
df_model["fb_CPC (cost per link click) (EUR)"] = imputer.fit_transform(df_model[["fb_CPC (cost per link click) (EUR)"]])

# Log-Transformation
log_cols = [
    "fb_Impressions",
    "fb_Reach",
    "fb_Clicks (all)",
    "fb_Link clicks",
    "fb_Amount spent (EUR)",
    "fb_CPM (cost per 1,000 impressions) (EUR)",
    "fb_CPC (all) (EUR)",
    "fb_CPC (cost per link click) (EUR)"
]

for col in log_cols:
    df_model[col] = pd.to_numeric(df_model[col], errors="coerce")
    df_model[col] = np.log1p(df_model[col])

# Datumsdifferenz
today = pd.Timestamp.today()
df_model["days_since_order"] = (today - df_model["Order date"]).dt.days

# Feature Engineering
df_model["Spend_efficiency"] = df_model["fb_Amount spent (EUR)"] / df_model["fb_Link clicks"].replace(0, np.nan)
df_model["Engagement_score"] = (df_model["fb_Link clicks"] + df_model["fb_Clicks (all)"]) / df_model["fb_Impressions"].replace(0, np.nan)
df_model["CTR_diff"] = df_model["fb_CTR (all)"] - df_model["fb_CTR (link click-through rate)"]
df_model["Results_per_click"] = df_model["fb_Results"] / df_model["fb_Link clicks"].replace(0, np.nan)
df_model["Results_per_impression"] = df_model["fb_Results"] / df_model["fb_Impressions"].replace(0, np.nan)

df_model.fillna(0, inplace=True)

# Fehlende Werte auffüllen und Datentypen optimieren
df_model = df_model.fillna(0)
df_model = df_model.infer_objects(copy=False)

# Produktname encoden
le = LabelEncoder()
df_model["Produkt_name_encoded"] = le.fit_transform(df_model["Produkt_name"].astype(str))

# OneHotEncoding
df_model_encoded = pd.get_dummies(
    df_model,
    columns=["Country", "Kategorie", "fb_Gender", "fb_Age"],
    drop_first=True
)

# Featureliste
base_features = [
    'Total charge (EURO)', 'Total quantity', 'fb_Results',
    'fb_Reach', 'fb_Frequency', 'fb_Impressions', 'fb_Link clicks',
    'fb_CTR (link click-through rate)', 'fb_Clicks (all)', 'fb_CTR (all)',
    'fb_Amount spent (EUR)', 'fb_CPC (all) (EUR)',
    'fb_CPM (cost per 1,000 impressions) (EUR)', 'fb_CPC (cost per link click) (EUR)',
    'fb_Cost per results (EUR)', 'days_since_order',
    'Spend_efficiency', 'Engagement_score', 'CTR_diff',
    'Results_per_click', 'Results_per_impression',
    'Produkt_name_encoded'
]
dummy_cols = [c for c in df_model_encoded.columns if c.startswith("Country_") or c.startswith("Kategorie_") or c.startswith("fb_Gender_") or c.startswith("fb_Age_")]
selected_features = base_features + dummy_cols

X = df_model_encoded[selected_features]
y = df_model_encoded["label"].astype(int)

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.3, random_state=42
)

# Modell mit stärkerer Gewichtung auf Retouren
rf_weighted = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    class_weight={0:2, 1:1},
    random_state=42
)
rf_weighted.fit(X_train, y_train)

# Vorhersage
y_proba = rf_weighted.predict_proba(X_test)[:,1]
y_pred = (y_proba >= 0.5).astype(int) 

# Ergebnis
print("\n🔹 MODELL mit class_weight={0:2,1:1}")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
recall_retouren = recall_score(y_test, y_pred, pos_label=0)
print(f"\nRecall (Retouren): {recall_retouren:.2f}")


with open(
    r"C:\Users\User\Desktop\4_Machine_Learning\05_Streamlit_App\random_forest_model_retouren.pkl",
    "wb"
) as f:
    pickle.dump(rf_weighted, f)

print("\n✅ Modell gespeichert in '05_Streamlit_App' als 'random_forest_model_retouren.pkl'")


