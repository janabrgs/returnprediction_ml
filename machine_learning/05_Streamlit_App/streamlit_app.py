import streamlit as st
import pandas as pd
import numpy as np
import pickle
from PIL import Image
import io
import plotly.express as px
from sklearn.preprocessing import LabelEncoder

# 🔹 Modernes Styling & Layout
st.set_page_config(
    page_title="Charment Rücksendeprognose",
    layout="wide"
)

# CSS für Optik
st.markdown(
    """
    <style>
    .stApp {
        background-color: #f5f6fa;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    .block-container {
        max-width: 1200px;
        padding: 2rem;
        background-color: white;
        border-radius: 12px;
        box-shadow: 0 0 20px rgba(0,0,0,0.05);
    }
    .stFileUploader, .stDownloadButton, .stButton {
        margin-left: auto;
        margin-right: auto;
        display: block;
    }
    h1, h3, p {
        text-align: center;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# 🔹 Logo
try:
    logo = Image.open("charment_logo.png")
    st.image(logo, width=120)
except Exception:
    st.warning("⚠️ Logo nicht gefunden – stelle sicher, dass 'charment_logo.png' vorhanden ist.")

# 🔹 Titel
st.markdown(
    """
    <h1>E-Commerce Dashboard – Rücksendungen vorhersagen</h1>

    """,
    unsafe_allow_html=True
)
st.markdown(
    """
    Lade eine Excel-Datei hoch, um Vorhersagen und Wahrscheinlichkeiten zu erhalten.
    """
)

# 🔹 Modell laden
with open("random_forest_model_retouren.pkl", "rb") as f:
    model = pickle.load(f)


# 🔹 Datei-Upload
uploaded_file = st.file_uploader(
    "Excel-Datei hochladen (.xlsx)",
    type=["xlsx"]
)

if uploaded_file:
    try:
        # Einlesen
        df = pd.read_excel(uploaded_file)
        df.columns = df.columns.str.strip()
        st.success(" Datei erfolgreich geladen!")

        # Feature Engineering Teil 1
        today = pd.Timestamp.today()
        df["days_since_order"] = (today - df["Order date"]).dt.days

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
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col] = np.log1p(df[col])

        # Feature Engineering Teil 2

        df["CTR_diff"] = df["fb_CTR (all)"] - df["fb_CTR (link click-through rate)"]
        df["Spend_efficiency"] = (
            df["fb_Amount spent (EUR)"] / df["fb_Link clicks"].replace(0, np.nan)
        )
        df["Engagement_score"] = (
            (df["fb_Link clicks"] + df["fb_Clicks (all)"]) /
            df["fb_Impressions"].replace(0, np.nan)
        )
        df["Results_per_click"] = df["fb_Results"] / df["fb_Link clicks"].replace(0, np.nan)
        df["Results_per_impression"] = df["fb_Results"] / df["fb_Impressions"].replace(0, np.nan)

        df[[
            "CTR_diff", "Spend_efficiency", "Engagement_score",
            "Results_per_click", "Results_per_impression"
        ]] = df[[
            "CTR_diff", "Spend_efficiency", "Engagement_score",
            "Results_per_click", "Results_per_impression"
        ]].fillna(0)

        # Label Encoding
        le = LabelEncoder()
        df["Produkt_name_encoded"] = le.fit_transform(df["Produkt_name"].astype(str))

        # OneHotEncoding
        df_encoded = pd.get_dummies(
            df,
            columns=["Country", "Kategorie", "fb_Gender", "fb_Age"],
            drop_first=True
        )

        # Features wie im Training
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
# Alle Dummy-Spalten ergänzen
        dummy_cols = [col for col in model.feature_names_in_ if col not in base_features]
        for col in dummy_cols:
            if col not in df_encoded.columns:
                df_encoded[col] = 0

        all_features = base_features + dummy_cols
        X = df_encoded[all_features]

        # Vorhersage
        y_pred = model.predict(X)
        y_proba = model.predict_proba(X)[:, 1]
        df["Vorhersage"] = y_pred
        df["Wahrscheinlichkeit (%)"] = (y_proba * 100).round(1)
        df["Ergebnis"] = df["Vorhersage"].map({1: "✅ Erfolgreich", 0: "🔁 Retoure"})

        # Ergebnisse-Download
        to_write = io.BytesIO()
        df.to_excel(
            to_write,
            index=False,
            engine='openpyxl'
        )
        st.download_button(
            label="⬇️ Ergebnisse als Excel herunterladen",
            data=to_write.getvalue(),
            file_name="charment_prediction.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

        # Gesamtauswertung
        total_orders = len(df)
        successful = (df["Vorhersage"] == 1).sum()
        returns = (df["Vorhersage"] == 0).sum()
        success_rate = successful / total_orders * 100
        return_rate = returns / total_orders * 100

        st.markdown(f"""
        ### Gesamtauswertung
        -  Erfolgreiche Bestellungen: **{successful}** ({success_rate:.1f}%)
        -  Retouren: **{returns}** ({return_rate:.1f}%)
        """)

        # Tabelle
        st.dataframe(
            df[[
                "Order ID", "Order date", "Produkt_name", "Kategorie", "Country",
                "Total charge (EURO)", "Ergebnis", "Wahrscheinlichkeit (%)"
            ]],
            use_container_width=True
        )

        # Farben
        color_success = "#D5F3E6"
        color_return = "#E0E6E3"


        # Diagramme
        fig1 = px.histogram(
            df,
            x="Ergebnis",
            color="Ergebnis",
            color_discrete_sequence=[color_success, color_return],
            title="Erfolgreiche Bestellungen vs. Retouren"
        )
        st.plotly_chart(fig1, use_container_width=True)

        if "Kategorie" in df.columns:
            category_counts = df.groupby("Kategorie")["Ergebnis"].value_counts().unstack(fill_value=0).reset_index()
            fig2 = px.bar(
                category_counts,
                x="Kategorie",
                y=["✅ Erfolgreich", "🔁 Retoure"],
                barmode="stack",
                color_discrete_sequence=[color_success, color_return],
                title="Ergebnisse nach Kategorie"
            )
            st.plotly_chart(fig2, use_container_width=True)

        top_products = (
            df[df["Ergebnis"] == "🔁 Retoure"]["Produkt_name"]
            .value_counts()
            .head(10)
            .reset_index()
        )
        top_products.columns = ["Produkt_name", "Anzahl"]
        fig3 = px.bar(
            top_products,
            y="Produkt_name",
            x="Anzahl",
            orientation="h",
            color_discrete_sequence=[color_return],
            title="Top 10 Produkte mit den meisten Retouren"
        )
        st.plotly_chart(fig3, use_container_width=True)

    except Exception as e:
        st.error(f"❌ Fehler beim Verarbeiten der Datei: {e}")