# =====================================================
# USA HOUSING PRICE PREDICTION DASHBOARD
# =====================================================

# =========================
# IMPORT LIBRARIES
# =========================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# =========================
# PAGE CONFIG
# =========================

st.set_page_config(
    page_title="USA Housing AI Dashboard",
    page_icon="🏠",
    layout="wide"
)

# =========================
# CUSTOM CSS
# =========================

st.markdown(
    """
    <style>
    .main {
        background-color: #0E1117;
        color: white;
    }

    .stMetric {
        background-color: #1E1E1E;
        padding: 15px;
        border-radius: 12px;
        text-align: center;
    }

    h1, h2, h3 {
        color: #00BFFF;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# =========================
# TITLE
# =========================

st.title("🏠 USA Housing Price Prediction Dashboard")
st.markdown("### AI-Powered Real Estate Analytics System")

# =========================
# LOAD DATA
# =========================

@st.cache_data
def load_data():
    df = pd.read_csv("USA_Housing.csv")
    return df

df = load_data()

# =========================
# SIDEBAR
# =========================

st.sidebar.title("⚙️ Dashboard Menu")

menu = st.sidebar.radio(
    "Navigation",
    [
        "Dataset Overview",
        "Visualizations",
        "Train Model",
        "Predict House Price"
    ]
)

# =====================================================
# DATASET OVERVIEW
# =====================================================

if menu == "Dataset Overview":

    st.subheader("📊 Dataset Preview")

    st.dataframe(df.head())

    st.subheader("📌 Dataset Shape")

    col1, col2 = st.columns(2)

    col1.metric("Rows", df.shape[0])
    col2.metric("Columns", df.shape[1])

    st.subheader("📈 Statistical Summary")

    st.dataframe(df.describe())

    st.subheader("❌ Missing Values")

    st.dataframe(df.isnull().sum().to_frame(name='Missing Values'))

# =====================================================
# VISUALIZATIONS
# =====================================================

elif menu == "Visualizations":

    st.subheader("📊 Data Visualizations")

    numeric_df = df.drop(columns=['Address'])

    # Correlation Heatmap
    st.markdown("## 🔥 Correlation Matrix")

    corr = numeric_df.corr()

    fig, ax = plt.subplots(figsize=(10,6))

    cax = ax.matshow(corr)

    plt.xticks(range(len(corr.columns)), corr.columns, rotation=90)
    plt.yticks(range(len(corr.columns)), corr.columns)

    fig.colorbar(cax)

    st.pyplot(fig)

    # Price Distribution
    st.markdown("## 💰 Price Distribution")

    fig2, ax2 = plt.subplots(figsize=(8,5))

    ax2.hist(df['Price'], bins=30)

    ax2.set_xlabel("Price")
    ax2.set_ylabel("Frequency")

    st.pyplot(fig2)

    # Population vs Price
    st.markdown("## 🌍 Population vs Price")

    fig3, ax3 = plt.subplots(figsize=(8,5))

    ax3.scatter(df['Area Population'], df['Price'])

    ax3.set_xlabel("Area Population")
    ax3.set_ylabel("Price")

    st.pyplot(fig3)

# =====================================================
# MODEL TRAINING
# =====================================================

elif menu == "Train Model":

    st.subheader("🤖 Train Linear Regression Model")

    X = df.drop(['Price', 'Address'], axis=1)
    y = df['Price']

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.3,
        random_state=42
    )

    model = LinearRegression()

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)

    st.markdown("## 📌 Model Performance")

    col1, col2 = st.columns(2)
    col3, col4 = st.columns(2)

    col1.metric("MAE", f"{mae:,.2f}")
    col2.metric("MSE", f"{mse:,.2f}")
    col3.metric("RMSE", f"{rmse:,.2f}")
    col4.metric("R² Score", f"{r2:.4f}")

    st.markdown("## 📈 Actual vs Predicted")

    fig4, ax4 = plt.subplots(figsize=(8,6))

    ax4.scatter(y_test, predictions)

    ax4.set_xlabel("Actual Prices")
    ax4.set_ylabel("Predicted Prices")

    st.pyplot(fig4)

    st.markdown("## 🧠 Feature Importance")

    coefficients = pd.DataFrame({
        'Feature': X.columns,
        'Coefficient': model.coef_
    })

    st.dataframe(coefficients)

# =====================================================
# PREDICTION SYSTEM
# =====================================================

elif menu == "Predict House Price":

    st.subheader("🏡 Predict New House Price")

    X = df.drop(['Price', 'Address'], axis=1)
    y = df['Price']

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.3,
        random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    income = st.number_input(
        "Avg. Area Income",
        value=65000.0
    )

    age = st.number_input(
        "Avg. Area House Age",
        value=6.0
    )

    rooms = st.number_input(
        "Avg. Area Number of Rooms",
        value=7.0
    )

    bedrooms = st.number_input(
        "Avg. Area Number of Bedrooms",
        value=4.0
    )

    population = st.number_input(
        "Area Population",
        value=35000.0
    )

    if st.button("🚀 Predict Price"):

        input_data = np.array([[
            income,
            age,
            rooms,
            bedrooms,
            population
        ]])

        prediction = model.predict(input_data)

        st.success(
            f"🏠 Estimated House Price: ${prediction[0]:,.2f}"
        )

# =====================================================
# FOOTER
# =====================================================

st.markdown("---")
st.markdown(
    "### Developed by Ahmed Faried Almasry 🚀"
)