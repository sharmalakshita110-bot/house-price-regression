import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# ------------------------------
# Page Config
# ------------------------------
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

# ------------------------------
# Custom Styling
# ------------------------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(to right, #e0f2fe, #f8fafc);
}

.main-title {
    font-size: 45px;
    font-weight: bold;
    color: #1e3a8a;
    text-align: center;
}

.sub-title {
    font-size: 20px;
    text-align: center;
    color: #334155;
}

.stButton>button {
    background-color: #16a34a;
    color: white;
    font-size: 18px;
    border-radius: 10px;
    height: 3em;
    width: 100%;
}

.stButton>button:hover {
    background-color: #15803d;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# ------------------------------
# Title
# ------------------------------
st.markdown('<p class="main-title">🏠 House Price Prediction</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">Linear Regression Model Deployment</p>', unsafe_allow_html=True)
st.markdown("---")

# ------------------------------
# Load Dataset
# ------------------------------
df = pd.read_csv("train.csv")

df = df[['GrLivArea', 'BedroomAbvGr', 'FullBath', 'SalePrice']].dropna()

X = df[['GrLivArea', 'BedroomAbvGr', 'FullBath']]
y = df['SalePrice']

# ------------------------------
# Train Model
# ------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
r2 = r2_score(y_test, y_pred)

# ------------------------------
# Sidebar
# ------------------------------
st.sidebar.header("📊 Model Information")
st.sidebar.write("Algorithm: Linear Regression")
st.sidebar.write("Features Used:")
st.sidebar.write("- Living Area")
st.sidebar.write("- Bedrooms")
st.sidebar.write("- Bathrooms")
st.sidebar.metric("R² Score", round(r2, 3))

# ------------------------------
# Input Section
# ------------------------------
st.markdown("## 🔢 Enter House Details")

col1, col2 = st.columns(2)

with col1:
    area = st.number_input("Living Area (sq ft)", min_value=300, max_value=6000, value=1500, step=100)
    bedrooms = st.number_input("Number of Bedrooms", min_value=1, max_value=10, value=3)

with col2:
    bathrooms = st.number_input("Number of Bathrooms", min_value=1, max_value=5, value=2)

# ------------------------------
# Currency Selector
# ------------------------------
currency = st.selectbox("Select Currency", ["USD ($)", "INR (₹)"])

# ------------------------------
# Prediction
# ------------------------------
if st.button("💰 Predict House Price"):

    input_data = np.array([[area, bedrooms, bathrooms]])
    prediction = model.predict(input_data)[0]

    if currency == "INR (₹)":
        prediction = prediction * 83
        st.success(f"🏷️ Estimated House Price: ₹ {round(prediction,2)}")
    else:
        st.success(f"🏷️ Estimated House Price: $ {round(prediction,2)}")

# ------------------------------
# Optional Graph Section
# ------------------------------
if st.checkbox("📈 Show Price vs Living Area Graph"):

    st.markdown("### Sale Price vs Living Area")

    fig, ax = plt.subplots(figsize=(8,5))

    ax.scatter(df['GrLivArea'], df['SalePrice'], alpha=0.5)

    # Regression Line
    x_vals = np.linspace(df['GrLivArea'].min(), df['GrLivArea'].max(), 100)
    y_vals = model.coef_[0] * x_vals + model.intercept_

    ax.plot(x_vals, y_vals, color='red', linewidth=2)

    ax.set_xlabel("Living Area (sq ft)")
    ax.set_ylabel("Sale Price")
    ax.set_title("Regression Line Fit")

    st.pyplot(fig)
