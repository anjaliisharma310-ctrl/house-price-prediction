import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# Page settings
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="centered"
)

# Load dataset
data = pd.read_csv("kc_house_data. csv.csv")

# Features and target
X = data[['bedrooms', 'bathrooms', 'sqft_living', 'floors']]
y = data['price']

# Train model
model = LinearRegression()
model.fit(X, y)

# Title
st.markdown(
    "<h1 style='text-align:center; color:#4CAF50;'>🏠 House Price Prediction System</h1>",
    unsafe_allow_html=True
)

st.write("## Enter House Details")

# User Inputs
bedrooms = st.slider("🛏 Bedrooms", 1, 10, 3)

bathrooms = st.slider(
    "🛁 Bathrooms",
    min_value=1.0,
    max_value=10.0,
    value=2.0,
    step=0.5
)

sqft = st.slider(
    "📏 Sqft Living Area",
    500,
    10000,
    1500
)

floors = st.slider(
    "🏢 Floors",
    1,
    5,
    1
)

# Prediction
if st.button("🔍 Predict House Price"):

    prediction = model.predict(
        [[bedrooms, bathrooms, sqft, floors]]
    )

    predicted_price = prediction[0]

    # Show result
    st.success(
        f"💰 Estimated House Price: ${predicted_price:,.2f}"
    )

    st.write("---")

    # Better Graph
    fig, ax = plt.subplots(figsize=(7, 5))

    categories = [
        "Predicted Price"
    ]

    values = [
        predicted_price
    ]

    bars = ax.bar(
        categories,
        values,
        color="green"
    )

    # Value text on graph
    for bar in bars:
        yval = bar.get_height()

        ax.text(
            bar.get_x() + bar.get_width()/2,
            yval,
            f"${yval:,.0f}",
            ha='center',
            va='bottom',
            fontsize=12
        )

    ax.set_title(
        "🏠 Predicted House Price",
        fontsize=16
    )

    ax.set_ylabel(
        "Price in USD",
        fontsize=12
    )

    st.pyplot(fig)

    # Extra Information
    st.info(
        "Prediction generated using Linear Regression Machine Learning Model."
    )