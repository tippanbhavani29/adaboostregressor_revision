import streamlit as st
import pandas as pd
import numpy as np
import pickle

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="Sales Prediction",
    page_icon="📈",
    layout="wide"
)

# ==========================================
# LOAD MODEL
# ==========================================

model = pickle.load(
    open(
        "models/adaboost_regressor.pkl",
        "rb"
    )
)

columns = pickle.load(
    open(
        "models/columns.pkl",
        "rb"
    )
)

# ==========================================
# TITLE
# ==========================================

st.title("📈 Sales Prediction Using AdaBoost Regressor")

st.markdown("""
Predict product sales based on advertising budget allocation.

### Advertising Channels
- TV Advertising
- Radio Advertising
- Newspaper Advertising
""")

st.write("---")



# ==========================================
# USER INPUT
# ==========================================

st.header("Enter Advertising Budget")

col1, col2, col3 = st.columns(3)

with col1:

    tv = st.number_input(
        "TV Advertising Budget",
        min_value=0.0,
        max_value=500.0,
        value=100.0
    )

with col2:

    radio = st.number_input(
        "Radio Advertising Budget",
        min_value=0.0,
        max_value=100.0,
        value=20.0
    )

with col3:

    newspaper = st.number_input(
        "Newspaper Advertising Budget",
        min_value=0.0,
        max_value=150.0,
        value=30.0
    )

# ==========================================
# FEATURE ENGINEERING
# ==========================================

total_ad_spend = (
    tv +
    radio +
    newspaper
)

tv_percentage = (
    tv /
    (total_ad_spend + 1)
)

radio_percentage = (
    radio /
    (total_ad_spend + 1)
)

newspaper_percentage = (
    newspaper /
    (total_ad_spend + 1)
)

# ==========================================
# INPUT DATAFRAME
# ==========================================

input_data = pd.DataFrame({

    "TV": [tv],

    "Radio": [radio],

    "Newspaper": [newspaper],

    "Total_Ad_Spend": [total_ad_spend],

    "TV_Percentage": [tv_percentage],

    "Radio_Percentage": [radio_percentage],

    "Newspaper_Percentage": [
        newspaper_percentage
    ]

})

# ==========================================
# COLUMN ALIGNMENT
# ==========================================

for col in columns:

    if col not in input_data.columns:

        input_data[col] = 0

input_data = input_data[columns]

# ==========================================
# PREDICTION
# ==========================================

if st.button("🚀 Predict Sales"):

    prediction = model.predict(
        input_data
    )[0]

    st.success(
        f"Predicted Sales: {prediction:.2f}"
    )

    st.write("---")

    st.subheader(
        "Business Interpretation"
    )

    if prediction >= 20:

        st.success(
            "🔥 Excellent expected sales performance."
        )

    elif prediction >= 10:

        st.warning(
            "📊 Moderate sales performance expected."
        )

    else:

        st.error(
            "⚠️ Low expected sales. Consider increasing marketing budget."
        )

# ==========================================
# SHOW ENGINEERED FEATURES
# ==========================================

with st.expander(
    "View Processed Input Data"
):

    st.dataframe(
        input_data
    )

# ==========================================
# METRICS SECTION
# ==========================================

st.write("---")

st.subheader(
    "Advertising Summary"
)

m1, m2, m3 = st.columns(3)

m1.metric(
    "TV Budget",
    f"${tv:.2f}"
)

m2.metric(
    "Radio Budget",
    f"${radio:.2f}"
)

m3.metric(
    "Newspaper Budget",
    f"${newspaper:.2f}"
)

st.metric(
    "Total Advertising Spend",
    f"${total_ad_spend:.2f}"
)

# ==========================================
# FOOTER
# ==========================================

st.write("---")

st.markdown(
    """
    ### Machine Learning Project

    - Problem Type: Regression
    - Algorithm: AdaBoost Regressor
    - Domain: Marketing Analytics
    - Deployment: Streamlit

    Built using:
    - Scikit-Learn
    - Pandas
    - NumPy
    - Streamlit
    """
)