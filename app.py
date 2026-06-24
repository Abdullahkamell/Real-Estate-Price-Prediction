import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

# ======================
# Page Config
# ======================
st.set_page_config(
    page_title="Real Estate Price Prediction",
    page_icon="🏠",
    layout="wide"
)

# ======================
# Load Data & Model
# ======================
st.sidebar.header("📂 Upload Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload Property CSV File",
    type=["csv"]
)

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
else:
    df = pd.read_csv("properties.csv")

@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

model = load_model()

# ======================
# Title
# ======================
st.title("🏠 Real Estate Analytics & Price Prediction")
st.markdown("Analyze properties and predict real estate prices using Machine Learning.")
with st.expander("Expected CSV Format"):
    st.code("""
Area,Bedrooms,Bathrooms,Location,Property_Type,Price
120,3,2,Cairo,Apartment,2500000
150,3,2,Cairo,Apartment,3100000
""")

# ======================
# Sidebar
# ======================
st.sidebar.header("Filters")

location_filter = st.sidebar.multiselect(
    "Location",
    options=df["Location"].unique(),
    default=df["Location"].unique()
)

property_filter = st.sidebar.multiselect(
    "Property Type",
    options=df["Property_Type"].unique(),
    default=df["Property_Type"].unique()
)

filtered_df = df[
    (df["Location"].isin(location_filter)) &
    (df["Property_Type"].isin(property_filter))
]

# ======================
# Dashboard Metrics
# ======================
st.header("📊 Dashboard")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Properties", len(filtered_df))
c2.metric("Average Price", f"{filtered_df['Price'].mean():,.0f} EGP")
c3.metric("Max Price", f"{filtered_df['Price'].max():,.0f} EGP")
c4.metric("Min Price", f"{filtered_df['Price'].min():,.0f} EGP")

# ======================
# Charts
# ======================
st.header("📈 Analytics")

col1, col2 = st.columns(2)

with col1:
    fig = px.histogram(
        filtered_df,
        x="Price",
        nbins=15,
        title="Price Distribution"
    )
    st.plotly_chart(fig, use_container_width=True)

with col2:
    fig = px.box(
        filtered_df,
        x="Location",
        y="Price",
        title="Price by Location"
    )
    st.plotly_chart(fig, use_container_width=True)

fig = px.scatter(
    filtered_df,
    x="Area",
    y="Price",
    color="Location",
    size="Bedrooms",
    title="Area vs Price"
)

st.plotly_chart(fig, use_container_width=True)

# ======================
# Data Table
# ======================
st.header("🏘 Available Properties")
st.dataframe(filtered_df, use_container_width=True)

# ======================
# Prediction Section
# ======================
st.header("🤖 Predict Property Price")

col1, col2, col3 = st.columns(3)

with col1:
    area = st.number_input(
        "Area (m²)",
        min_value=50,
        max_value=1000,
        value=150
    )

    bedrooms = st.number_input(
        "Bedrooms",
        min_value=1,
        max_value=20,
        value=3
    )

with col2:
    bathrooms = st.number_input(
        "Bathrooms",
        min_value=1,
        max_value=20,
        value=2
    )

    location = st.selectbox(
        "Location",
        df["Location"].unique()
    )

with col3:
    property_type = st.selectbox(
        "Property Type",
        df["Property_Type"].unique()
    )

if st.button("Predict Price"):

    sample = pd.DataFrame({
        "Area": [area],
        "Bedrooms": [bedrooms],
        "Bathrooms": [bathrooms],
        "Location": [location],
        "Property_Type": [property_type]
    })

    prediction = model.predict(sample)[0]

    st.success(
        f"💰 Expected Price: {prediction:,.0f} EGP"
    )