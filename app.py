
import streamlit as st
import pandas as pd
import joblib
import numpy as np
import datetime

# --- 1. LOAD MODELS AND DATA ---
@st.cache_resource
def load_model():
    try:
        return joblib.load('demand_model.pkl')
    except FileNotFoundError:
        st.error("Model file 'demand_model.pkl' not found. Please run the training script.")
        st.stop()

@st.cache_data
def load_data():
    try:
        stock_df = pd.read_csv('product_stock.csv')
        # Load sales data to get the last 'lag' value
        sales_df = pd.read_csv('sales_data.csv')
        sales_df['date'] = pd.to_datetime(sales_df['date'])

        # Re-create the lag feature to get the most recent value
        sales_df = sales_df.sort_values(by=['product_id', 'date'])
        sales_df['lag_7_days'] = sales_df.groupby('product_id')['quantity_sold'].shift(7)
        return stock_df, sales_df
    except FileNotFoundError:
        st.error("Error: 'product_stock.csv' or 'sales_data.csv' not found. Please run the data creation script.")
        st.stop()

model = load_model()
stock_df, sales_df = load_data()
MODEL_FEATURES = model.feature_names_in_ # Saves the feature names the model was trained on


# --- 2. HELPER FUNCTION (THE "BACKEND") ---
def create_future_features(product_id, days_to_predict, sales_df):
    features_list = []
    today = datetime.date.today()

    # Get the most recent sales data for this product
    product_sales_df = sales_df[sales_df['product_id'] == product_id].sort_values('date')
    last_known_sales = product_sales_df.iloc[-1]

    # Get the last known lag value.
    current_lag = last_known_sales['lag_7_days']
    if pd.isna(current_lag):
        current_lag = 0 # Fill with 0 if it's NaN

    for i in range(1, days_to_predict + 1):
        future_date = today + datetime.timedelta(days=i)

        # In a real app, we would dynamically update the lag here.
        # For simplicity, we'll assume the lag from the last known day is a good estimate.

        features = {
            'product_id': product_id,
            'day_of_week': future_date.weekday(),
            'month': future_date.month,
            'day_of_year': future_date.timetuple().tm_yday,
            'year': future_date.year,
            'lag_7_days': current_lag
        }
        features_list.append(features)

    return pd.DataFrame(features_list)

# --- 3. BUILD THE WEB PAGE (THE "FRONTEND") ---
st.set_page_config(layout="wide")
st.title("📦 AI Inventory Dashboard (v3 - XGBoost)")
st.write("This app uses a powerful XGBoost model to predict future demand.")

# --- 4. RUN ANALYSIS & DISPLAY RESULTS ---
st.header("Current Inventory Status")

results_container = st.container()

if st.button("Run Inventory Analysis"):
    with st.spinner("Running AI predictions..."):
        analysis_results = []

        for _, row in stock_df.iterrows():
            pid = row['product_id']
            lead_time = row['lead_time_days']

            # 1. Create features for the "lead time" period
            future_features_df = create_future_features(pid, lead_time, sales_df)

            # 2. Get AI predictions
            # Ensure columns are in the same order as when the model was trained
            future_features_df = future_features_df[MODEL_FEATURES]
            predicted_sales = model.predict(future_features_df)

            # 3. Calculate business logic
            demand_during_lead_time = int(np.sum(predicted_sales))
            safety_stock = int(demand_during_lead_time * 0.5) # 50% buffer
            reorder_point = demand_during_lead_time + safety_stock

            # 4. Determine status
            status = "🟢 OK"
            if row['current_stock'] <= reorder_point:
                status = "🔴 REORDER"
            elif row['current_stock'] <= reorder_point * 1.2:
                status = "🟡 LOW STOCK"

            analysis_results.append({
                'Product Name': row['product_name'],
                'Current Stock': row['current_stock'],
                'Reorder Point': reorder_point,
                'Status': status,
                'Predicted Demand (Lead Time)': demand_during_lead_time
            })

        # Display the results
        results_df = pd.DataFrame(analysis_results)
        results_container.dataframe(results_df)

        st.success("Analysis complete!")
else:
    st.info("Click the button to run the analysis.")

with st.expander("Show Raw Data"):
    st.subheader("Current Stock (Raw Data)")
    st.dataframe(stock_df)
    st.subheader("Sales History (Processed)")
    st.dataframe(sales_df.tail(100))
