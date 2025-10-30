
import streamlit as st
import pandas as pd
import joblib
import numpy as np
import datetime
import shap
import matplotlib.pyplot as plt
import json

# --- 1. CONFIGURATION & LOADING ---
st.set_page_config(layout="wide")

# --- 2. LOAD MODELS AND DATA (ONLY ONCE) ---
@st.cache_resource
def load_model_and_explainer():
    try:
        model = joblib.load('demand_model.pkl')
        X_train_sample = pd.read_csv('X_train_sample.csv')
        explainer = shap.TreeExplainer(model)
        shap_values = explainer(X_train_sample)
        
        with open('model_features.json', 'r') as f:
            model_features = json.load(f)
            
        return model, explainer, shap_values, X_train_sample, model_features
    except FileNotFoundError:
        st.error("Model/data files not found. Please run the training script.")
        st.stop()

@st.cache_data
def load_data():
    try:
        stock_df = pd.read_csv('product_stock.csv')
        sales_df = pd.read_csv('sales_data.csv')
        sales_df['date'] = pd.to_datetime(sales_df['date'])
        sales_df = sales_df.sort_values(by=['product_id', 'date'])
        sales_df['lag_7_days'] = sales_df.groupby('product_id')['quantity_sold'].shift(7)
        return stock_df, sales_df
    except FileNotFoundError:
        st.error("Error: 'product_stock.csv' or 'sales_data.csv' not found.")
        st.stop()

model, explainer, shap_values, X_train_sample, MODEL_FEATURES = load_model_and_explainer()
stock_df_original, sales_df = load_data()

# --- 3. SESSION STATE INITIALIZATION ---
if 'stock_df' not in st.session_state:
    st.session_state.stock_df = stock_df_original.copy()

# --- 4. HELPER FUNCTIONS (THE "BACKEND") ---

def calculate_eoq(annual_demand, ordering_cost, holding_cost_per_item):
    if holding_cost_per_item <= 0:
        return np.inf 
    eoq = np.sqrt((2 * annual_demand * ordering_cost) / holding_cost_per_item)
    return int(eoq)

def create_future_features(product_id, days_to_predict, sales_df):
    features_list = []
    today = datetime.date.today()
    product_sales_df = sales_df[sales_df['product_id'] == product_id].sort_values('date')
    last_known_sales = product_sales_df.iloc[-1]
    
    current_lag = last_known_sales['lag_7_days']
    if pd.isna(current_lag):
        current_lag = 0 
    
    for i in range(1, days_to_predict + 1):
        future_date = today + datetime.timedelta(days=i)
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

# --- 5. RUN THE FULL ANALYSIS (NOW WITH SCENARIOS) ---
# <<<<< THIS FUNCTION IS NOW MODIFIED >>>>>
def run_analysis(demand_shock_perc, lead_time_shock_days):
    analysis_results = []
    
    for _, row in st.session_state.stock_df.iterrows():
        pid = row['product_id']
        
        # << 1. Apply Lead Time Shock >>
        lead_time = row['lead_time_days'] + lead_time_shock_days
        
        # AI PREDICTION
        future_features_df = create_future_features(pid, lead_time, sales_df)
        future_features_df = future_features_df[MODEL_FEATURES]
        predicted_sales = model.predict(future_features_df)
        
        # << 2. Apply Demand Shock >>
        demand_during_lead_time = int(np.sum(predicted_sales) * (1 + demand_shock_perc / 100.0))
        
        # BUSINESS LOGIC
        safety_stock = int(demand_during_lead_time * 0.5) 
        reorder_point = demand_during_lead_time + safety_stock
        
        status = "🟢 OK"
        if row['current_stock'] <= reorder_point:
            status = "🔴 REORDER"
        elif row['current_stock'] <= reorder_point * 1.2:
            status = "🟡 LOW STOCK"
        
        # EOQ & ABC CALCULATION
        daily_avg_sales = sales_df[sales_df['product_id'] == pid]['quantity_sold'].mean()
        # << 3. Apply Demand Shock to Annual Demand >>
        annual_demand = int((daily_avg_sales * 365) * (1 + demand_shock_perc / 100.0))
        
        ordering_cost = row['ordering_cost']
        holding_cost = row['holding_cost_per_item']
        eoq_value = calculate_eoq(annual_demand, ordering_cost, holding_cost)

        analysis_results.append({
            'product_id': pid,
            'Product Name': row['product_name'],
            'Status': status,
            'Current Stock': row['current_stock'],
            'Reorder Point': reorder_point,
            'Rec. Order Size (EOQ)': eoq_value, 
            'Est. Annual Demand': annual_demand,
            'holding_cost_per_item': row['holding_cost_per_item'],
            'item_price': row['item_price']
        })
    
    results_df = pd.DataFrame(analysis_results)

    # ABC ANALYSIS
    results_df['Annual Revenue (Est.)'] = results_df['Est. Annual Demand'] * results_df['item_price']
    results_df = results_df.sort_values(by='Annual Revenue (Est.)', ascending=False)
    results_df['Cumulative Revenue'] = results_df['Annual Revenue (Est.)'].cumsum()
    total_revenue = results_df['Annual Revenue (Est.)'].sum()
    results_df['Cumulative %'] = results_df['Cumulative Revenue'] / total_revenue
    
    def assign_abc_category(cum_perc):
        if cum_perc <= 0.80:
            return "A 🌟"
        elif cum_perc <= 0.95:
            return "B 👍"
        else:
            return "C ➖"

    results_df['ABC Category'] = results_df['Cumulative %'].apply(assign_abc_category)
    
    return results_df

# --- 6. BUILD THE WEB PAGE ---

# --- SIDEBAR (Our interactive tool) ---
with st.sidebar:
    st.header("🛠️ Inventory Tools")
    
    # <<<<<<<<<<<<<<<<<<<<<<<< NEW SCENARIO SECTION >>>>>>>>>>>>>>>>>>>>>>>
    st.subheader("🎛️ Scenario Planning")
    
    demand_shock = st.slider(
        "Demand Shock (%)",
        min_value=-50,
        max_value=50,
        value=0,
        step=5,
        help="Simulate a sudden % change in customer demand."
    )
    
    lead_time_shock = st.number_input(
        "Lead Time Shock (Days)",
        min_value=0,
        max_value=60,
        value=0,
        step=1,
        help="Simulate a delay from your suppliers."
    )
    st.divider()
    # <<<<<<<<<<<<<<<<<<<<<< END OF NEW SECTION >>>>>>>>>>>>>>>>>>>>>>>
    
    st.subheader("Update Stock Levels")
    
    product_names = st.session_state.stock_df['product_name'].tolist()
    selected_product_name = st.selectbox("Select Product:", product_names)
    
    selected_product_id = st.session_state.stock_df[
        st.session_state.stock_df['product_name'] == selected_product_name
    ].iloc[0]['product_id']
    
    current_stock = st.session_state.stock_df.loc[
        st.session_state.stock_df['product_id'] == selected_product_id, 'current_stock'
    ].values[0]
    
    st.info(f"Current stock for {selected_product_name}: **{current_stock}**")
    
    quantity_added = st.number_input("Quantity Received:", min_value=0, step=10)
    
    if st.button("Add Stock to Inventory"):
        st.session_state.stock_df.loc[
            st.session_state.stock_df['product_id'] == selected_product_id, 'current_stock'
        ] += quantity_added
        
        st.session_state.stock_df.to_csv('product_stock.csv', index=False)
        st.success(f"Added {quantity_added} units. Stock is now saved.")
    
    st.divider()
    if st.button("Reset to Original Data"):
        st.session_state.stock_df = stock_df_original.copy()
        st.session_state.stock_df.to_csv('product_stock.csv', index=False)
        st.rerun()

# --- MAIN PAGE ---
st.title("📦 AI Inventory Dashboard (v11 - Scenarios)")

# --- CREATE TABS ---
tab1, tab2 = st.tabs(["📈 Main Dashboard", "🧠 AI Insights"])

# <<<<< PASS SCENARIO VALUES INTO THE ANALYSIS >>>>>
final_df = run_analysis(demand_shock, lead_time_shock) 

with tab1:
    # --- KPI DASHBOARD ---
    st.header("📈 Key Performance Indicators (KPIs)")
    
    total_items_in_stock = int(st.session_state.stock_df['current_stock'].sum())
    # This cost is based on *current* stock, so it's not affected by scenarios
    total_holding_cost = int((st.session_state.stock_df['current_stock'] * st.session_state.stock_df['holding_cost_per_item']).sum())
    # This IS affected by scenarios
    items_to_reorder = final_df[final_df['Status'].str.contains("🔴")].shape[0]
    
    col1, col2, col3 = st.columns(3)
    col1.metric(label="Total Items in Stock", value=f"{total_items_in_stock:,}")
    col2.metric(label="Est. Annual Holding Cost", value=f"₹{total_holding_cost:,}")
    col3.metric(label="Items Needing Reorder (under scenario)", value=items_to_reorder)
    st.divider()

    # --- VISUAL CHART ---
    st.header("📊 Inventory Health Visualizer")
    chart_data = final_df.set_index('Product Name')[['Current Stock', 'Reorder Point']]
    st.bar_chart(chart_data)
    st.info("""
    **How to read this chart:**
    * **Blue Bar:** Your current stock level.
    * **Red Bar:** The AI-calculated reorder point (adjusted for your scenario).
    * **Action:** If a blue bar is *below* its red bar, you should place an order!
    """)
    st.divider()

    # --- MAIN DASHBOARD TABLE ---
    st.header("🗃️ Detailed Inventory Status")
    display_columns = ['Product Name', 'ABC Category', 'Status', 'Current Stock', 'Reorder Point', 'Rec. Order Size (EOQ)']
    st.dataframe(final_df[display_columns].set_index('Product Name')) 
    
    st.success("Dashboard is live and interactive. Change scenario sliders to see live updates.")

    with st.expander("Show Raw Data & Full Analysis"):
        st.subheader("Current Stock, Price & Cost Data")
        st.dataframe(st.session_state.stock_df)
        st.subheader("Full Analysis Details (with scenario)")
        st.dataframe(final_df)

with tab2:
    # --- SHAP EXPLAINABILITY TAB ---
    st.header("🧠 AI Insights: What drives our sales predictions?")
    st.write("This plot shows how much each feature impacts the AI's base sales forecast.")

    fig, ax = plt.subplots(figsize=(10, 5))
    shap.summary_plot(shap_values, X_train_sample, plot_type="bar", show=False, color_bar=False)
    st.pyplot(fig)
    
    st.info("""
    **How to read this:**
    * **`lag_7_days`** is the most important feature. This means recent sales (from 7 days ago) are the best predictor of future sales.
    * **`month`** is also very important, which proves our AI learned the yearly seasonal patterns.
    * **`day_of_week`** is next, meaning the AI knows that sales are different on, for example, a Tuesday vs. a Saturday.
    """)
