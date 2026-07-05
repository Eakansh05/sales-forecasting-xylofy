"""
Sales Forecasting — Interactive Streamlit Dashboard
Author: Eakansh Kshirsagar
XYlofy Internship — Week 3 & 4

Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from prophet import Prophet
import warnings
warnings.filterwarnings('ignore')

# ─── Page Config ───
st.set_page_config(
    page_title="Sales Forecasting Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ───
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1a1a2e;
        text-align: center;
        padding: 1rem 0;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.2rem;
        border-radius: 12px;
        color: white;
        text-align: center;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 10px 20px;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)


# ─── Data Loading ───
@st.cache_data
def load_data():
    """Load and prepare all datasets."""
    df = pd.read_csv('train.csv', encoding='latin-1')
    df['Order Date'] = pd.to_datetime(df['Order Date'], format='%d/%m/%Y')
    df['Ship Date'] = pd.to_datetime(df['Ship Date'], format='%d/%m/%Y')
    df['Year'] = df['Order Date'].dt.year
    df['Month'] = df['Order Date'].dt.month
    df['Quarter'] = df['Order Date'].dt.quarter

    def get_season(month):
        if month in [3, 4, 5]: return 'Spring'
        elif month in [6, 7, 8]: return 'Summer'
        elif month in [9, 10, 11]: return 'Fall'
        else: return 'Winter'

    df['Season'] = df['Month'].apply(get_season)
    return df


@st.cache_data
def load_support_data():
    """Load pre-computed data from notebook."""
    try:
        anomaly_data = pd.read_csv('anomaly_data.csv', index_col=0, parse_dates=True)
    except FileNotFoundError:
        anomaly_data = None
    try:
        cluster_data = pd.read_csv('cluster_data.csv')
    except FileNotFoundError:
        cluster_data = None
    try:
        model_metrics = pd.read_csv('model_metrics.csv')
    except FileNotFoundError:
        model_metrics = None
    return anomaly_data, cluster_data, model_metrics


df = load_data()
anomaly_data, cluster_data, model_metrics = load_support_data()

# ─── Sidebar ───
st.sidebar.image("https://img.icons8.com/color/96/combo-chart.png", width=80)
st.sidebar.title("📊 Sales Forecasting")
st.sidebar.markdown("**XYlofy Internship** — Week 3 & 4")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigate to:",
    ["🏠 Sales Overview", "🔮 Forecast Explorer", "⚠️ Anomaly Report", "📦 Product Segments"],
    index=0
)

st.sidebar.markdown("---")
st.sidebar.info("**Author:** Eakansh Kshirsagar\n\n**Dataset:** Superstore Sales (2015–2018)")


# ═══════════════════════════════════════════════════════════════
# PAGE 1 — SALES OVERVIEW DASHBOARD
# ═══════════════════════════════════════════════════════════════
if page == "🏠 Sales Overview":
    st.markdown('<h1 class="main-header">📈 Sales Overview Dashboard</h1>', unsafe_allow_html=True)

    # ── KPI Cards ──
    col1, col2, col3, col4 = st.columns(4)
    total_sales = df['Sales'].sum()
    total_orders = len(df)
    avg_order = df['Sales'].mean()
    n_customers = df['Customer ID'].nunique()

    col1.metric("💰 Total Revenue", f"${total_sales:,.0f}")
    col2.metric("📦 Total Orders", f"{total_orders:,}")
    col3.metric("🛒 Avg Order Value", f"${avg_order:,.2f}")
    col4.metric("👥 Unique Customers", f"{n_customers:,}")

    st.markdown("---")

    # ── Filters ──
    fcol1, fcol2 = st.columns(2)
    with fcol1:
        selected_regions = st.multiselect(
            "Filter by Region:", df['Region'].unique().tolist(),
            default=df['Region'].unique().tolist()
        )
    with fcol2:
        selected_categories = st.multiselect(
            "Filter by Category:", df['Category'].unique().tolist(),
            default=df['Category'].unique().tolist()
        )

    df_filtered = df[
        (df['Region'].isin(selected_regions)) &
        (df['Category'].isin(selected_categories))
    ]

    # ── Charts ──
    chart1, chart2 = st.columns(2)

    with chart1:
        st.subheader("Total Sales by Year")
        yearly = df_filtered.groupby('Year')['Sales'].sum().reset_index()
        fig_yearly = px.bar(
            yearly, x='Year', y='Sales',
            color_discrete_sequence=['#667eea'],
            text=yearly['Sales'].apply(lambda x: f'${x:,.0f}')
        )
        fig_yearly.update_traces(textposition='outside')
        fig_yearly.update_layout(
            yaxis_title="Total Sales ($)", xaxis_title="Year",
            xaxis=dict(dtick=1), showlegend=False,
            height=400
        )
        st.plotly_chart(fig_yearly, width='stretch')

    with chart2:
        st.subheader("Monthly Sales Trend")
        monthly = df_filtered.set_index('Order Date').resample('MS')['Sales'].sum().reset_index()
        monthly.columns = ['Date', 'Sales']
        fig_monthly = px.line(
            monthly, x='Date', y='Sales',
            color_discrete_sequence=['#764ba2']
        )
        fig_monthly.update_layout(
            yaxis_title="Monthly Sales ($)", xaxis_title="Date",
            showlegend=False, height=400
        )
        st.plotly_chart(fig_monthly, width='stretch')

    # ── Sales by Region & Category ──
    chart3, chart4 = st.columns(2)

    with chart3:
        st.subheader("Sales by Region")
        region_sales = df_filtered.groupby('Region')['Sales'].sum().reset_index()
        fig_region = px.pie(
            region_sales, values='Sales', names='Region',
            color_discrete_sequence=px.colors.qualitative.Set2,
            hole=0.4
        )
        fig_region.update_layout(height=400)
        st.plotly_chart(fig_region, width='stretch')

    with chart4:
        st.subheader("Sales by Category")
        cat_sales = df_filtered.groupby('Category')['Sales'].sum().reset_index()
        fig_cat = px.bar(
            cat_sales, x='Category', y='Sales',
            color='Category',
            color_discrete_sequence=['#e74c3c', '#2ecc71', '#3498db'],
            text=cat_sales['Sales'].apply(lambda x: f'${x:,.0f}')
        )
        fig_cat.update_traces(textposition='outside')
        fig_cat.update_layout(
            yaxis_title="Total Sales ($)", showlegend=False, height=400
        )
        st.plotly_chart(fig_cat, width='stretch')


# ═══════════════════════════════════════════════════════════════
# PAGE 2 — FORECAST EXPLORER
# ═══════════════════════════════════════════════════════════════
elif page == "🔮 Forecast Explorer":
    st.markdown('<h1 class="main-header">🔮 Forecast Explorer</h1>', unsafe_allow_html=True)

    # ── Controls ──
    ctrl1, ctrl2 = st.columns(2)
    with ctrl1:
        segment_type = st.selectbox("Select Segment:", ["Overall"] + list(df['Category'].unique()) + list(df['Region'].unique()))
    with ctrl2:
        forecast_months = st.slider("Forecast Horizon (months):", 1, 3, 3)

    # ── Filter data ──
    if segment_type == "Overall":
        segment_data = df
    elif segment_type in df['Category'].unique():
        segment_data = df[df['Category'] == segment_type]
    else:
        segment_data = df[df['Region'] == segment_type]

    # ── Aggregate to monthly ──
    monthly_seg = segment_data.set_index('Order Date').resample('MS')['Sales'].sum().reset_index()
    monthly_seg.columns = ['ds', 'y']

    # ── Fit Prophet ──
    with st.spinner(f"Training Prophet model for '{segment_type}'..."):
        model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=False,
            daily_seasonality=False,
            changepoint_prior_scale=0.05
        )
        model.fit(monthly_seg)
        future = model.make_future_dataframe(periods=forecast_months, freq='MS')
        forecast = model.predict(future)

    # ── Plot ──
    st.subheader(f"Sales Forecast — {segment_type}")

    fig = go.Figure()
    # Historical
    fig.add_trace(go.Scatter(
        x=monthly_seg['ds'], y=monthly_seg['y'],
        mode='lines+markers', name='Historical Sales',
        line=dict(color='#2c3e50', width=2), marker=dict(size=4)
    ))
    # Forecast
    forecast_period = forecast.tail(forecast_months)
    fig.add_trace(go.Scatter(
        x=forecast_period['ds'], y=forecast_period['yhat'],
        mode='lines+markers', name='Forecast',
        line=dict(color='#e74c3c', width=3, dash='dash'),
        marker=dict(size=10, symbol='diamond')
    ))
    # Confidence interval
    fig.add_trace(go.Scatter(
        x=pd.concat([forecast_period['ds'], forecast_period['ds'][::-1]]),
        y=pd.concat([forecast_period['yhat_upper'], forecast_period['yhat_lower'][::-1]]),
        fill='toself', fillcolor='rgba(231, 76, 60, 0.1)',
        line=dict(color='rgba(255,255,255,0)'),
        name='95% Confidence Interval'
    ))

    fig.update_layout(
        yaxis_title="Monthly Sales ($)", xaxis_title="Date",
        height=500, legend=dict(orientation="h", yanchor="bottom", y=1.02)
    )
    st.plotly_chart(fig, width='stretch')

    # ── Forecast Table ──
    st.subheader("Forecast Details")
    forecast_table = forecast_period[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].copy()
    forecast_table.columns = ['Month', 'Forecast', 'Lower Bound', 'Upper Bound']
    forecast_table['Month'] = forecast_table['Month'].dt.strftime('%B %Y')
    forecast_table['Forecast'] = forecast_table['Forecast'].apply(lambda x: f'${x:,.0f}')
    forecast_table['Lower Bound'] = forecast_table['Lower Bound'].apply(lambda x: f'${x:,.0f}')
    forecast_table['Upper Bound'] = forecast_table['Upper Bound'].apply(lambda x: f'${x:,.0f}')
    st.dataframe(forecast_table, width='stretch', hide_index=True)

    # ── Model Metrics ──
    st.subheader("Model Performance Metrics")
    if model_metrics is not None:
        st.dataframe(model_metrics.round(2), width='stretch', hide_index=True)
    else:
        # Compute simple in-sample metrics
        train_pred = forecast[forecast['ds'].isin(monthly_seg['ds'])]
        merged = monthly_seg.merge(train_pred[['ds', 'yhat']], on='ds')
        mae = np.mean(np.abs(merged['y'] - merged['yhat']))
        rmse = np.sqrt(np.mean((merged['y'] - merged['yhat'])**2))
        col1, col2 = st.columns(2)
        col1.metric("MAE (In-sample)", f"${mae:,.0f}")
        col2.metric("RMSE (In-sample)", f"${rmse:,.0f}")


# ═══════════════════════════════════════════════════════════════
# PAGE 3 — ANOMALY REPORT
# ═══════════════════════════════════════════════════════════════
elif page == "⚠️ Anomaly Report":
    st.markdown('<h1 class="main-header">⚠️ Anomaly Report</h1>', unsafe_allow_html=True)

    if anomaly_data is not None:
        # ── Anomaly Chart ──
        st.subheader("Weekly Sales with Detected Anomalies")

        fig = go.Figure()

        # All sales
        fig.add_trace(go.Scatter(
            x=anomaly_data.index, y=anomaly_data['Weekly_Sales'],
            mode='lines', name='Weekly Sales',
            line=dict(color='#2c3e50', width=1.5)
        ))

        # Isolation Forest anomalies
        if_anomalies = anomaly_data[anomaly_data['IF_Anomaly'] == 'Anomaly']
        fig.add_trace(go.Scatter(
            x=if_anomalies.index, y=if_anomalies['Weekly_Sales'],
            mode='markers', name='Isolation Forest Anomaly',
            marker=dict(color='#e74c3c', size=12, symbol='x',
                        line=dict(width=2, color='black'))
        ))

        # Z-Score anomalies
        if 'ZS_Anomaly' in anomaly_data.columns:
            zs_anomalies = anomaly_data[anomaly_data['ZS_Anomaly'] == 'Anomaly']
            fig.add_trace(go.Scatter(
                x=zs_anomalies.index, y=zs_anomalies['Weekly_Sales'],
                mode='markers', name='Z-Score Anomaly',
                marker=dict(color='#f39c12', size=10, symbol='diamond',
                            line=dict(width=2, color='black'))
            ))

            # Rolling mean ± 2σ bands
            if 'Rolling_Mean' in anomaly_data.columns:
                fig.add_trace(go.Scatter(
                    x=anomaly_data.index, y=anomaly_data['Rolling_Mean'],
                    mode='lines', name='Rolling Mean',
                    line=dict(color='#3498db', width=2, dash='dash')
                ))

        fig.update_layout(
            yaxis_title="Weekly Sales ($)", xaxis_title="Date",
            height=500, legend=dict(orientation="h", yanchor="bottom", y=1.02)
        )
        st.plotly_chart(fig, width='stretch')

        # ── Anomaly Tables ──
        st.subheader("Detected Anomaly Dates")

        tab1, tab2 = st.tabs(["Isolation Forest", "Z-Score"])

        with tab1:
            if_table = if_anomalies[['Weekly_Sales']].copy()
            if_table.index = if_table.index.strftime('%Y-%m-%d')
            if_table.columns = ['Sales ($)']
            if_table['Sales ($)'] = if_table['Sales ($)'].apply(lambda x: f'${x:,.0f}')
            st.dataframe(if_table, width='stretch')

        with tab2:
            if 'ZS_Anomaly' in anomaly_data.columns:
                zs_table = zs_anomalies[['Weekly_Sales', 'Z_Score']].copy()
                zs_table.index = zs_table.index.strftime('%Y-%m-%d')
                zs_table.columns = ['Sales ($)', 'Z-Score']
                zs_table['Sales ($)'] = zs_table['Sales ($)'].apply(lambda x: f'${x:,.0f}')
                zs_table['Z-Score'] = zs_table['Z-Score'].apply(lambda x: f'{x:+.2f}')
                st.dataframe(zs_table, width='stretch')

    else:
        st.warning("⚠️ Anomaly data not found. Please run the Jupyter notebook first to generate `anomaly_data.csv`.")
        st.info("Run all cells in `analysis.ipynb` to generate the required data files.")

        # Fallback: compute anomalies on the fly
        st.subheader("Quick Anomaly Detection (Computed Live)")

        df_weekly_live = df.set_index('Order Date').resample('W')['Sales'].sum().reset_index()
        df_weekly_live.columns = ['Date', 'Sales']

        rolling_mean = df_weekly_live['Sales'].rolling(window=8, center=True).mean()
        rolling_std = df_weekly_live['Sales'].rolling(window=8, center=True).std()
        z_scores = (df_weekly_live['Sales'] - rolling_mean) / rolling_std
        df_weekly_live['Anomaly'] = z_scores.abs() > 2

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df_weekly_live['Date'], y=df_weekly_live['Sales'],
                                 mode='lines', name='Weekly Sales'))
        anomaly_pts = df_weekly_live[df_weekly_live['Anomaly']]
        fig.add_trace(go.Scatter(x=anomaly_pts['Date'], y=anomaly_pts['Sales'],
                                 mode='markers', name='Anomaly',
                                 marker=dict(color='red', size=10, symbol='x')))
        fig.update_layout(height=500, yaxis_title="Sales ($)", xaxis_title="Date")
        st.plotly_chart(fig, width='stretch')


# ═══════════════════════════════════════════════════════════════
# PAGE 4 — PRODUCT DEMAND SEGMENTS
# ═══════════════════════════════════════════════════════════════
elif page == "📦 Product Segments":
    st.markdown('<h1 class="main-header">📦 Product Demand Segments</h1>', unsafe_allow_html=True)

    if cluster_data is not None and 'PCA_1' in cluster_data.columns:
        # ── Cluster Scatter Plot ──
        st.subheader("Product Sub-Category Clustering (PCA 2D)")

        fig = px.scatter(
            cluster_data, x='PCA_1', y='PCA_2',
            color='Cluster_Label',
            text='Sub-Category',
            size='Total_Sales',
            size_max=30,
            color_discrete_sequence=['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6'],
            hover_data=['Total_Sales', 'Avg_Order_Value', 'Avg_YoY_Growth']
        )
        fig.update_traces(textposition='top center', textfont_size=10)
        fig.update_layout(
            xaxis_title="PCA Component 1",
            yaxis_title="PCA Component 2",
            height=600,
            legend_title="Demand Segment"
        )
        st.plotly_chart(fig, width='stretch')

        # ── Cluster Membership Table ──
        st.subheader("Sub-Category → Demand Segment Mapping")
        mapping_table = cluster_data[['Sub-Category', 'Cluster_Label', 'Total_Sales',
                                       'Avg_Order_Value', 'Avg_YoY_Growth', 'Monthly_Volatility']].copy()
        mapping_table.columns = ['Sub-Category', 'Demand Segment', 'Total Sales ($)',
                                 'Avg Order Value ($)', 'Avg YoY Growth (%)', 'Monthly Volatility']
        mapping_table['Total Sales ($)'] = mapping_table['Total Sales ($)'].apply(lambda x: f'${x:,.0f}')
        mapping_table['Avg Order Value ($)'] = mapping_table['Avg Order Value ($)'].apply(lambda x: f'${x:,.2f}')
        mapping_table['Avg YoY Growth (%)'] = mapping_table['Avg YoY Growth (%)'].apply(lambda x: f'{x:.1f}%')
        mapping_table['Monthly Volatility'] = mapping_table['Monthly Volatility'].apply(lambda x: f'${x:,.0f}')
        st.dataframe(mapping_table, width='stretch', hide_index=True)

        # ── Stocking Recommendations ──
        st.subheader("📋 Stocking Strategy by Segment")

        strategies = {
            'High Volume, Stable Demand': '🟢 **Maintain steady stock levels.** Negotiate bulk supplier contracts. Use safety stock of ~2 weeks. Automate reorder points.',
            'Growing Demand': '🔵 **Increase stock progressively.** Plan for 15-20% more inventory each quarter. Monitor for demand acceleration.',
            'High Volatility': '🟡 **Use flexible/JIT stocking.** Maintain minimal base stock with rapid replenishment. Avoid large bulk purchases.',
            'Low Volume, Niche': '🔴 **Minimal stock.** Use made-to-order or dropship model. Review quarterly whether to keep in catalog.',
            'Moderate Demand': '⚪ **Standard stocking** with periodic review. Use historical averages for reorder quantities.'
        }

        for label in cluster_data['Cluster_Label'].unique():
            subcats = cluster_data[cluster_data['Cluster_Label'] == label]['Sub-Category'].tolist()
            strategy = strategies.get(label, strategies['Moderate Demand'])
            with st.expander(f"**{label}** — {', '.join(subcats)}"):
                st.markdown(strategy)

    else:
        st.warning("⚠️ Cluster data not found. Please run the Jupyter notebook first to generate `cluster_data.csv`.")
        st.info("Run all cells in `analysis.ipynb` to generate the required data files.")

        # Fallback: compute clustering on the fly
        st.subheader("Quick Clustering (Computed Live)")

        from sklearn.cluster import KMeans
        from sklearn.preprocessing import StandardScaler
        from sklearn.decomposition import PCA

        subcat_agg = df.groupby('Sub-Category').agg(
            Total_Sales=('Sales', 'sum'),
            Avg_Order=('Sales', 'mean'),
            Count=('Sales', 'count'),
            Std=('Sales', 'std')
        ).reset_index()

        scaler = StandardScaler()
        X = scaler.fit_transform(subcat_agg[['Total_Sales', 'Avg_Order', 'Count', 'Std']])
        kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
        subcat_agg['Cluster'] = kmeans.fit_predict(X)

        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X)
        subcat_agg['PC1'] = X_pca[:, 0]
        subcat_agg['PC2'] = X_pca[:, 1]

        fig = px.scatter(subcat_agg, x='PC1', y='PC2', color='Cluster',
                         text='Sub-Category', size='Total_Sales', size_max=25)
        fig.update_traces(textposition='top center')
        fig.update_layout(height=500)
        st.plotly_chart(fig, width='stretch')
        st.dataframe(subcat_agg[['Sub-Category', 'Cluster', 'Total_Sales', 'Avg_Order']],
                      width='stretch', hide_index=True)
