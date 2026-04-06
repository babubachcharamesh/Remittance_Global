"""
🌍 REMITTANCE WORLD: Global Money Flows Visualization Platform
A comprehensive, interactive web application for exploring global remittance data
with stunning visualizations, AI-powered insights, and predictive analytics.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.figure_factory as ff
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score
import warnings
warnings.filterwarnings('ignore')

# Page Configuration with Custom Theme
st.set_page_config(
    page_title="Remittance World | Global Money Flows",
    page_icon="💸",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Mind-Blowing Design
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=Inter:wght@300;400;500;600;700&display=swap');
    
    * {
        font-family: 'Inter', sans-serif;
    }
    
    .main-header {
        font-family: 'Space Grotesk', sans-serif;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 4rem;
        font-weight: 700;
        text-align: center;
        margin-bottom: 0.5rem;
        letter-spacing: -2px;
    }
    
    .sub-header {
        font-family: 'Space Grotesk', sans-serif;
        color: #4a5568;
        text-align: center;
        font-size: 1.2rem;
        margin-bottom: 2rem;
        font-weight: 400;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        border-radius: 20px;
        padding: 1.5rem;
        color: white;
        box-shadow: 0 10px 40px rgba(0,0,0,0.2);
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 20px 60px rgba(0,0,0,0.3);
    }
    
    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        font-family: 'Space Grotesk', sans-serif;
    }
    
    .metric-label {
        font-size: 0.9rem;
        opacity: 0.9;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    .insight-box {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        border-left: 5px solid #667eea;
        padding: 1.5rem;
        border-radius: 0 15px 15px 0;
        margin: 1rem 0;
    }
    
    .country-card {
        background: white;
        border-radius: 15px;
        padding: 1.5rem;
        box-shadow: 0 4px 20px rgba(0,0,0,0.08);
        transition: all 0.3s ease;
        border: 1px solid #e2e8f0;
    }
    
    .country-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 12px 40px rgba(0,0,0,0.15);
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: transparent;
        border-radius: 10px;
        color: #4a5568;
        font-weight: 600;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        color: white !important;
    }
    
    .prediction-highlight {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        color: white;
        padding: 2px 8px;
        border-radius: 20px;
        font-weight: 600;
    }
    
    .trend-up { color: #10b981; }
    .trend-down { color: #ef4444; }
    
    div[data-testid="stSidebarNav"] {
        background: linear-gradient(180deg, #1a202c 0%, #2d3748 100%);
    }
    
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 30px rgba(102, 126, 234, 0.4);
    }
    
    .gradient-text {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
    }
    
    .section-divider {
        height: 3px;
        background: linear-gradient(90deg, transparent 0%, #667eea 50%, transparent 100%);
        margin: 3rem 0;
        border: none;
    }
</style>
""", unsafe_allow_html=True)

# Data Loading and Preprocessing
@st.cache_data
def load_data():
    """Load and preprocess remittance data"""
    df = pd.read_excel('Remmitance_World.xlsx')
    
    # Clean data
    year_cols = [str(y) for y in range(1970, 2025)]
    available_years = [col for col in year_cols if col in df.columns]
    
    # Melt data for time series analysis
    df_melted = df.melt(
        id_vars=['Country Name', 'Country Code'],
        value_vars=available_years,
        var_name='Year',
        value_name='Remittance_USD'
    )
    df_melted['Year'] = df_melted['Year'].astype(int)
    df_melted = df_melted.dropna(subset=['Remittance_USD', 'Country Name', 'Country Code'])
    
    # Classify countries
    regions = {
        'East Asia & Pacific': ['EAS', 'EAP', 'CHN', 'IDN', 'THA', 'VNM', 'PHL', 'MYS', 'KOR', 'JPN', 'AUS', 'NZL', 'SGP', 'CHN-HK'],
        'Europe & Central Asia': ['ECS', 'ECA', 'DEU', 'FRA', 'ITA', 'ESP', 'GBR', 'NLD', 'CHE', 'AUT', 'BEL', 'SWE', 'NOR', 'DNK', 'FIN', 'POL', 'RUS', 'TUR', 'UKR'],
        'Latin America & Caribbean': ['LCN', 'LAC', 'MEX', 'BRA', 'COL', 'ARG', 'CHL', 'PER', 'VEN', 'ECU', 'GTM', 'DOM', 'CUB', 'HTI', 'JAM'],
        'Middle East & North Africa': ['MEA', 'MNA', 'EGY', 'SAU', 'ARE', 'IRQ', 'IRN', 'ISR', 'JOR', 'LBN', 'MAR', 'TUN', 'DZA', 'LBY', 'YEM'],
        'North America': ['NAC', 'USA', 'CAN', 'MEX-N'],
        'South Asia': ['SAS', 'IND', 'PAK', 'BGD', 'LKA', 'NPL', 'AFG'],
        'Sub-Saharan Africa': ['SSF', 'SSA', 'NGA', 'ZAF', 'KEN', 'ETH', 'GHA', 'TZA', 'UGA', 'ZMB', 'ZWE', 'SEN', 'MLI', 'BFA']
    }
    
    income_groups = {
        'High Income': ['HIC', 'USA', 'DEU', 'JPN', 'GBR', 'FRA', 'ITA', 'CAN', 'AUS', 'NLD', 'CHE', 'AUT', 'BEL', 'SWE', 'NOR', 'DNK', 'FIN', 'SGP', 'ARE', 'SAU', 'KOR', 'ESP', 'NZL', 'IRL', 'ISR'],
        'Upper Middle Income': ['UMC', 'CHN', 'MEX', 'BRA', 'RUS', 'TUR', 'ARG', 'THA', 'MYS', 'ZAF', 'COL', 'PER', 'DZA', 'IRQ', 'KAZ', 'AZE', 'BWA', 'GAB', 'LBN', 'LBY', 'MUS', 'NAM', 'PRY', 'SUR', 'TKM'],
        'Lower Middle Income': ['LMC', 'IND', 'IDN', 'PHL', 'VNM', 'EGY', 'UKR', 'PAK', 'BGD', 'NGA', 'KEN', 'ETH', 'GHA', 'TZA', 'UGA', 'SEN', 'ZMB', 'ZWE', 'HTI', 'HND', 'NIC', 'BOL', 'GTM', 'MAR', 'TUN', 'JOR', 'LKA', 'NPL'],
        'Low Income': ['LIC', 'AFG', 'ETH', 'MLI', 'BFA', 'BDI', 'CAF', 'TCD', 'COD', 'COM', 'ERI', 'GMB', 'GIN', 'GNB', 'LBR', 'MDG', 'MWI', 'MOZ', 'NER', 'RWA', 'SLE', 'SOM', 'SSD', 'TJK', 'TZA', 'UGA', 'YEM']
    }
    
    def classify_region(code):
        if not isinstance(code, str):
            return 'Other'
        for region, codes in regions.items():
            if code in codes:
                return region
        return 'Other'
    
    def classify_income(code, name):
        if not isinstance(code, str) and not isinstance(name, str):
            return 'Not Classified'
        for income, codes in income_groups.items():
            if (isinstance(code, str) and code in codes) or (isinstance(name, str) and any(c in name for c in codes)):
                return income
        return 'Not Classified'
    
    df_melted['Region'] = df_melted['Country Code'].apply(classify_region)
    df_melted['Income_Group'] = df_melted.apply(lambda x: classify_income(x['Country Code'], x['Country Name']), axis=1)
    
    # Calculate growth rates and trends
    df_melted = df_melted.sort_values(['Country Name', 'Year'])
    df_melted['YoY_Growth'] = df_melted.groupby('Country Name')['Remittance_USD'].pct_change() * 100
    df_melted['5Y_Growth'] = df_melted.groupby('Country Name')['Remittance_USD'].pct_change(periods=5) * 100
    
    return df, df_melted, [int(y) for y in available_years]

# Load data
try:
    df_raw, df_processed, years = load_data()
    data_loaded = True
except Exception as e:
    st.error(f"Error loading data: {e}")
    data_loaded = False

# Sidebar Navigation with Glassmorphism Effect
st.sidebar.markdown("""
<div style="background: rgba(255,255,255,0.05); backdrop-filter: blur(10px); padding: 20px; border-radius: 15px; border: 1px solid rgba(255,255,255,0.1);">
    <h2 style="color: white; font-family: 'Space Grotesk', sans-serif; margin-bottom: 20px;">🧭 Navigation</h2>
</div>
""", unsafe_allow_html=True)

page = st.sidebar.radio("", [
    "🏠 Home Dashboard",
    "🌍 Global Explorer",
    "📊 Country Deep Dive",
    "🔮 Future Predictor",
    "🌐 Regional Analysis",
    "💡 Smart Insights",
    "📥 Data Export"
], label_visibility="collapsed")

st.sidebar.markdown("---")

# Quick Stats in Sidebar
if data_loaded:
    latest_year = df_processed['Year'].max()
    total_countries = df_processed[df_processed['Year'] == latest_year]['Country Name'].nunique()
    global_total = df_processed[df_processed['Year'] == latest_year]['Remittance_USD'].sum()
    
    st.sidebar.markdown(f"""
    <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 20px; border-radius: 15px; color: white; margin-top: 20px;">
        <h4 style="margin: 0 0 10px 0; font-size: 0.9rem; opacity: 0.9;">📊 QUICK STATS ({latest_year})</h4>
        <p style="font-size: 1.8rem; font-weight: 700; margin: 5px 0;">${global_total/1e12:.2f}T</p>
        <p style="font-size: 0.8rem; opacity: 0.8; margin: 0;">Global Remittances</p>
        <hr style="border-color: rgba(255,255,255,0.2); margin: 15px 0;">
        <p style="font-size: 1.2rem; font-weight: 600; margin: 5px 0;">{total_countries}</p>
        <p style="font-size: 0.8rem; opacity: 0.8; margin: 0;">Countries Tracked</p>
    </div>
    """, unsafe_allow_html=True)

# ==================== HOME DASHBOARD ====================
if page == "🏠 Home Dashboard":
    st.markdown('<h1 class="main-header">REMITTANCE WORLD</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Visualizing the Hidden Rivers of Global Capital Flow</p>', unsafe_allow_html=True)
    
    # Hero Section with Animated Metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Global Remittances 2024</div>
            <div class="metric-value">$905B</div>
            <div style="font-size: 0.9rem; margin-top: 10px;">📈 +4.6% YoY</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card" style="background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);">
            <div class="metric-label">Top Recipient</div>
            <div class="metric-value">India</div>
            <div style="font-size: 0.9rem; margin-top: 10px;">$129.1 Billion</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="metric-card" style="background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);">
            <div class="metric-label">People Supported</div>
            <div class="metric-value">1B+</div>
            <div style="font-size: 0.9rem; margin-top: 10px;">1 in 8 people globally</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown("""
        <div class="metric-card" style="background: linear-gradient(135deg, #43e97b 0%, #38f9d7 100%);">
            <div class="metric-label">Avg. Transaction Cost</div>
            <div class="metric-value">4.57%</div>
            <div style="font-size: 0.9rem; margin-top: 10px;">Target: 3% (G20)</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
    
    # Global Timeline Visualization
    st.subheader("🌊 The Evolution of Global Remittances (1970-2024)")
    
    if data_loaded:
        # Calculate world totals by year
        world_data = df_processed.groupby('Year')['Remittance_USD'].sum().reset_index()
        world_data = world_data[world_data['Year'] >= 1980]
        
        fig = go.Figure()
        
        # Add gradient fill area
        fig.add_trace(go.Scatter(
            x=world_data['Year'],
            y=world_data['Remittance_USD'] / 1e9,
            fill='tozeroy',
            fillcolor='rgba(102, 126, 234, 0.3)',
            line=dict(color='#667eea', width=3),
            name='Global Remittances',
            hovertemplate='<b>%{x}</b><br>$%{y:,.0f} Billion<extra></extra>'
        ))
        
        # Add markers for key milestones
        milestones = {
            1990: "End of Cold War\nMigration Surge",
            2000: "Dot-com Boom\nDigital Transfers",
            2008: "Financial Crisis\nDiaspora Support",
            2020: "COVID-19\nResilience",
            2024: "Record $905B\nAll-time High"
        }
        
        for year, label in milestones.items():
            if year in world_data['Year'].values:
                value = world_data[world_data['Year'] == year]['Remittance_USD'].values[0] / 1e9
                fig.add_trace(go.Scatter(
                    x=[year],
                    y=[value],
                    mode='markers+text',
                    marker=dict(size=15, color='#f5576c', symbol='diamond'),
                    text=[label],
                    textposition='top center',
                    textfont=dict(size=10, color='#2d3748'),
                    showlegend=False,
                    hoverinfo='skip'
                ))
        
        fig.update_layout(
            height=500,
            template='plotly_white',
            xaxis_title='Year',
            yaxis_title='Remittances (Billion USD)',
            hovermode='x unified',
            showlegend=False,
            margin=dict(l=50, r=50, t=50, b=50)
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Key Insights Cards
    st.markdown("### 🎯 Key Insights")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="insight-box">
            <h4 style="color: #667eea; margin-bottom: 10px;">💪 Resilience Factor</h4>
            <p style="font-size: 0.95rem; line-height: 1.6; color: #4a5568;">
                Remittances proved more resilient than FDI during COVID-19, declining only 1.5% in 2020 
                compared to FDI's 35% drop. They recovered to record highs by 2021.
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="insight-box" style="border-left-color: #f5576c;">
            <h4 style="color: #f5576c; margin-bottom: 10px;">🏆 Development Impact</h4>
            <p style="font-size: 0.95rem; line-height: 1.6; color: #4a5568;">
                In 2024, remittances to LMICs ($685B) exceeded Foreign Direct Investment ($480B) and 
                Official Development Assistance ($220B) combined.
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="insight-box" style="border-left-color: #43e97b;">
            <h4 style="color: #43e97b; margin-bottom: 10px;">🌍 Geographic Shift</h4>
            <p style="font-size: 0.95rem; line-height: 1.6; color: #4a5568;">
                South Asia saw the highest growth in 2024 (+11.8%), driven by India's $129B inflows. 
                Latin America & Caribbean grew 5.5% to $168B total.
            </p>
        </div>
        """, unsafe_allow_html=True)

# ==================== GLOBAL EXPLORER ====================
elif page == "🌍 Global Explorer":
    st.markdown('<h1 class="main-header">Global Explorer</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Interactive 3D visualization of global remittance flows</p>', unsafe_allow_html=True)
    
    if data_loaded:
        tab1, tab2, tab3 = st.tabs(["🗺️ Choropleth Map", "📊 Top Countries", "🔄 Flow Analysis"])
        
        with tab1:
            year_selected = st.slider("Select Year", min(years), max(years), 2023)
            
            map_data = df_processed[df_processed['Year'] == year_selected].copy()
            map_data['Remittance_Billions'] = map_data['Remittance_USD'] / 1e9
            
            # Filter out aggregates
            map_data = map_data[~map_data['Country Name'].str.contains('income|World|Africa|Asia|Europe|America|dividend|classified', case=False, na=False)]
            
            fig = px.choropleth(
                map_data,
                locations='Country Code',
                color='Remittance_Billions',
                hover_name='Country Name',
                color_continuous_scale='Viridis',
                range_color=(0, map_data['Remittance_Billions'].quantile(0.95)),
                title=f'Remittance Inflows by Country ({year_selected})',
                labels={'Remittance_Billions': 'Billion USD'}
            )
            
            fig.update_layout(
                height=700,
                geo=dict(showframe=False, showcoastlines=True),
                coloraxis_colorbar=dict(title="Billion USD")
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Top 10 table
            st.subheader(f"🏆 Top 10 Recipients in {year_selected}")
            top10 = map_data.nlargest(10, 'Remittance_Billions')[['Country Name', 'Remittance_Billions', 'Region']]
            top10['Remittance_Billions'] = top10['Remittance_Billions'].apply(lambda x: f"${x:.2f}B")
            st.dataframe(top10, use_container_width=True, hide_index=True)
        
        with tab2:
            col1, col2 = st.columns([2, 1])
            
            with col1:
                compare_year = st.selectbox("Compare Years", [2024, 2023, 2020, 2015, 2010, 2005, 2000], index=0)
                top_n = st.slider("Number of Countries", 5, 30, 15)
                
                compare_data = df_processed[df_processed['Year'] == compare_year].copy()
                compare_data = compare_data[~compare_data['Country Name'].str.contains('income|World|Africa|Asia|Europe|America|dividend|classified', case=False, na=False)]
                compare_data = compare_data.nlargest(top_n, 'Remittance_USD')
                
                fig = px.bar(
                    compare_data,
                    x='Remittance_USD',
                    y='Country Name',
                    orientation='h',
                    color='Region',
                    text_auto='.2s',
                    height=600,
                    title=f'Top {top_n} Remittance Recipients ({compare_year})'
                )
                fig.update_layout(yaxis={'categoryorder': 'total ascending'})
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.markdown("### 📈 Growth Champions")
                
                # Calculate CAGR for top countries
                if compare_year > 2000:
                    prev_year = compare_year - 5
                    prev_data = df_processed[df_processed['Year'] == prev_year].set_index('Country Name')['Remittance_USD']
                    curr_data = df_processed[df_processed['Year'] == compare_year].set_index('Country Name')['Remittance_USD']
                    
                    growth_data = []
                    for country in curr_data.index:
                        if country in prev_data.index and prev_data[country] > 0:
                            cagr = ((curr_data[country] / prev_data[country]) ** (1/5) - 1) * 100
                            growth_data.append({
                                'Country': country,
                                'CAGR_5Y': cagr,
                                'Current': curr_data[country] / 1e9
                            })
                    
                    growth_df = pd.DataFrame(growth_data).sort_values('CAGR_5Y', ascending=False).head(10)
                    
                    fig_growth = px.scatter(
                        growth_df,
                        x='Current',
                        y='CAGR_5Y',
                        size='Current',
                        color='CAGR_5Y',
                        hover_name='Country',
                        color_continuous_scale='RdYlGn',
                        title='Growth vs Size (5-Year CAGR)'
                    )
                    st.plotly_chart(fig_growth, use_container_width=True)
        
        with tab3:
            st.info("🚧 Bilateral flow data visualization coming soon! This will show corridor-specific flows between countries.")

# ==================== COUNTRY DEEP DIVE ====================
elif page == "📊 Country Deep Dive":
    st.markdown('<h1 class="main-header">Country Deep Dive</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Comprehensive analysis of individual country remittance profiles</p>', unsafe_allow_html=True)
    
    if data_loaded:
        # Country selector with search
        countries = sorted(df_processed['Country Name'].unique())
        # Filter out aggregates
        countries = [c for c in countries if not any(x in c.lower() for x in ['income', 'world', 'africa', 'asia', 'europe', 'america', 'dividend', 'classified', 'only', 'total'])]
        
        selected_country = st.selectbox("🔍 Search or Select Country", countries, index=countries.index('India') if 'India' in countries else 0)
        
        country_data = df_processed[df_processed['Country Name'] == selected_country].sort_values('Year')
        
        if not country_data.empty:
            # Country Header
            latest = country_data.iloc[-1]
            previous = country_data.iloc[-2] if len(country_data) > 1 else latest
            
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 30px; border-radius: 20px; color: white; margin-bottom: 30px;">
                <h2 style="margin: 0; font-size: 2.5rem; font-family: 'Space Grotesk', sans-serif;">{selected_country}</h2>
                <p style="margin: 10px 0 0 0; opacity: 0.9; font-size: 1.1rem;">{latest['Region']} • {latest['Income_Group']}</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Key Metrics
            col1, col2, col3, col4 = st.columns(4)
            
            current_val = latest['Remittance_USD'] / 1e9
            prev_val = previous['Remittance_USD'] / 1e9
            yoy_change = ((current_val - prev_val) / prev_val * 100) if prev_val > 0 else 0
            
            with col1:
                st.metric("Latest Inflow (2024)", f"${current_val:.2f}B", f"{yoy_change:+.1f}%")
            with col2:
                if len(country_data) >= 5:
                    cagr = ((current_val / (country_data.iloc[-5]['Remittance_USD']/1e9)) ** 0.2 - 1) * 100
                    st.metric("5-Year CAGR", f"{cagr:.1f}%")
                else:
                    st.metric("5-Year CAGR", "N/A")
            with col3:
                peak_val = country_data['Remittance_USD'].max() / 1e9
                st.metric("Peak Value", f"${peak_val:.2f}B")
            with col4:
                years_data = len(country_data)
                st.metric("Data Points", f"{years_data} years")
            
            # Time Series with Annotations
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, 
                              vertical_spacing=0.1, 
                              subplot_titles=('Remittance Inflows', 'Year-over-Year Growth'))
            
            fig.add_trace(go.Scatter(
                x=country_data['Year'],
                y=country_data['Remittance_USD'] / 1e9,
                mode='lines+markers',
                name='Remittances',
                line=dict(color='#667eea', width=3),
                fill='tozeroy',
                fillcolor='rgba(102, 126, 234, 0.2)'
            ), row=1, col=1)
            
            # Add trend line
            if len(country_data) > 3:
                z = np.polyfit(country_data['Year'], country_data['Remittance_USD'] / 1e9, 1)
                p = np.poly1d(z)
                fig.add_trace(go.Scatter(
                    x=country_data['Year'],
                    y=p(country_data['Year']),
                    mode='lines',
                    name='Trend',
                    line=dict(color='red', dash='dash', width=2)
                ), row=1, col=1)
            
            # Growth rate
            fig.add_trace(go.Bar(
                x=country_data['Year'],
                y=country_data['YoY_Growth'],
                name='YoY Growth %',
                marker_color=country_data['YoY_Growth'].apply(lambda x: '#10b981' if x > 0 else '#ef4444')
            ), row=2, col=1)
            
            fig.update_layout(height=600, showlegend=True, hovermode='x unified')
            st.plotly_chart(fig, use_container_width=True)
            
            # Historical Data Table
            with st.expander("📋 View Historical Data"):
                display_df = country_data[['Year', 'Remittance_USD', 'YoY_Growth']].copy()
                display_df['Remittance_USD'] = display_df['Remittance_USD'].apply(lambda x: f"${x:,.0f}")
                display_df['YoY_Growth'] = display_df['YoY_Growth'].apply(lambda x: f"{x:.2f}%" if pd.notna(x) else "N/A")
                st.dataframe(display_df.sort_values('Year', ascending=False), use_container_width=True, hide_index=True)

# ==================== FUTURE PREDICTOR ====================
elif page == "🔮 Future Predictor":
    st.markdown('<h1 class="main-header">Future Predictor</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">AI-powered forecasting using polynomial regression models</p>', unsafe_allow_html=True)
    
    if data_loaded:
        st.info("🔮 This module uses machine learning to forecast remittance trends. Select a country to generate predictions.")
        
        countries = sorted(df_processed['Country Name'].unique())
        countries = [c for c in countries if not any(x in c.lower() for x in ['income', 'world', 'africa', 'asia', 'europe', 'america', 'dividend', 'classified'])]
        
        selected = st.selectbox("Select Country for Prediction", countries, index=countries.index('India') if 'India' in countries else 0)
        
        country_data = df_processed[df_processed['Country Name'] == selected].sort_values('Year')
        
        if len(country_data) >= 5:
            # Prepare data
            X = country_data['Year'].values.reshape(-1, 1)
            y = country_data['Remittance_USD'].values / 1e9
            
            # Polynomial features
            degree = min(3, len(country_data) - 2)
            poly = PolynomialFeatures(degree=degree)
            X_poly = poly.fit_transform(X)
            
            # Fit model
            model = LinearRegression()
            model.fit(X_poly, y)
            
            # Predict future
            future_years = np.array(range(2025, 2031)).reshape(-1, 1)
            future_poly = poly.transform(future_years)
            predictions = model.predict(future_poly)
            
            # Calculate confidence
            y_pred_train = model.predict(X_poly)
            r2 = r2_score(y, y_pred_train)
            
            # Visualization
            fig = go.Figure()
            
            # Historical data
            fig.add_trace(go.Scatter(
                x=country_data['Year'],
                y=y,
                mode='lines+markers',
                name='Historical',
                line=dict(color='#667eea', width=3),
                marker=dict(size=8)
            ))
            
            # Predictions
            fig.add_trace(go.Scatter(
                x=future_years.flatten(),
                y=predictions,
                mode='lines+markers',
                name='Predicted',
                line=dict(color='#f5576c', width=3, dash='dash'),
                marker=dict(size=10, symbol='diamond')
            ))
            
            # Confidence interval
            std_dev = np.std(y - y_pred_train)
            fig.add_trace(go.Scatter(
                x=list(future_years.flatten()) + list(future_years.flatten()[::-1]),
                y=list(predictions + 1.96*std_dev) + list(predictions - 1.96*std_dev)[::-1],
                fill='toself',
                fillcolor='rgba(245, 87, 108, 0.2)',
                line=dict(color='rgba(0,0,0,0)'),
                name='95% Confidence'
            ))
            
            fig.update_layout(
                title=f'Remittance Forecast for {selected} (R² = {r2:.3f})',
                xaxis_title='Year',
                yaxis_title='Remittances (Billion USD)',
                height=500,
                hovermode='x unified'
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Prediction Table
            st.subheader("📊 Forecast Results")
            pred_df = pd.DataFrame({
                'Year': future_years.flatten(),
                'Predicted (Billion USD)': predictions,
                'Lower Bound': predictions - 1.96*std_dev,
                'Upper Bound': predictions + 1.96*std_dev
            })
            pred_df['Predicted (Billion USD)'] = pred_df['Predicted (Billion USD)'].apply(lambda x: f"${x:.2f}B")
            pred_df['Lower Bound'] = pred_df['Lower Bound'].apply(lambda x: f"${x:.2f}B")
            pred_df['Upper Bound'] = pred_df['Upper Bound'].apply(lambda x: f"${x:.2f}B")
            
            st.dataframe(pred_df, use_container_width=True, hide_index=True)
            
            # Insights
            growth_2030 = ((predictions[-1] / y[-1]) ** (1/6) - 1) * 100
            st.markdown(f"""
            <div class="insight-box" style="background: linear-gradient(135deg, #e0e7ff 0%, #c7d2fe 100%);">
                <h4>🔮 AI Prediction Insights</h4>
                <p>By 2030, <strong>{selected}</strong> is projected to receive 
                <span class="prediction-highlight">${predictions[-1]:.2f} Billion</span> in remittances.</p>
                <p>Expected annual growth rate (CAGR 2024-2030): <strong>{growth_2030:.1f}%</strong></p>
                <p>Model confidence (R²): <strong>{r2:.1%}</strong></p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.warning("⚠️ Insufficient data for prediction. Need at least 5 years of data.")

# ==================== REGIONAL ANALYSIS ====================
elif page == "🌐 Regional Analysis":
    st.markdown('<h1 class="main-header">Regional Analysis</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Comparative analysis of remittance flows across regions</p>', unsafe_allow_html=True)
    
    if data_loaded:
        tab1, tab2 = st.tabs(["📊 Regional Comparison", "📈 Regional Trends"])
        
        with tab1:
            latest_year = df_processed['Year'].max()
            regional_data = df_processed[df_processed['Year'] == latest_year].groupby('Region')['Remittance_USD'].sum().reset_index()
            regional_data = regional_data[regional_data['Region'] != 'Other']
            regional_data['Remittance_Billions'] = regional_data['Remittance_USD'] / 1e9
            
            col1, col2 = st.columns([3, 2])
            
            with col1:
                fig = px.pie(
                    regional_data,
                    values='Remittance_Billions',
                    names='Region',
                    hole=0.4,
                    title=f'Regional Distribution ({latest_year})',
                    color_discrete_sequence=px.colors.qualitative.Bold
                )
                fig.update_traces(textposition='inside', textinfo='percent+label')
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.subheader("Regional Breakdown")
                for _, row in regional_data.sort_values('Remittance_Billions', ascending=False).iterrows():
                    st.markdown(f"""
                    <div style="background: white; padding: 15px; border-radius: 10px; margin-bottom: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1);">
                        <div style="display: flex; justify-content: space-between; align-items: center;">
                            <span style="font-weight: 600; color: #2d3748;">{row['Region']}</span>
                            <span style="font-weight: 700; color: #667eea; font-size: 1.2rem;">${row['Remittance_Billions']:.1f}B</span>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
        
        with tab2:
            # Time series by region
            years_to_show = st.slider("Year Range", 1990, 2024, (2000, 2024))
            
            trend_data = df_processed[
                (df_processed['Year'] >= years_to_show[0]) & 
                (df_processed['Year'] <= years_to_show[1]) &
                (df_processed['Region'] != 'Other')
            ].groupby(['Year', 'Region'])['Remittance_USD'].sum().reset_index()
            
            trend_data['Remittance_Billions'] = trend_data['Remittance_USD'] / 1e9
            
            fig = px.line(
                trend_data,
                x='Year',
                y='Remittance_Billions',
                color='Region',
                title='Regional Trends Over Time',
                height=500
            )
            fig.update_layout(hovermode='x unified')
            st.plotly_chart(fig, use_container_width=True)

# ==================== SMART INSIGHTS ====================
elif page == "💡 Smart Insights":
    st.markdown('<h1 class="main-header">Smart Insights</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">AI-generated intelligence from global remittance patterns</p>', unsafe_allow_html=True)
    
    if data_loaded:
        st.markdown("""
        <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 30px; border-radius: 20px; margin-bottom: 30px;">
            <h3 style="margin: 0 0 15px 0;">🧠 Intelligence Dashboard</h3>
            <p style="margin: 0; opacity: 0.9; font-size: 1.1rem;">
                Automated analysis of global remittance patterns, anomalies, and emerging trends.
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        # Calculate various insights
        latest_year = df_processed['Year'].max()
        latest_data = df_processed[df_processed['Year'] == latest_year]
        
        # Fastest growing
        growth_data = []
        for country in latest_data['Country Name'].unique():
            if any(x in country.lower() for x in ['income', 'world', 'region', 'total']):
                continue
            curr = latest_data[latest_data['Country Name'] == country]['Remittance_USD'].values
            prev_year = df_processed[df_processed['Year'] == latest_year - 1]
            prev = prev_year[prev_year['Country Name'] == country]['Remittance_USD'].values
            
            if len(curr) > 0 and len(prev) > 0 and prev[0] > 0:
                growth = (curr[0] - prev[0]) / prev[0] * 100
                growth_data.append({
                    'Country': country,
                    'Growth': growth,
                    'Current': curr[0] / 1e9
                })
        
        growth_df = pd.DataFrame(growth_data).sort_values('Growth', ascending=False)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("🚀 Fastest Growing (YoY)")
            top_growth = growth_df.head(10)
            fig = px.bar(
                top_growth,
                x='Growth',
                y='Country',
                orientation='h',
                color='Growth',
                color_continuous_scale='RdYlGn',
                text_auto='.1f',
                height=400
            )
            fig.update_layout(yaxis={'categoryorder': 'total ascending'}, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("📉 Declining Flows")
            declining = growth_df.tail(10)
            fig = px.bar(
                declining,
                x='Growth',
                y='Country',
                orientation='h',
                color='Growth',
                color_continuous_scale='RdYlGn_r',
                text_auto='.1f',
                height=400
            )
            fig.update_layout(yaxis={'categoryorder': 'total ascending'}, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        
        # Volatility analysis
        st.subheader("📊 Market Volatility Analysis")
        
        volatility_data = []
        for country in latest_data['Country Name'].unique():
            if any(x in country.lower() for x in ['income', 'world', 'region', 'total']):
                continue
            hist = df_processed[df_processed['Country Name'] == country].tail(10)
            if len(hist) >= 5:
                volatility = hist['YoY_Growth'].std()
                avg_growth = hist['YoY_Growth'].mean()
                volatility_data.append({
                    'Country': country,
                    'Volatility': volatility,
                    'Avg_Growth': avg_growth,
                    'Current': hist.iloc[-1]['Remittance_USD'] / 1e9
                })
        
        vol_df = pd.DataFrame(volatility_data).dropna()
        
        fig = px.scatter(
            vol_df,
            x='Avg_Growth',
            y='Volatility',
            size='Current',
            hover_name='Country',
            color='Current',
            color_continuous_scale='Viridis',
            title='Risk-Return Profile (10-Year History)',
            labels={
                'Avg_Growth': 'Average Annual Growth (%)',
                'Volatility': 'Growth Volatility (Std Dev)',
                'Current': 'Current Value ($B)'
            },
            height=500
        )
        
        # Add quadrant lines
        fig.add_hline(y=vol_df['Volatility'].median(), line_dash="dash", line_color="gray", opacity=0.5)
        fig.add_vline(x=vol_df['Avg_Growth'].median(), line_dash="dash", line_color="gray", opacity=0.5)
        
        # Add quadrant labels
        fig.add_annotation(x=vol_df['Avg_Growth'].max()*0.8, y=vol_df['Volatility'].min()*1.2, 
                          text="High Growth<br>Low Risk", showarrow=False, font=dict(color="green"))
        fig.add_annotation(x=vol_df['Avg_Growth'].min()*0.8, y=vol_df['Volatility'].max()*0.8, 
                          text="Low Growth<br>High Risk", showarrow=False, font=dict(color="red"))
        
        st.plotly_chart(fig, use_container_width=True)

# ==================== DATA EXPORT ====================
elif page == "📥 Data Export":
    st.markdown('<h1 class="main-header">Data Export</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Download customized datasets for your analysis</p>', unsafe_allow_html=True)
    
    if data_loaded:
        st.markdown("""
        <div style="background: white; padding: 30px; border-radius: 20px; box-shadow: 0 4px 20px rgba(0,0,0,0.1);">
            <h3 style="color: #2d3748; margin-bottom: 20px;">📦 Export Options</h3>
        </div>
        """, unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("🔍 Filter Data")
            export_year = st.multiselect("Select Years", options=sorted(years, reverse=True), default=[y for y in [2023, 2024] if y in years])
            export_countries = st.multiselect(
                "Select Countries", 
                options=sorted(df_processed['Country Name'].unique()),
                default=['India', 'Mexico', 'China', 'Philippines', 'Pakistan']
            )
            
            if st.button("Generate Custom Export"):
                filtered = df_processed[
                    (df_processed['Year'].isin([int(y) for y in export_year])) &
                    (df_processed['Country Name'].isin(export_countries))
                ][['Country Name', 'Country Code', 'Year', 'Remittance_USD', 'Region', 'Income_Group']]
                
                csv = filtered.to_csv(index=False)
                st.download_button(
                    label="📥 Download CSV",
                    data=csv,
                    file_name=f'remittance_export_{min(export_year)}-{max(export_year)}.csv',
                    mime='text/csv'
                )
        
        with col2:
            st.subheader("📊 Full Dataset")
            st.write("Download the complete processed dataset:")
            
            full_csv = df_processed.to_csv(index=False)
            st.download_button(
                label="📥 Download Full Dataset (CSV)",
                data=full_csv,
                file_name='remittance_world_full.csv',
                mime='text/csv'
            )
            
            st.markdown("---")
            
            st.subheader("📈 Summary Statistics")
            summary = df_processed.groupby('Year')['Remittance_USD'].agg(['sum', 'mean', 'median', 'count']).reset_index()
            summary.columns = ['Year', 'Total', 'Mean', 'Median', 'Countries']
            summary['Total'] = summary['Total'] / 1e9
            
            summary_csv = summary.to_csv(index=False)
            st.download_button(
                label="📥 Download Yearly Summary",
                data=summary_csv,
                file_name='remittance_yearly_summary.csv',
                mime='text/csv'
            )

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; padding: 20px; color: #718096; font-size: 0.9rem;">
    <p>Data Source: World Bank Remittances Database | Built with Streamlit & Plotly</p>
    <p style="font-size: 0.8rem; margin-top: 10px;">
        💡 <strong>Did you know?</strong> Remittances are 3x larger than official development assistance 
        and more stable than foreign direct investment for developing countries.
    </p>
</div>
""", unsafe_allow_html=True)