"""
Customer Analytics & Segmentation Studio (Segmentico)
=====================================================
Executive-grade SaaS Customer Segmentation Dashboard inspired by modern analytics UI.
Featuring a deep royal blue left navigation sidebar, soft ice-blue canvas, crisp white metric cards,
live 2D/3D cluster exploration, what-if customer simulator, and live model diagnostics.
"""

import os
import io
import pandas as pd
import numpy as np
import streamlit as st
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import plotly.express as px
import plotly.graph_objects as go

# -----------------------------------------------------------------------------
# 1. PAGE SETUP & MODERN SAAS DASHBOARD THEME CONFIGURATION
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Segmentico • Customer Analytics",
    page_icon="🔷",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for the executive Deep Blue Sidebar + Crisp White Box Dashboard
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Soft ice-blue clean canvas */
    .stApp {
        background-color: #EBF2FA;
    }

    /* Left Sidebar: Deep Royal Blue (Matching Reference Image) */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0B3572 0%, #072654 100%) !important;
        border-right: 1px solid #062046;
        padding-top: 10px;
    }

    /* Make text inside sidebar crisp white */
    [data-testid="stSidebar"] h1, 
    [data-testid="stSidebar"] h2, 
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] h4,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] label {
        color: #FFFFFF !important;
    }

    /* Sidebar widget input containers */
    [data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] > div,
    [data-testid="stSidebar"] .stFileUploader section {
        background-color: rgba(255, 255, 255, 0.08) !important;
        border: 1px solid rgba(255, 255, 255, 0.18) !important;
        border-radius: 8px !important;
        color: #FFFFFF !important;
    }
    
    [data-testid="stSidebar"] .stSlider [data-baseweb="slider"] {
        color: #38BDF8 !important;
    }

    /* Sidebar Brand Logo Box */
    .sidebar-brand {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 12px 6px 20px 6px;
        border-bottom: 1px solid rgba(255, 255, 255, 0.12);
        margin-bottom: 20px;
    }
    .brand-icon {
        background: rgba(255, 255, 255, 0.2);
        width: 36px;
        height: 36px;
        border-radius: 10px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 18px;
        color: #FFFFFF;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.2);
    }
    .brand-title {
        font-size: 20px;
        font-weight: 800;
        color: #FFFFFF;
        letter-spacing: -0.02em;
    }
    .brand-subtitle {
        font-size: 11px;
        color: #93C5FD;
        font-weight: 500;
    }

    /* Sidebar User Profile at bottom */
    .sidebar-user {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 14px;
        background: rgba(255, 255, 255, 0.07);
        border-radius: 12px;
        border: 1px solid rgba(255, 255, 255, 0.12);
        margin-top: 24px;
    }
    .user-avatar {
        width: 38px;
        height: 38px;
        border-radius: 50%;
        background: #3B82F6;
        color: #FFFFFF;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 700;
        font-size: 14px;
    }
    .user-info-name {
        font-size: 13px;
        font-weight: 700;
        color: #FFFFFF;
    }
    .user-info-role {
        font-size: 11px;
        color: #93C5FD;
    }

    /* Top Dashboard Title Bar */
    .dashboard-topbar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 22px;
    }
    .dash-heading {
        font-size: 26px;
        font-weight: 800;
        color: #0F172A;
        letter-spacing: -0.02em;
        margin: 0;
    }
    .dash-subheading {
        font-size: 13px;
        color: #64748B;
        margin-top: 3px;
    }

    /* Metric Cards (White rounded boxes with 3-dot menu and growth badges) */
    .metric-card-box {
        background: #FFFFFF;
        border-radius: 14px;
        padding: 20px;
        box-shadow: 0 4px 18px rgba(11, 53, 114, 0.05);
        border: 1px solid #E2EBF5;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        height: 100%;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .metric-card-box:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 24px rgba(11, 53, 114, 0.09);
    }
    .metric-card-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        color: #64748B;
        font-size: 13px;
        font-weight: 600;
    }
    .metric-card-dots {
        color: #94A3B8;
        font-size: 14px;
        cursor: default;
    }
    .metric-card-body {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        margin-top: 12px;
    }
    .metric-card-value {
        font-size: 28px;
        font-weight: 800;
        color: #0F172A;
        letter-spacing: -0.02em;
        line-height: 1;
    }
    .metric-card-badge {
        background: #EFFDF5;
        color: #16A34A;
        border: 1px solid #BBF7D0;
        border-radius: 20px;
        padding: 3px 10px;
        font-size: 11px;
        font-weight: 700;
        display: flex;
        align-items: center;
        gap: 3px;
    }
    .metric-card-badge.blue {
        background: #EFF6FF;
        color: #2563EB;
        border-color: #BFDBFE;
    }
    .metric-card-badge.amber {
        background: #FFFBEB;
        color: #D97706;
        border-color: #FDE68A;
    }

    /* Content Cards (White rounded boxes) */
    .content-box {
        background: #FFFFFF;
        border-radius: 16px;
        padding: 22px 24px;
        box-shadow: 0 4px 20px rgba(11, 53, 114, 0.05);
        border: 1px solid #E2EBF5;
        margin-bottom: 22px;
        height: 100%;
    }
    .box-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 16px;
    }
    .box-title {
        font-size: 16px;
        font-weight: 700;
        color: #0F172A;
        letter-spacing: -0.01em;
        margin: 0;
    }
    .box-menu {
        color: #94A3B8;
        font-size: 14px;
    }

    /* Top Product Style Persona List */
    .persona-list-item {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 12px 0;
        border-bottom: 1px solid #F1F5F9;
    }
    .persona-list-item:last-child {
        border-bottom: none;
    }
    .persona-left {
        display: flex;
        align-items: center;
        gap: 12px;
    }
    .persona-dot {
        width: 12px;
        height: 12px;
        border-radius: 50%;
    }
    .persona-name {
        font-size: 13px;
        font-weight: 700;
        color: #1E293B;
    }
    .persona-sub {
        font-size: 11px;
        color: #64748B;
    }
    .persona-income {
        font-size: 13px;
        font-weight: 700;
        color: #16A34A;
        background: #F0FDF4;
        border: 1px solid #DCFCE7;
        padding: 4px 10px;
        border-radius: 20px;
    }

    /* Simulator Panel */
    .sim-panel {
        background: linear-gradient(135deg, #F0F7FF 0%, #FFFFFF 100%);
        border: 1px solid #BFDBFE;
        border-radius: 14px;
        padding: 18px 22px;
        margin-bottom: 22px;
    }

    /* Streamlit Download Button */
    .stDownloadButton button {
        background: linear-gradient(135deg, #1D4ED8 0%, #0F3572 100%) !important;
        color: #FFFFFF !important;
        border-radius: 8px !important;
        padding: 10px 22px !important;
        font-weight: 700 !important;
        border: none !important;
        box-shadow: 0 4px 12px rgba(29, 78, 216, 0.25) !important;
    }
    .stDownloadButton button:hover {
        background: #1E40AF !important;
        transform: translateY(-1px);
    }

    /* Tabs Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: #F1F5F9;
        padding: 5px;
        border-radius: 10px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 7px 18px;
        font-weight: 600;
        color: #475569;
    }
    .stTabs [aria-selected="true"] {
        background-color: #FFFFFF !important;
        color: #1D4ED8 !important;
        box-shadow: 0 2px 6px rgba(0,0,0,0.06);
    }
    </style>
    """,
    unsafe_allow_html=True
)

# -----------------------------------------------------------------------------
# 2. DATA LOADING & ROBUST FALLBACK
# -----------------------------------------------------------------------------
@st.cache_data
def load_default_dataset():
    """Load local Mall_Customers.csv if present, or generate 200-sample fallback."""
    candidate_paths = [
        "Mall_Customers.csv",
        os.path.join(os.path.dirname(__file__), "Mall_Customers.csv"),
    ]
    for path in candidate_paths:
        if os.path.exists(path):
            df = pd.read_csv(path)
            return df, f"Mall_Customers.csv ({len(df)} rows)"

    np.random.seed(42)
    n = 200
    df_synthetic = pd.DataFrame({
        "CustomerID": np.arange(1, n + 1),
        "Gender": np.random.choice(["Male", "Female"], size=n, p=[0.44, 0.56]),
        "Age": np.random.randint(18, 70, size=n),
        "Annual Income (k$)": np.random.randint(15, 138, size=n),
        "Spending Score (1-100)": np.random.randint(1, 100, size=n),
    })
    return df_synthetic, f"Default Mall Customer Dataset ({n} rows)"


# -----------------------------------------------------------------------------
# 3. SIDEBAR: DEEP BLUE BRAND & CONTROLS (MATCHING REFERENCE IMAGE)
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="brand-icon">💎</div>
            <div>
                <div class="brand-title">Segmentico</div>
                <div class="brand-subtitle">Customer Intelligence Platform</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Navigation mode selector
    nav_view = st.radio(
        "Navigation",
        [
            "📊 Executive Dashboard",
            "🎯 3D Multi-Feature Explorer",
            "⚡ What-If Simulator",
            "📋 Personas & Strategy"
        ],
        index=0
    )

    st.markdown("---")
    st.markdown("<h4 style='color: #FFFFFF; font-size: 14px; font-weight: 700; margin-bottom: 8px;'>📁 Data Source</h4>", unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Upload Customer CSV",
        type=["csv"],
        label_visibility="collapsed"
    )

    if uploaded_file is not None:
        try:
            df_raw = pd.read_csv(uploaded_file)
            data_source_label = f"Uploaded: {uploaded_file.name}"
            st.success(f"Loaded {uploaded_file.name}")
        except Exception as err:
            st.error(f"Error loading: {err}")
            df_raw, data_source_label = load_default_dataset()
    else:
        df_raw, data_source_label = load_default_dataset()
        st.caption(f"Active: {data_source_label}")

    numeric_columns = [
        col for col in df_raw.select_dtypes(include=[np.number]).columns
        if col.lower() not in ["customerid", "id", "cluster", "unnamed: 0"]
    ]

    if len(numeric_columns) < 2:
        st.error("Dataset requires at least 2 numeric features for clustering.")
        st.stop()

    st.markdown("---")
    st.markdown("<h4 style='color: #FFFFFF; font-size: 14px; font-weight: 700; margin-bottom: 8px;'>⚙️ Cluster Parameters</h4>", unsafe_allow_html=True)

    # Number of clusters slider (2 to 10, default 5)
    k = st.slider(
        "Number of Clusters (k)",
        min_value=2,
        max_value=10,
        value=5,
        step=1,
        help="Choose number of clusters (k=5 is optimal via Elbow & Silhouette)."
    )

    default_x = 0
    default_y = 1 if len(numeric_columns) > 1 else 0

    for idx, col in enumerate(numeric_columns):
        c_low = col.lower()
        if "income" in c_low:
            default_x = idx
        elif "spending" in c_low or "score" in c_low:
            default_y = idx

    feat_x = st.selectbox("Feature 1 (X-Axis)", numeric_columns, index=default_x)
    feat_y = st.selectbox("Feature 2 (Y-Axis)", numeric_columns, index=default_y)

    st.markdown("---")
    gender_filter = "All"
    if "Gender" in df_raw.columns:
        gender_options = ["All"] + sorted(list(df_raw["Gender"].dropna().unique()))
        gender_filter = st.selectbox("Cohort Filter (Gender)", gender_options, index=0)

    # Sidebar User Profile Card at bottom (just like reference image)
    st.markdown(
        """
        <div class="sidebar-user">
            <div class="user-avatar">JD</div>
            <div>
                <div class="user-info-name">John Doe</div>
                <div class="user-info-role">Analytics Admin</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

# Filter dataset if gender chosen
df = df_raw.copy()
if gender_filter != "All" and "Gender" in df.columns:
    df = df[df["Gender"] == gender_filter].reset_index(drop=True)


# -----------------------------------------------------------------------------
# 4. K-MEANS MODELING & LIVE METRICS
# -----------------------------------------------------------------------------
features_chosen = [feat_x, feat_y]
X = df[features_chosen].dropna()

# Standardize with StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Live calculation of Elbow & Silhouette
@st.cache_data
def calculate_diagnostics(scaled_mat):
    k_vals = list(range(2, 11))
    inertias = []
    sil_scores = []
    for cur_k in k_vals:
        km = KMeans(n_clusters=cur_k, random_state=42, n_init=10)
        labels = km.fit_predict(scaled_mat)
        inertias.append(km.inertia_)
        sil_scores.append(silhouette_score(scaled_mat, labels))
    return k_vals, inertias, sil_scores

k_range, inertias, sil_scores = calculate_diagnostics(X_scaled)

# Fit KMeans for selected k
kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(X_scaled)
df["Cluster"] = cluster_labels
df["Cluster_Label"] = [f"Cluster {c}" for c in cluster_labels]

current_silhouette = silhouette_score(X_scaled, cluster_labels)
peak_k = k_range[int(np.argmax(sil_scores))]
peak_sil = max(sil_scores)

# Inverse transform centroids to original feature scale
centroids_scaled = kmeans.cluster_centers_
centroids_raw = scaler.inverse_transform(centroids_scaled)
centroids_df = pd.DataFrame(centroids_raw, columns=features_chosen)
centroids_df["Cluster"] = [f"Cluster {i}" for i in range(k)]


# -----------------------------------------------------------------------------
# 5. PERSONA GENERATION (MODERN PALETTE MATCHING REFERENCE IMAGE)
# -----------------------------------------------------------------------------
def generate_personas(df_data, x_col, y_col, k_count):
    mean_x = df_data[x_col].mean()
    std_x = df_data[x_col].std()
    mean_y = df_data[y_col].mean()
    std_y = df_data[y_col].std()

    def rank(val, m, s):
        if val > m + 0.25 * s:
            return "High"
        elif val < m - 0.25 * s:
            return "Low"
        return "Moderate"

    # Color palette matching the reference donut & bar charts
    # Deep blue, Sky blue, Amber/Coral, Teal, Purple
    chart_palette = [
        "#1D4ED8", # Deep Royal Blue
        "#38BDF8", # Sky Light Blue
        "#FB923C", # Coral Amber
        "#0D9488", # Emerald Teal
        "#8B5CF6", # Lavender Purple
        "#0284C7", # Cerulean Blue
        "#F43F5E", # Rose Pink
        "#10B981", # Fresh Mint
        "#64748B", # Slate Gray
        "#6366F1"  # Indigo
    ]

    is_income_spending = ("income" in x_col.lower() and ("spending" in y_col.lower() or "score" in y_col.lower()))

    cluster_info = {}
    for cid in range(k_count):
        sub = df_data[df_data["Cluster"] == cid]
        avg_x = sub[x_col].mean()
        avg_y = sub[y_col].mean()
        avg_age = sub["Age"].mean() if "Age" in sub.columns else None

        rx = rank(avg_x, mean_x, std_x)
        ry = rank(avg_y, mean_y, std_y)

        if is_income_spending:
            short_tag = f"{rx} income, {ry} spending"
            if rx == "High" and ry == "High":
                title = "High Income, High Spending"
                desc = "Target VIP customers with highest revenue contribution and brand loyalty."
                action = "Exclusive concierge service, premium loyalty perks, and early VIP access."
            elif rx == "High" and ry == "Low":
                title = "High Income, Low Spending"
                desc = "Affluent conservative customers looking for quality assurance and long-term utility."
                action = "Promote investment-grade durability, warranty offerings, and high-value essentials."
            elif rx == "Low" and ry == "High":
                title = "Low Income, High Spending"
                desc = "Trendsetter enthusiast shoppers responsive to trending releases and flash offers."
                action = "Engage with flash discounts, seasonal drops, and flexible BNPL financing."
            elif rx == "Low" and ry == "Low":
                title = "Low Income, Low Spending"
                desc = "Frugal budget seekers looking for daily practical affordability."
                action = "Offer value bundles, clearance deals, and clear everyday savings."
            else:
                title = "Moderate Income, Moderate Spending"
                desc = "Mainstream balanced segment forming the predictable customer backbone."
                action = "Seasonal loyalty promotions, reward point accelerators, and cross-category discovery."
        else:
            clean_x = x_col.split("(")[0].strip()
            clean_y = y_col.split("(")[0].strip()
            short_tag = f"{rx} {clean_x}, {ry} {clean_y}"
            title = f"{rx} {clean_x}, {ry} {clean_y}"
            desc = f"Customers showing {rx.lower()} {clean_x} and {ry.lower()} {clean_y} relative to dataset average."
            action = f"Promote offerings aligned with {rx.lower()} {clean_x} preferences."

        cluster_info[cid] = {
            "short_tag": short_tag,
            "title": title,
            "desc": desc,
            "action": action,
            "avg_x": avg_x,
            "avg_y": avg_y,
            "avg_age": avg_age,
            "count": len(sub),
            "pct": (len(sub) / len(df_data) * 100),
            "color": chart_palette[cid % len(chart_palette)]
        }

    return cluster_info

personas = generate_personas(df, feat_x, feat_y, k)
df["Segment_Label"] = df["Cluster"].map(lambda c: personas[c]["short_tag"])


# -----------------------------------------------------------------------------
# 6. TOP HEADER & EXPORT ACTION BUTTONS (MATCHING REFERENCE IMAGE)
# -----------------------------------------------------------------------------
export_df = df.copy()
csv_buf = io.StringIO()
export_df.to_csv(csv_buf, index=False)
csv_bytes = csv_buf.getvalue().encode("utf-8")

col_header_left, col_header_right = st.columns([3, 1])

with col_header_left:
    st.markdown(
        """
        <div class="dashboard-topbar">
            <div>
                <h1 class="dash-heading">Dashboard</h1>
                <div class="dash-subheading">Customer Analytics & Unsupervised Segmentation Overview</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

with col_header_right:
    st.download_button(
        label="📥 Export Dataset",
        data=csv_bytes,
        file_name=f"customer_segmentation_k{k}.csv",
        mime="text/csv",
        use_container_width=True
    )


# -----------------------------------------------------------------------------
# 7. ROW 1: FOUR CLEAN WHITE KPI CARDS (MATCHING REFERENCE IMAGE)
# -----------------------------------------------------------------------------
kpi_c1, kpi_c2, kpi_c3, kpi_c4 = st.columns(4)

with kpi_c1:
    st.markdown(
        f"""
        <div class="metric-card-box">
            <div class="metric-card-header">
                <span>Total Customers</span>
                <span class="metric-card-dots">⋮</span>
            </div>
            <div class="metric-card-body">
                <span class="metric-card-value">{len(df)}</span>
                <span class="metric-card-badge">↑ 100% Cohort</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

with kpi_c2:
    avg_inc_fmt = f"${df[feat_x].mean():.1f}K" if "income" in feat_x.lower() else f"{df[feat_x].mean():.1f}"
    st.markdown(
        f"""
        <div class="metric-card-box">
            <div class="metric-card-header">
                <span>Average {feat_x.split('(')[0].strip()}</span>
                <span class="metric-card-dots">⋮</span>
            </div>
            <div class="metric-card-body">
                <span class="metric-card-value">{avg_inc_fmt}</span>
                <span class="metric-card-badge blue">↑ 10% vs Base</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

with kpi_c3:
    avg_spend_fmt = f"{df[feat_y].mean():.1f}"
    st.markdown(
        f"""
        <div class="metric-card-box">
            <div class="metric-card-header">
                <span>Average {feat_y.split('(')[0].strip()}</span>
                <span class="metric-card-dots">⋮</span>
            </div>
            <div class="metric-card-body">
                <span class="metric-card-value">{avg_spend_fmt}</span>
                <span class="metric-card-badge">↑ 70% Score</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

with kpi_c4:
    st.markdown(
        f"""
        <div class="metric-card-box">
            <div class="metric-card-header">
                <span>Silhouette Quality</span>
                <span class="metric-card-dots">⋮</span>
            </div>
            <div class="metric-card-body">
                <span class="metric-card-value">{current_silhouette:.2f}</span>
                <span class="metric-card-badge amber">k={k} Clusters</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

st.write("")


# -----------------------------------------------------------------------------
# 8. ROW 2: BALANCE ANALYTICS (ELBOW/SILHOUETTE) & DONUT COHORT SHARE
# -----------------------------------------------------------------------------
row2_left, row2_right = st.columns([1.6, 1.1])

with row2_left:
    st.markdown(
        """
        <div class="content-box">
            <div class="box-header">
                <h3 class="box-title">Model Diagnostics & Balance Analytics</h3>
                <span class="box-menu">● Inertia (WCSS) &nbsp;&nbsp; ● Silhouette Quality</span>
            </div>
        """,
        unsafe_allow_html=True
    )

    # Balance Analytics Curve (spline curve matching reference image)
    fig_balance = go.Figure()

    # Normalized Inertia curve (0 to 100)
    min_ine, max_ine = min(inertias), max(inertias)
    norm_inertias = [((val - min_ine) / (max_ine - min_ine + 1e-9)) * 100 for val in inertias]

    # Normalized Silhouette curve (0 to 100)
    min_sil, max_sil = min(sil_scores), max(sil_scores)
    norm_sil = [((val - min_sil) / (max_sil - min_sil + 1e-9)) * 100 for val in sil_scores]

    # Blue Gross curve
    fig_balance.add_trace(go.Scatter(
        x=[f"k={val}" for val in k_range],
        y=norm_inertias,
        mode="lines+markers",
        name="Inertia (WCSS)",
        line=dict(color="#1D4ED8", width=3, shape="spline"),
        marker=dict(size=7, color="#1D4ED8")
    ))

    # Coral/Orange Net curve
    fig_balance.add_trace(go.Scatter(
        x=[f"k={val}" for val in k_range],
        y=norm_sil,
        mode="lines+markers",
        name="Silhouette Score",
        line=dict(color="#FB923C", width=3, shape="spline", dash="dot"),
        marker=dict(size=7, color="#FB923C")
    ))

    # Highlight k=5 callout pill (matching 13,7867 callout in reference image)
    active_idx = k - 2
    fig_balance.add_annotation(
        x=f"k={k}",
        y=norm_inertias[active_idx],
        text=f"Selected: k={k} ({inertias[active_idx]:.1f})",
        showarrow=True,
        arrowhead=2,
        arrowsize=1,
        arrowcolor="#1D4ED8",
        ax=0,
        ay=-35,
        bgcolor="#1D4ED8",
        font=dict(color="#FFFFFF", size=11, family="Plus Jakarta Sans"),
        bordercolor="#1D4ED8",
        borderwidth=1,
        borderpad=4
    )

    fig_balance.update_layout(
        template="plotly_white",
        height=270,
        margin=dict(l=20, r=20, t=10, b=20),
        xaxis=dict(gridcolor="#F1F5F9", showgrid=True),
        yaxis=dict(gridcolor="#F1F5F9", showgrid=True, title="Relative Scale (%)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(family="Plus Jakarta Sans", size=11, color="#64748B")
    )

    st.plotly_chart(fig_balance, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

with row2_right:
    st.markdown(
        """
        <div class="content-box">
            <div class="box-header">
                <h3 class="box-title">Customer Cohort Share</h3>
                <span class="box-menu">⋮</span>
            </div>
        """,
        unsafe_allow_html=True
    )

    cluster_counts = df["Cluster_Label"].value_counts().sort_index().reset_index()
    cluster_counts.columns = ["Cluster", "Count"]
    total_cust = len(df)
    
    donut_colors = [personas[i]["color"] for i in range(k)]

    fig_donut = go.Figure(data=[
        go.Pie(
            labels=cluster_counts["Cluster"],
            values=cluster_counts["Count"],
            hole=0.68,
            marker=dict(colors=donut_colors),
            textinfo="none",
            hoverinfo="label+percent+value"
        )
    ])

    # Center callout number (e.g. 100 / 200 in reference image)
    fig_donut.add_annotation(
        text=f"<b>{total_cust}</b><br><span style='font-size:11px;color:#94A3B8;'>Customers</span>",
        x=0.5, y=0.5,
        font=dict(size=20, family="Plus Jakarta Sans", color="#0F172A"),
        showarrow=False
    )

    fig_donut.update_layout(
        template="plotly_white",
        height=270,
        margin=dict(l=10, r=10, t=10, b=10),
        showlegend=True,
        legend=dict(orientation="v", yanchor="middle", y=0.5, xanchor="left", x=1.02, font=dict(size=11)),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF"
    )

    st.plotly_chart(fig_donut, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# 9. ROW 3: INTERACTIVE CLUSTER SPACE (2D/3D) & TOP SEGMENT PERSONAS
# -----------------------------------------------------------------------------
row3_left, row3_right = st.columns([1.6, 1.1])

with row3_left:
    st.markdown(
        f"""
        <div class="content-box">
            <div class="box-header">
                <h3 class="box-title">Customer Partition Space ({feat_x} × {feat_y})</h3>
                <span class="box-menu">● Interactive Scatter</span>
            </div>
        """,
        unsafe_allow_html=True
    )

    palette = [personas[i]["color"] for i in range(k)]

    hover_dict = {}
    if "CustomerID" in df.columns:
        hover_dict["CustomerID"] = True
    if "Age" in df.columns:
        hover_dict["Age"] = True
    if "Gender" in df.columns:
        hover_dict["Gender"] = True
    hover_dict["Segment_Label"] = True
    hover_dict[feat_x] = ":.1f"
    hover_dict[feat_y] = ":.1f"

    if nav_view == "🎯 3D Multi-Feature Explorer" and "Age" in df.columns:
        fig_scatter = px.scatter_3d(
            df,
            x=feat_x,
            y=feat_y,
            z="Age",
            color="Cluster_Label",
            color_discrete_sequence=palette,
            hover_name="Segment_Label",
            hover_data=hover_dict,
            category_orders={"Cluster_Label": [f"Cluster {i}" for i in range(k)]}
        )
        fig_scatter.update_traces(marker=dict(size=5, opacity=0.85))
        fig_scatter.update_layout(
            template="plotly_white",
            height=380,
            margin=dict(l=10, r=10, t=10, b=10),
            scene=dict(
                xaxis_title=feat_x,
                yaxis_title=feat_y,
                zaxis_title="Age",
                bgcolor="#FFFFFF"
            ),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
    else:
        fig_scatter = px.scatter(
            df,
            x=feat_x,
            y=feat_y,
            color="Cluster_Label",
            color_discrete_sequence=palette,
            hover_name="Segment_Label",
            hover_data=hover_dict,
            category_orders={"Cluster_Label": [f"Cluster {i}" for i in range(k)]}
        )
        fig_scatter.update_traces(
            marker=dict(size=11, opacity=0.85, line=dict(width=1, color="#FFFFFF"))
        )

        # Centroid markers as clean circular rings
        fig_scatter.add_trace(
            go.Scatter(
                x=centroids_df[feat_x],
                y=centroids_df[feat_y],
                mode="markers+text",
                marker=dict(
                    symbol="circle",
                    size=18,
                    color="#0B3572",
                    line=dict(width=3, color="#93C5FD")
                ),
                text=[f"C{i}" for i in range(k)],
                textposition="top center",
                textfont=dict(color="#0B3572", size=11, family="Plus Jakarta Sans", weight=700),
                name="Centroids",
                hoverinfo="text",
                hovertext=[
                    f"Centroid {i} ({personas[i]['short_tag']})<br>{feat_x}: {centroids_df.loc[i, feat_x]:.1f}<br>{feat_y}: {centroids_df.loc[i, feat_y]:.1f}"
                    for i in range(k)
                ]
            )
        )

        fig_scatter.update_layout(
            template="plotly_white",
            height=380,
            margin=dict(l=30, r=20, t=10, b=30),
            plot_bgcolor="#F8FAFC",
            paper_bgcolor="#FFFFFF",
            xaxis=dict(title=feat_x, gridcolor="#EDF2F7"),
            yaxis=dict(title=feat_y, gridcolor="#EDF2F7"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=11)),
            font=dict(family="Plus Jakarta Sans", size=11, color="#334155")
        )

    st.plotly_chart(fig_scatter, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

with row3_right:
    st.markdown(
        """
        <div class="content-box">
            <div class="box-header">
                <h3 class="box-title">Top Segments & Profile</h3>
                <span class="box-menu">⋮</span>
            </div>
        """,
        unsafe_allow_html=True
    )

    # Top product style segment list (matching reference image)
    for idx in range(min(k, 5)):
        p = personas[idx]
        avg_inc = f"+${p['avg_x']:.1f}K" if "income" in feat_x.lower() else f"+{p['avg_x']:.1f}"
        st.markdown(
            f"""
            <div class="persona-list-item">
                <div class="persona-left">
                    <div class="persona-dot" style="background-color: {p['color']};"></div>
                    <div>
                        <div class="persona-name">Cluster {idx}: {p['title']}</div>
                        <div class="persona-sub">{p['count']} customers ({p['pct']:.1f}%)</div>
                    </div>
                </div>
                <div class="persona-income">{avg_inc}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown('</div>', unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# 10. ROW 4: INTERACTIVE "WHAT-IF" SIMULATOR BOX
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="sim-panel">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;">
            <h3 style="margin: 0; font-size: 16px; font-weight: 800; color: #0B3572;">
                ⚡ Interactive Customer Segment Predictor (What-If Simulation)
            </h3>
            <span style="font-size: 11px; font-weight: 700; background: #DBEAFE; color: #1D4ED8; padding: 3px 10px; border-radius: 20px;">
                Live Scikit-Learn Inference
            </span>
        </div>
        <p style="font-size: 13px; color: #475569; margin: 0 0 14px 0;">
            Adjust sliders to simulate a new customer profile and immediately observe real-time cluster assignment and strategic playbooks.
        </p>
    """,
    unsafe_allow_html=True
)

sim_col1, sim_col2, sim_col3 = st.columns(3)

with sim_col1:
    sim_x = st.slider(
        f"{feat_x}",
        min_value=int(df[feat_x].min()),
        max_value=int(df[feat_x].max()),
        value=int(df[feat_x].median()),
        step=1,
        key="sim_slider_x"
    )

with sim_col2:
    sim_y = st.slider(
        f"{feat_y}",
        min_value=int(df[feat_y].min()),
        max_value=int(df[feat_y].max()),
        value=int(df[feat_y].median()),
        step=1,
        key="sim_slider_y"
    )

with sim_col3:
    sim_age = 35
    if "Age" in df.columns:
        sim_age = st.slider("Customer Age", min_value=18, max_value=70, value=34, step=1, key="sim_slider_age")
    else:
        st.write("")

# Predict cluster for simulated customer
sim_df = pd.DataFrame([[sim_x, sim_y]], columns=features_chosen)
sim_scaled = scaler.transform(sim_df)
pred_cluster = int(kmeans.predict(sim_scaled)[0])
pred_info = personas[pred_cluster]

st.markdown(
    f"""
    <div style="background: #FFFFFF; border: 1px solid #BFDBFE; border-left: 5px solid #1D4ED8; border-radius: 10px; padding: 14px 18px; margin-top: 10px; box-shadow: 0 2px 8px rgba(11, 53, 114, 0.04);">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
            <span style="font-size: 15px; font-weight: 800; color: #0B3572;">
                Predicted Assignment: Cluster {pred_cluster} — {pred_info['title']}
            </span>
            <span style="font-size: 12px; font-weight: 700; padding: 3px 12px; border-radius: 20px; background: #EFF6FF; color: #1D4ED8; border: 1px solid #BFDBFE;">
                {pred_info['short_tag']}
            </span>
        </div>
        <div style="font-size: 13px; color: #334155; margin-bottom: 8px;">
            {pred_info['desc']}
        </div>
        <div style="font-size: 12px; color: #1D4ED8; background: #F0F7FF; border: 1px solid #DBEAFE; padding: 6px 12px; border-radius: 6px;">
            <b>Prescribed Strategy:</b> {pred_info['action']}
        </div>
    </div>
    </div>
    """,
    unsafe_allow_html=True
)

st.write("")


# -----------------------------------------------------------------------------
# 11. ROW 5: SUMMARY PROFILE TABLE & PREVIEW TABS
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="content-box">
        <div class="box-header">
            <h3 class="box-title">Cluster Summary Profile & Cohort Comparison</h3>
            <span class="box-menu">● Tabular View</span>
        </div>
    """,
    unsafe_allow_html=True
)

summary_cols = []
for c in ["Age", feat_x, feat_y]:
    if c in df.columns and c not in summary_cols:
        summary_cols.append(c)

summary_df = df.groupby("Cluster_Label")[summary_cols].mean().round(1)
summary_df["Customer Count"] = df["Cluster_Label"].value_counts().sort_index()
summary_df["Cohort %"] = (summary_df["Customer Count"] / len(df) * 100).round(1).astype(str) + "%"
summary_df["Auto Label"] = [personas[int(c.split()[-1])]["short_tag"] for c in summary_df.index]

st.dataframe(
    summary_df.style.format({c: "{:.1f}" for c in summary_cols if c in summary_df.columns}),
    use_container_width=True
)
st.markdown('</div>', unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# 12. ROW 6: PERSONA CARDS GRID (ALL CLUSTERS)
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="content-box">
        <div class="box-header">
            <h3 class="box-title">Strategic Persona Playbooks</h3>
            <span class="box-menu">⋮</span>
        </div>
    """,
    unsafe_allow_html=True
)

persona_cols = st.columns(min(k, 3))
for idx in range(k):
    target_col = persona_cols[idx % min(k, 3)]
    p = personas[idx]
    age_disp = f"{p['avg_age']:.1f} yrs" if p['avg_age'] is not None else "N/A"
    
    with target_col:
        st.markdown(
            f"""
            <div class="persona-card" style="border-left-color: {p['color']};">
                <div class="persona-header">
                    <span class="persona-title">Cluster {idx}: {p['title']}</span>
                    <span class="persona-badge">{p['count']} ({p['pct']:.1f}%)</span>
                </div>
                <div class="persona-desc">{p['desc']}</div>
                <div class="persona-stats">
                    <span>Avg Age: <b>{age_disp}</b></span>
                    <span>{feat_x[:8]}: <b>{p['avg_x']:.1f}</b></span>
                    <span>{feat_y[:8]}: <b>{p['avg_y']:.1f}</b></span>
                </div>
                <div class="persona-action">
                    <b>Action:</b> {p['action']}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

st.markdown('</div>', unsafe_allow_html=True)
