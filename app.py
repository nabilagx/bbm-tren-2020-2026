import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

# =========================================================
# CONFIG
# =========================================================
st.set_page_config(
    page_title="Global Energy Insight Dashboard",
    page_icon="⛽",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

FUEL_FILE = DATA_DIR / "global_fuel_prices_2020_2026 (2).csv"
LPI_FILE = DATA_DIR / "WB_LPI(1).csv"


# =========================================================
# STYLE
# =========================================================
st.markdown(
    """
    <style>
    .main {
        background-color: #F5F7FA;
    }
    .hero {
        padding: 28px 32px;
        border-radius: 24px;
        background: linear-gradient(135deg, #0B132B 0%, #102652 70%);
        color: white;
        margin-bottom: 18px;
        box-shadow: 0 12px 28px rgba(11,19,43,.18);
    }
    .hero h1 {
        font-size: 42px;
        margin-bottom: 8px;
        color: white;
    }
    .hero p {
        color: #E8F2FF;
        font-size: 16px;
    }
    .metric-card {
        background: white;
        padding: 18px 20px;
        border-radius: 18px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 8px 20px rgba(31,41,55,.06);
    }
    .metric-card h3 {
        color: #0B132B;
        margin-bottom: 2px;
        font-size: 26px;
    }
    .metric-card p {
        color: #64748B;
        margin: 0;
        font-size: 13px;
    }
    .section-title {
        color: #0B132B;
        padding-top: 10px;
        margin-bottom: 6px;
    }
    .insight-box {
        background: #FFFFFF;
        border-left: 6px solid #F4A261;
        padding: 16px 18px;
        border-radius: 14px;
        border-top: 1px solid #E2E8F0;
        border-right: 1px solid #E2E8F0;
        border-bottom: 1px solid #E2E8F0;
        margin-top: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# =========================================================
# LOAD & PREPROCESS
# =========================================================
@st.cache_data
def load_data():
    fuel_df = pd.read_csv(FUEL_FILE)
    lpi_df = pd.read_csv(LPI_FILE)

    fuel = fuel_df.copy()
    fuel["date"] = pd.to_datetime(fuel["date"], errors="coerce")
    fuel = fuel.drop_duplicates()
    fuel = fuel.dropna(subset=["date"])
    fuel["year"] = fuel["date"].dt.year
    fuel["month"] = fuel["date"].dt.month
    fuel["year_month"] = fuel["date"].dt.to_period("M").astype(str)

    lpi = lpi_df.copy()

    # Filter LPI overall score 2023: avoid rank/lower bound/upper bound
    lpi_score = lpi[
        (lpi["INDICATOR"] == "LPI_OVR") &
        (lpi["TIME_PERIOD"] == 2023) &
        (lpi["COMP_BREAKDOWN_1_LABEL"] == "Total") &
        (lpi["COMP_BREAKDOWN_2_LABEL"] == "Metric: Score")
    ].copy()

    lpi_score = lpi_score[["REF_AREA_LABEL", "OBS_VALUE"]].rename(
        columns={"REF_AREA_LABEL": "country_lpi", "OBS_VALUE": "lpi_score"}
    ).drop_duplicates()

    fuel["country_lpi"] = fuel["country"]

    country_mapping = {
        "South Korea": "Korea, Rep.",
        "UAE": "United Arab Emirates",
        "Turkey": "Turkiye",
        "Egypt": "Egypt, Arab Rep.",
        "Hong Kong": "Hong Kong SAR, China",
        "Vietnam": "Viet Nam",
        "Russia": "Russian Federation",
        "Iran": "Iran, Islamic Rep.",
        "Czech Republic": "Czechia",
        "Venezuela": "Venezuela, RB"
    }

    fuel["country_lpi"] = fuel["country_lpi"].replace(country_mapping)
    fuel_lpi = fuel.merge(lpi_score, on="country_lpi", how="left")

    return fuel, lpi_score, fuel_lpi


def make_country_lpi_df(fuel_lpi):
    country_lpi_df = fuel_lpi.groupby(
        ["country", "region", "income_level", "subsidy_level"]
    ).agg(
        avg_petrol_price=("petrol_usd_liter", "mean"),
        avg_diesel_price=("diesel_usd_liter", "mean"),
        avg_lpg_price=("lpg_usd_liter", "mean"),
        avg_brent=("brent_crude_usd", "mean"),
        avg_tax=("tax_percentage", "mean"),
        petrol_stability=("petrol_usd_liter", "std"),
        lpi_score=("lpi_score", "first")
    ).reset_index()

    return country_lpi_df.dropna(subset=["lpi_score", "petrol_stability"])


fuel, lpi_score, fuel_lpi = load_data()
country_lpi_df = make_country_lpi_df(fuel_lpi)


# =========================================================
# SIDEBAR FILTERS
# =========================================================
st.sidebar.title("⚙️ Filter Dashboard")

regions = sorted(fuel["region"].dropna().unique())
selected_regions = st.sidebar.multiselect(
    "Pilih Region",
    options=regions,
    default=regions
)

years = sorted(fuel["year"].dropna().unique())
selected_years = st.sidebar.slider(
    "Rentang Tahun",
    min_value=int(min(years)),
    max_value=int(max(years)),
    value=(int(min(years)), int(max(years)))
)

fuel_types = {
    "Petrol": "petrol_usd_liter",
    "Diesel": "diesel_usd_liter",
    "LPG": "lpg_usd_liter"
}
selected_fuel_name = st.sidebar.selectbox(
    "Jenis Bahan Bakar",
    options=list(fuel_types.keys())
)
selected_fuel_col = fuel_types[selected_fuel_name]

subsidy_levels = sorted(fuel["subsidy_level"].dropna().unique())
selected_subsidies = st.sidebar.multiselect(
    "Tingkat Subsidi",
    options=subsidy_levels,
    default=subsidy_levels
)

cluster_k = st.sidebar.slider(
    "Jumlah Cluster K-Means",
    min_value=2,
    max_value=6,
    value=3
)

filtered = fuel[
    (fuel["region"].isin(selected_regions)) &
    (fuel["year"].between(selected_years[0], selected_years[1])) &
    (fuel["subsidy_level"].isin(selected_subsidies))
].copy()

filtered_lpi = fuel_lpi[
    (fuel_lpi["region"].isin(selected_regions)) &
    (fuel_lpi["year"].between(selected_years[0], selected_years[1])) &
    (fuel_lpi["subsidy_level"].isin(selected_subsidies))
].copy()


# =========================================================
# HERO
# =========================================================
st.markdown(
    """
    <div class="hero">
        <h1>🌍 Global Energy Insight Dashboard</h1>
        <p>Dashboard interaktif untuk menganalisis harga BBM global 2020–2026, hubungan Brent Crude, pajak, subsidi, LPI Score, dan segmentasi negara berbasis K-Means.</p>
    </div>
    """,
    unsafe_allow_html=True
)

m1, m2, m3, m4 = st.columns(4)

avg_price = filtered[selected_fuel_col].mean() if not filtered.empty else 0
country_count = filtered["country"].nunique() if not filtered.empty else 0
region_count = filtered["region"].nunique() if not filtered.empty else 0
lpi_count = filtered_lpi.dropna(subset=["lpi_score"])["country"].nunique() if not filtered_lpi.empty else 0

with m1:
    st.metric(f"Rata-rata {selected_fuel_name}", f"${avg_price:.2f}/L")
with m2:
    st.metric("Jumlah Negara", f"{country_count}")
with m3:
    st.metric("Jumlah Region", f"{region_count}")
with m4:
    st.metric("Negara dengan LPI", f"{lpi_count}")


# =========================================================
# TABS
# =========================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈 Tren Global",
    "🔗 Hubungan & Korelasi",
    "🧭 Region & Kebijakan",
    "🚚 LPI Score",
    "🧩 Clustering"
])


# =========================================================
# TAB 1: TREND
# =========================================================
with tab1:
    st.markdown("### 📈 Tren Harga BBM Global")
    monthly_trend = filtered.groupby("year_month")[
        ["petrol_usd_liter", "diesel_usd_liter", "lpg_usd_liter"]
    ].mean().reset_index()

    if not monthly_trend.empty:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=monthly_trend["year_month"], y=monthly_trend["petrol_usd_liter"], mode="lines", name="Petrol"))
        fig.add_trace(go.Scatter(x=monthly_trend["year_month"], y=monthly_trend["diesel_usd_liter"], mode="lines", name="Diesel"))
        fig.add_trace(go.Scatter(x=monthly_trend["year_month"], y=monthly_trend["lpg_usd_liter"], mode="lines", name="LPG"))
        fig.update_layout(
            title="Tren Rata-rata Harga BBM Global",
            xaxis_title="Periode",
            yaxis_title="Harga USD/Liter",
            hovermode="x unified",
            template="plotly_white"
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        """
        <div class="insight-box">
        <b>Insight:</b> Tren digunakan untuk melihat perubahan harga BBM dari waktu ke waktu.
        Fluktuasi dapat berkaitan dengan perubahan harga minyak dunia, kondisi ekonomi global, pajak, dan subsidi.
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# TAB 2: RELATIONSHIP & CORRELATION
# =========================================================
with tab2:
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("### 🔗 Brent Crude vs Harga BBM")
        fig = px.scatter(
            filtered,
            x="brent_crude_usd",
            y=selected_fuel_col,
            trendline="ols",
            color="region",
            title=f"Hubungan Brent Crude dengan Harga {selected_fuel_name}",
            labels={
                "brent_crude_usd": "Brent Crude USD",
                selected_fuel_col: f"Harga {selected_fuel_name} USD/Liter"
            },
            template="plotly_white"
        )
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.markdown("### 🔥 Heatmap Korelasi")
        corr_cols = ["petrol_usd_liter", "diesel_usd_liter", "lpg_usd_liter", "brent_crude_usd", "tax_percentage"]
        corr = filtered[corr_cols].corr()
        fig = px.imshow(
            corr,
            text_auto=".2f",
            color_continuous_scale="YlOrBr",
            title="Korelasi Variabel Utama"
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        """
        <div class="insight-box">
        <b>Insight:</b> Scatter plot membantu melihat pola hubungan antarvariabel,
        sedangkan heatmap menunjukkan kekuatan hubungan antarvariabel numerik.
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# TAB 3: REGION & POLICY
# =========================================================
with tab3:
    st.markdown("### 🧭 Perbandingan Region")
    region_avg = filtered.groupby("region")[selected_fuel_col].mean().reset_index().sort_values(selected_fuel_col, ascending=False)
    fig = px.bar(
        region_avg,
        x="region",
        y=selected_fuel_col,
        title=f"Rata-rata Harga {selected_fuel_name} per Region",
        labels={"region": "Region", selected_fuel_col: f"Harga {selected_fuel_name} USD/Liter"},
        template="plotly_white"
    )
    st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("### 🛡️ Subsidi vs Harga")
        subsidy_avg = filtered.groupby("subsidy_level")[selected_fuel_col].mean().reset_index()
        fig = px.bar(
            subsidy_avg,
            x="subsidy_level",
            y=selected_fuel_col,
            title=f"Harga {selected_fuel_name} Berdasarkan Tingkat Subsidi",
            labels={"subsidy_level": "Tingkat Subsidi", selected_fuel_col: f"Harga {selected_fuel_name} USD/Liter"},
            template="plotly_white"
        )
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.markdown("### 📊 Pajak vs Stabilitas")
        stability_df = filtered.groupby(["country", "region", "subsidy_level"]).agg(
            avg_tax=("tax_percentage", "mean"),
            petrol_stability=("petrol_usd_liter", "std")
        ).reset_index().dropna()

        fig = px.scatter(
            stability_df,
            x="avg_tax",
            y="petrol_stability",
            trendline="ols",
            color="region",
            title="Hubungan Pajak dengan Stabilitas Harga Bensin",
            labels={"avg_tax": "Rata-rata Pajak (%)", "petrol_stability": "Standar Deviasi Harga Bensin"},
            template="plotly_white"
        )
        st.plotly_chart(fig, use_container_width=True)


# =========================================================
# TAB 4: LPI
# =========================================================
with tab4:
    st.markdown("### 🚚 LPI Score dan Harga BBM")
    country_lpi_filtered = make_country_lpi_df(filtered_lpi)

    if country_lpi_filtered.empty:
        st.warning("Data LPI tidak tersedia untuk filter yang dipilih.")
    else:
        fig = px.scatter(
            country_lpi_filtered,
            x="lpi_score",
            y="avg_petrol_price",
            color="region",
            hover_name="country",
            size="avg_tax",
            title="Hubungan LPI Score dengan Rata-rata Harga Petrol",
            labels={"lpi_score": "LPI Score", "avg_petrol_price": "Rata-rata Harga Petrol USD/Liter"},
            template="plotly_white"
        )
        st.plotly_chart(fig, use_container_width=True)

        corr_cols = ["avg_petrol_price", "avg_diesel_price", "avg_lpg_price", "avg_tax", "petrol_stability", "lpi_score"]
        corr = country_lpi_filtered[corr_cols].corr()
        fig = px.imshow(
            corr,
            text_auto=".2f",
            color_continuous_scale="YlGnBu",
            title="Heatmap Korelasi Setelah Penambahan LPI Score"
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        """
        <div class="insight-box">
        <b>Insight:</b> LPI Score digunakan sebagai variabel eksternal untuk melihat keterkaitan performa logistik
        dengan harga BBM. Interpretasi tetap dilakukan secara hati-hati karena korelasi tidak selalu berarti sebab-akibat.
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# TAB 5: CLUSTERING
# =========================================================
with tab5:
    st.markdown("### 🧩 K-Means Clustering Negara")

    cluster_df = make_country_lpi_df(filtered_lpi)

    if cluster_df.empty or cluster_df.shape[0] < cluster_k:
        st.warning("Data tidak cukup untuk clustering pada filter yang dipilih.")
    else:
        subsidy_mapping = {"Low": 1, "Medium": 2, "High": 3}
        cluster_df["subsidy_score"] = cluster_df["subsidy_level"].map(subsidy_mapping)

        cluster_features = [
            "avg_petrol_price",
            "avg_diesel_price",
            "avg_tax",
            "petrol_stability",
            "subsidy_score",
            "lpi_score"
        ]

        cluster_data = cluster_df[cluster_features].dropna()

        scaler = StandardScaler()
        cluster_scaled = scaler.fit_transform(cluster_data)

        kmeans = KMeans(n_clusters=cluster_k, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(cluster_scaled)

        pca = PCA(n_components=2)
        pca_result = pca.fit_transform(cluster_scaled)

        cluster_plot = cluster_df.loc[cluster_data.index].copy()
        cluster_plot["cluster"] = clusters.astype(str)
        cluster_plot["PCA1"] = pca_result[:, 0]
        cluster_plot["PCA2"] = pca_result[:, 1]

        sil = silhouette_score(cluster_scaled, clusters) if cluster_k > 1 else np.nan

        st.metric("Silhouette Score", f"{sil:.3f}")

        fig = px.scatter(
            cluster_plot,
            x="PCA1",
            y="PCA2",
            color="cluster",
            hover_name="country",
            title="Visualisasi Clustering Negara dengan PCA",
            labels={"cluster": "Cluster"},
            template="plotly_white"
        )
        st.plotly_chart(fig, use_container_width=True)

        cluster_summary = cluster_plot.groupby("cluster")[
            ["avg_petrol_price", "avg_diesel_price", "avg_tax", "petrol_stability", "subsidy_score", "lpi_score"]
        ].mean().round(3)

        st.markdown("### Ringkasan Karakteristik Cluster")
        st.dataframe(cluster_summary, use_container_width=True)

        st.markdown("### Daftar Negara per Cluster")
        st.dataframe(cluster_plot[["country", "region", "subsidy_level", "avg_petrol_price", "avg_tax", "lpi_score", "cluster"]], use_container_width=True)


# =========================================================
# FOOTER
# =========================================================
st.markdown("---")
st.caption("Kelompok 9 — Visualisasi dan Interpretasi Data | Global Energy Insight")