import streamlit as st

# Compatibilidade: geemap 0.32.x ainda importa display de IPython.core.display,
# mas IPython 9.x expõe essa função em IPython.display.
try:
    import IPython.core.display as ipython_core_display
    from IPython.display import display as ipython_display

    if not hasattr(ipython_core_display, "display"):
        ipython_core_display.display = ipython_display
except Exception:
    pass

import geemap
import ee
import pandas as pd
import json
import tempfile
import os
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
from datetime import date, datetime, timedelta
import scipy.stats as stats
from io import BytesIO
import zipfile
import requests
import folium
from shapely.geometry import Point, shape
from streamlit_folium import st_folium

# Configuração da página
st.set_page_config(
    layout='wide',
    page_title="🌊 Análise de Água - Bacia do Pericumã",
    page_icon="🌊"
)

# Configuração para deploy
if not os.path.exists('assets'):
    os.makedirs('assets')

# ===================== SEDES MUNICIPAIS (COORDENADAS DIRETAS) =====================
SEDES_MUNICIPAIS = [
    {"nome": "Sede 1", "latitude": -2.462063, "longitude": -44.78573},
    {"nome": "Sede 2", "latitude": -2.191314, "longitude": -44.831844},
    {"nome": "Sede 3", "latitude": -2.135077, "longitude": -44.597746},
    {"nome": "Sede 4", "latitude": -3.0984, "longitude": -45.036429},
    {"nome": "Sede 5", "latitude": -2.064224, "longitude": -44.785756},
    {"nome": "Sede 6", "latitude": -2.997478, "longitude": -45.003235},
    {"nome": "Sede 7", "latitude": -2.647774, "longitude": -44.904464},
    {"nome": "Sede 8", "latitude": -2.968115, "longitude": -45.346454},
    {"nome": "Sede 9", "latitude": -2.573055, "longitude": -44.850291},
    {"nome": "Sede 10", "latitude": -2.522741, "longitude": -45.083927},
    {"nome": "Sede 11", "latitude": -2.595531, "longitude": -45.371302},
    {"nome": "Sede 12", "latitude": -2.697008, "longitude": -44.828345},
    {"nome": "Sede 13", "latitude": -2.890731, "longitude": -44.886905},
    {"nome": "Sede 14", "latitude": -3.214563, "longitude": -45.001307}
]

# ===================== ESTAÇÕES DA ANA =====================
ESTACOES_ANA = [
    {"codigo": "245.010", "nome": "PINHEIRO", "latitude": -2.5200, "longitude": -45.0800, "tipo": "Pluviométrica"},
    {"codigo": "479.100", "nome": "PORTO FRANCO", "latitude": -2.7500, "longitude": -44.8500, "tipo": "Fluviométrica"},
    {"codigo": "479.200", "nome": "FAZENDA BARREIRINHA", "latitude": -2.9000, "longitude": -44.6000, "tipo": "Fluviométrica"},
    {"codigo": "479.300", "nome": "PONTE DO PERICUMÃ", "latitude": -3.0000, "longitude": -44.5000, "tipo": "Fluviométrica"},
    {"codigo": "470.000", "nome": "SANTA HELENA", "latitude": -2.7494, "longitude": -44.8506, "tipo": "Pluviométrica"},
    {"codigo": "242.000", "nome": "VIANA", "latitude": -3.2039, "longitude": -44.9968, "tipo": "Pluviométrica"},
    {"codigo": "478.000", "nome": "SÃO BENTO", "latitude": -2.7017, "longitude": -44.8405, "tipo": "Fluviométrica"},
    {"codigo": "245.020", "nome": "PALMEIRÂNDIA", "latitude": -2.6461, "longitude": -44.8967, "tipo": "Pluviométrica"},
    {"codigo": "479.400", "nome": "PERI MIRIM", "latitude": -2.5778, "longitude": -44.8547, "tipo": "Fluviométrica"},
    {"codigo": "245.030", "nome": "MIRINZAL", "latitude": -2.0671, "longitude": -44.7827, "tipo": "Pluviométrica"},
    {"codigo": "245.040", "nome": "CENTRAL DO MARANHÃO", "latitude": -2.1968, "longitude": -44.8295, "tipo": "Pluviométrica"},
    {"codigo": "245.050", "nome": "GUIMARÃES", "latitude": -2.1332, "longitude": -44.6023, "tipo": "Pluviométrica"}
]

# Inicialização do Earth Engine
DEFAULT_EE_PROJECT = 'ee-brunamaiiia'

def get_config_value(name, default=None):
    value = os.getenv(name)
    if value:
        return value
    try:
        value = st.secrets.get(name)
    except Exception:
        value = None
    return value or default

def show_earth_engine_error(project, error):
    st.sidebar.error("❌ Earth Engine não inicializou")
    st.error(f"Acesso negado ao projeto: {project}")
    with st.expander("Detalhes do erro"):
        st.code(str(error))

def sync_geemap_earthengine_credentials():
    if not hasattr(ee.data, "_credentials"):
        try:
            ee.data._credentials = ee.data.get_persistent_credentials()
        except Exception:
            ee.data._credentials = object()

def initialize_earth_engine():
    project = get_config_value('EE_PROJECT', DEFAULT_EE_PROJECT)
    try:
        ee.Initialize(project=project)
        sync_geemap_earthengine_credentials()
        st.sidebar.success(f"✅ Earth Engine inicializado ({project})")
        return True
    except Exception as user_error:
        try:
            if 'EE_SERVICE_ACCOUNT' in st.secrets and 'EE_PRIVATE_KEY' in st.secrets:
                service_account = st.secrets['EE_SERVICE_ACCOUNT']
                private_key = st.secrets['EE_PRIVATE_KEY']
                credentials = ee.ServiceAccountCredentials(service_account, key_data=private_key)
                ee.Initialize(credentials, project=project)
                sync_geemap_earthengine_credentials()
                st.sidebar.success(f"✅ Earth Engine inicializado por Service Account ({project})")
                return True
            else:
                show_earth_engine_error(project, user_error)
                return False
        except Exception as e:
            show_earth_engine_error(project, f"{user_error}\n\nService Account: {e}")
            return False

ee_initialized = initialize_earth_engine()
if not ee_initialized:
    st.stop()

# ===================== FUNÇÃO PARA OBTER DADOS DE PRECIPITAÇÃO ANUAL =====================
def get_annual_precipitation(years, geometry):
    """
    Obtém precipitação anual média para a bacia a partir do GPM
    """
    precipitation_data = []
    
    for year in years:
        try:
            start_date = f"{year}-01-01"
            end_date = f"{year}-12-31"
            
            collection = ee.ImageCollection("NASA/GPM_L3/IMERG_V07") \
                .select("precipitation") \
                .filterDate(start_date, end_date)
            
            annual_precip = collection.sum()
            
            stats = annual_precip.reduceRegion(
                reducer=ee.Reducer.mean(),
                geometry=geometry,
                scale=11132,
                maxPixels=1e13,
                bestEffort=True
            )
            
            precip_mm = stats.get("precipitation").getInfo()
            precipitation_data.append({"Ano": year, "Precipitação Anual (mm)": precip_mm if precip_mm else 0})
            
        except Exception as e:
            precipitation_data.append({"Ano": year, "Precipitação Anual (mm)": 0})
    
    return pd.DataFrame(precipitation_data)

# ===================== FUNÇÃO PARA CRIAR GRÁFICO DE DISPERSÃO =====================
def create_precipitation_water_scatter(df_water, df_precip, correlation_method='Pearson'):
    """
    Cria gráfico de dispersão relacionando precipitação anual e área de água
    """
    df_merged = pd.merge(df_water, df_precip, on="Ano")
    
    x = df_merged["Precipitação Anual (mm)"].values
    y = df_merged["Área de Água (km²)"].values
    
    if len(x) >= 2:
        if correlation_method == 'Pearson':
            corr, p_value = stats.pearsonr(x, y)
        elif correlation_method == 'Spearman':
            corr, p_value = stats.spearmanr(x, y)
        else:
            corr, p_value = stats.kendalltau(x, y)
        
        z = np.polyfit(x, y, 1)
        p = np.poly1d(z)
        x_line = np.linspace(min(x), max(x), 100)
        y_line = p(x_line)
        
        abs_corr = abs(corr)
        if abs_corr >= 0.7:
            strength = "Forte"
            corr_color = "#10B981"
        elif abs_corr >= 0.3:
            strength = "Moderada"
            corr_color = "#F59E0B"
        else:
            strength = "Fraca"
            corr_color = "#EF4444"
        
        direction = "positiva" if corr > 0 else "negativa"
    else:
        corr, p_value, strength, direction, corr_color, x_line, y_line = 0, 1, "Insuficiente", "insuficiente", "#6B7280", [], []
    
    fig_scatter = go.Figure()
    
    fig_scatter.add_trace(go.Scatter(
        x=df_merged["Precipitação Anual (mm)"],
        y=df_merged["Área de Água (km²)"],
        mode='markers',
        name='Dados',
        marker=dict(
            size=12,
            color=df_merged["Ano"],
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(title="Ano"),
            line=dict(width=1, color='white')
        ),
        text=df_merged["Ano"],
        hovertemplate='<b>Ano: %{text}</b><br>Precipitação: %{x:.0f} mm<br>Área de Água: %{y:.1f} km²<extra></extra>'
    ))
    
    if len(x_line) > 0:
        fig_scatter.add_trace(go.Scatter(
            x=x_line,
            y=y_line,
            mode='lines',
            name=f'Tendência (r = {corr:.3f})',
            line=dict(color=corr_color, width=2, dash='dash')
        ))
    
    fig_scatter.update_layout(
        template="plotly_white",
        title=dict(
            text=f"Relação entre Precipitação Anual e Área de Água",
            font=dict(size=14, weight='bold'),
            x=0.5,
            xanchor='center'
        ),
        xaxis_title="Precipitação Anual (mm)",
        yaxis_title="Área de Água (km²)",
        hovermode="closest",
        height=450,
        margin=dict(l=10, r=10, t=50, b=10),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)'
    )
    
    fig_scatter.update_xaxes(showgrid=True, gridcolor="#E5EAF2")
    fig_scatter.update_yaxes(showgrid=True, gridcolor="#E5EAF2", zeroline=False)
    
    return fig_scatter, df_merged, corr, p_value, strength, direction

# ===================== FUNÇÃO PARA ADICIONAR SEDES MUNICIPAIS (DESIGN MELHORADO) =====================
def add_municipalities_to_map(map_obj, sedes):
    """
    Adiciona sedes municipais ao mapa com design diferenciado
    """
    for sede in sedes:
        try:
            # Camada 1: Halo de brilho externo
            folium.CircleMarker(
                location=[sede["latitude"], sede["longitude"]],
                radius=10,
                color="#F59E0B",
                weight=2,
                fill=False,
                opacity=0.4
            ).add_to(map_obj)
            
            # Camada 2: Círculo principal
            folium.CircleMarker(
                location=[sede["latitude"], sede["longitude"]],
                radius=6,
                color="#FFFFFF",
                weight=2.5,
                fill=True,
                fill_color="#DC2626",
                fill_opacity=0.95,
                tooltip=f"🏛️ {sede['nome']} (Sede Municipal)",
                popup=f"""
                <div style="font-family: 'Segoe UI', Arial, sans-serif; min-width: 220px;">
                    <div style="background: linear-gradient(135deg, #DC2626 0%, #EF4444 100%); color: white; padding: 10px 12px; border-radius: 8px 8px 0 0; margin: -12px -12px 0 -12px;">
                        <b>🏛️ SEDE MUNICIPAL</b>
                    </div>
                    <div style="padding: 12px;">
                        <table style="width: 100%;">
                            <tr><td style="padding: 4px 0;"><b> Localidade:</b></td><td style="padding: 4px 0; text-align: right;">{sede['nome']}</td></tr>
                            <tr><td style="padding: 4px 0;"><b> Latitude:</b></td><td style="padding: 4px 0; text-align: right;">{sede['latitude']:.5f}</td></tr>
                            <tr><td style="padding: 4px 0;"><b> Longitude:</b></td><td style="padding: 4px 0; text-align: right;">{sede['longitude']:.5f}</td></tr>
                        </table>
                        <hr style="margin: 8px 0;">
                        <div style="font-size: 11px; color: #666; text-align: center;">🏙️ Centro administrativo do município</div>
                    </div>
                </div>
                """
            ).add_to(map_obj)
            
            # Camada 3: Pontinho central (detalhe)
            folium.CircleMarker(
                location=[sede["latitude"], sede["longitude"]],
                radius=2,
                color="#FFFFFF",
                weight=1,
                fill=True,
                fill_color="#FFFFFF",
                fill_opacity=1
            ).add_to(map_obj)
            
        except Exception:
            pass

# ===================== FUNÇÃO PARA ADICIONAR ESTAÇÕES ANA (DESIGN MELHORADO) =====================
def add_ana_stations_to_map(map_obj, estacoes):
    """
    Adiciona estações da ANA ao mapa com design diferenciado por tipo
    """
    estilos = {
        "Pluviométrica": {
            "cor_principal": "#3B82F6",
            "cor_clara": "#93C5FD",
            "cor_borda": "#DBEAFE",
            "icone": "🌧️",
            "titulo": "PLUVIOMÉTRICA",
            "descricao": "Medição de precipitação (chuva)"
        },
        "Fluviométrica": {
            "cor_principal": "#10B981",
            "cor_clara": "#6EE7B7",
            "cor_borda": "#D1FAE5",
            "icone": "💧",
            "titulo": "FLUVIOMÉTRICA",
            "descricao": "Medição de vazão e nível do rio"
        }
    }
    
    for estacao in estacoes:
        try:
            tipo = estacao["tipo"]
            estilo = estilos.get(tipo, {
                "cor_principal": "#6B7280",
                "cor_clara": "#9CA3AF",
                "cor_borda": "#E5E7EB",
                "icone": "📊",
                "titulo": "ESTAÇÃO",
                "descricao": "Dados hidrológicos"
            })
            
            # Camada 1: Halo externo (efeito de brilho)
            folium.CircleMarker(
                location=[estacao["latitude"], estacao["longitude"]],
                radius=8,
                color=estilo["cor_principal"],
                weight=1.5,
                fill=False,
                opacity=0.3
            ).add_to(map_obj)
            
            # Camada 2: Círculo principal
            folium.CircleMarker(
                location=[estacao["latitude"], estacao["longitude"]],
                radius=5,
                color="#FFFFFF",
                weight=2.5,
                fill=True,
                fill_color=estilo["cor_principal"],
                fill_opacity=0.9,
                tooltip=f"{estilo['icone']} {estacao['nome']} - {estilo['titulo']}",
                popup=f"""
                <div style="font-family: 'Segoe UI', Arial, sans-serif; min-width: 250px;">
                    <div style="background: linear-gradient(135deg, {estilo['cor_principal']} 0%, {estilo['cor_clara']} 100%); color: white; padding: 10px 12px; border-radius: 8px 8px 0 0; margin: -12px -12px 0 -12px;">
                        <b>{estilo['icone']} ESTAÇÃO {estilo['titulo']}</b>
                    </div>
                    <div style="padding: 12px;">
                        <table style="width: 100%;">
                            <tr><td style="padding: 4px 0;"><b> Nome:</b></td><td style="padding: 4px 0; text-align: right;">{estacao['nome']}</td></tr>
                            <tr><td style="padding: 4px 0;"><b> Código:</b></td><td style="padding: 4px 0; text-align: right;">{estacao['codigo']}</td></tr>
                            <tr><td style="padding: 4px 0;"><b> Tipo:</b></td><td style="padding: 4px 0; text-align: right;">{estilo['titulo']}</td></tr>
                            <tr><td style="padding: 4px 0;"><b> Descrição:</b></td><td style="padding: 4px 0; text-align: right;">{estilo['descricao']}</td></tr>
                            <tr><td style="padding: 4px 0;"><b> Coordenadas:</b></td><td style="padding: 4px 0; text-align: right;">{estacao['latitude']:.4f}, {estacao['longitude']:.4f}</td></tr>
                        </table>
                        <hr style="margin: 8px 0;">
                        <div style="font-size: 11px; color: #666; text-align: center;">🔗 Dados disponíveis no <b>Sistema HidroWeb</b> da ANA</div>
                    </div>
                </div>
                """
            ).add_to(map_obj)
            
            # Camada 3: Anel interno decorativo
            folium.CircleMarker(
                location=[estacao["latitude"], estacao["longitude"]],
                radius=3,
                color="#FFFFFF",
                weight=1,
                fill=False,
                opacity=0.6
            ).add_to(map_obj)
            
        except Exception:
            pass

# ===================== ESTILOS E CSS =====================
st.markdown("""
<style>
    :root {
        --app-bg: #F7F9FC;
        --surface: #FFFFFF;
        --surface-soft: #F1F5F9;
        --ink: #132238;
        --muted: #5F6F82;
        --line: #D8E0EA;
        --blue: #2563EB;
        --teal: #0F766E;
        --amber: #B7791F;
        --red: #C2410C;
        --green: #15803D;
    }
    .stApp {
        background: var(--app-bg);
    }
    section[data-testid="stSidebar"] {
        background: #FFFFFF;
        border-right: 1px solid var(--line);
    }
    section[data-testid="stSidebar"] h3 {
        color: var(--ink);
        font-size: 0.92rem;
        font-weight: 700;
        margin-top: 0.4rem;
        margin-bottom: 0.4rem;
    }
    div[data-testid="stMetric"] {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 8px;
        padding: 0.8rem 0.9rem;
    }
    div[data-testid="stMetricLabel"] {
        color: var(--muted);
    }
    div[data-testid="stAppViewContainer"] .main .block-container {
        max-width: none;
        width: 100%;
        padding-top: 0.65rem;
        padding-right: 1.1rem;
        padding-bottom: 2rem;
        padding-left: 1.1rem;
    }
    @media (min-width: 1200px) {
        div[data-testid="stAppViewContainer"] .main .block-container {
            padding-right: 1.4rem;
            padding-left: 1.4rem;
        }
    }
    .hero {
        background: linear-gradient(135deg, #FFFFFF 0%, #EEF6FF 58%, #E8F7F3 100%);
        border: 1px solid var(--line);
        border-radius: 8px;
        padding: 1.35rem 1.55rem;
        margin-bottom: 1.15rem;
        width: 100%;
    }
    .hero-kicker {
        color: var(--teal);
        font-size: 0.78rem;
        font-weight: 800;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 0.45rem;
    }
    .main-header {
        color: var(--ink);
        font-size: 2.35rem;
        line-height: 1.12;
        margin: 0 0 0.55rem 0;
        font-weight: 800;
    }
    .sub-header {
        color: var(--muted);
        font-size: 1.02rem;
        line-height: 1.55;
        max-width: 1120px;
        margin: 0;
    }
    .metric-card {
        background: var(--surface);
        border: 1px solid var(--line);
        border-left: 4px solid var(--blue);
        border-radius: 8px;
        padding: 1rem 1.05rem;
        margin-bottom: 0.75rem;
    }
    .metric-card h3 {
        color: var(--muted);
        font-size: 0.83rem;
        font-weight: 700;
        margin: 0 0 0.35rem 0;
    }
    .metric-card h2 {
        color: var(--ink);
        font-size: 1.55rem;
        line-height: 1.15;
        margin: 0;
    }
    .metric-card p {
        color: var(--muted);
        font-size: 0.86rem;
        margin: 0.35rem 0 0 0;
    }
    .info-box {
        background: #FFFBEB;
        padding: 1rem 1.1rem;
        border-radius: 8px;
        border: 1px solid #F2D394;
        border-left: 4px solid var(--amber);
        margin: 1rem 0;
    }
    .info-box h4 {
        margin: 0 0 0.45rem 0;
        color: var(--ink);
    }
    .info-box p {
        margin: 0;
        color: #3F3F46;
        line-height: 1.55;
    }
    .success-box {
        background: #F0FDF4;
        padding: 1rem 1.1rem;
        border-radius: 8px;
        border: 1px solid #BBF7D0;
        border-left: 4px solid var(--green);
        margin: 1rem 0;
    }
    .warning-box {
        background: #FFF7ED;
        padding: 1rem 1.1rem;
        border-radius: 8px;
        border: 1px solid #FED7AA;
        border-left: 4px solid var(--red);
        margin: 1rem 0;
    }
    .chart-container {
        background: var(--surface);
        padding: 1.25rem;
        border-radius: 8px;
        border: 1px solid var(--line);
        margin-bottom: 2rem;
    }
    .map-container {
        border-radius: 8px;
        overflow: hidden;
        border: 1px solid var(--line);
        margin-bottom: 1.5rem;
    }
    .correlation-high {
        background-color: #F0FDF4 !important;
        border-left-color: var(--green) !important;
    }
    .correlation-medium {
        background-color: #FFFBEB !important;
        border-left-color: var(--amber) !important;
    }
    .correlation-low {
        background-color: #FFF1F2 !important;
        border-left-color: #BE123C !important;
    }
    .download-section {
        background: var(--surface);
        padding: 1.25rem;
        border: 1px solid var(--line);
        border-radius: 8px;
        margin: 1rem 0;
    }
    .stButton button, .stDownloadButton button {
        border-radius: 8px;
        border: 1px solid #1D4ED8;
        background: #2563EB;
        color: #FFFFFF;
        font-weight: 700;
    }
    .stButton button:hover, .stDownloadButton button:hover {
        border-color: #1E40AF;
        background: #1D4ED8;
        color: #FFFFFF;
    }
    h2, h3 {
        color: var(--ink);
    }
    hr {
        margin: 1rem 0;
        border-color: var(--line);
    }
</style>
""", unsafe_allow_html=True)

# ===================== CABEÇALHO =====================
st.markdown("""
<section class="hero">
    <div class="hero-kicker">MapBiomas Água Collection 4 | Google Earth Engine</div>
    <h1 class="main-header">Monitoramento da superfície de água na bacia hidrográfica do rio Pericumã</h1>
    <p class="sub-header">
        Painel interativo para comparar anos, medir a área de água, avaliar tendências temporais
        e exportar rasters recortados da bacia.
    </p>
</section>
""", unsafe_allow_html=True)

# ===================== CONFIGURAÇÃO DA BACIA =====================
PERICUMA_ASSET = 'projects/ee-brunamaiiia/assets/Bacia_Pericuma_ZEE_v2'
bacia = ee.FeatureCollection(PERICUMA_ASSET)
geometry = bacia.geometry()

# ===================== CARREGAR DADOS MAPBIOMAS ÁGUA =====================
water_image = ee.Image('projects/mapbiomas-public/assets/brazil/water/collection4/mapbiomas_brazil_collection4_water_v3')
WATER_VALUE = 1

# ===================== SIDEBAR =====================
with st.sidebar:
    # Logos no topo do sidebar
    col1, col2 = st.columns([1, 1])
    with col1:
        try:
            st.image("assets/brasao-normal.png", width=80)
        except:
            st.markdown("🏛️ **UFMA**")
    with col2:
        try:
            st.image("assets/lageos.jpeg", width=80)
        except:
            st.markdown("📊 **LAGEOS**")

    st.markdown("### 1. Período de análise")

    # Obter anos disponíveis
    band_names = water_image.bandNames().getInfo()
    years = sorted([int(band.split('_')[1]) for band in band_names if band.startswith('classification_')])

    selected_years = st.multiselect(
        'Anos para comparar',
        options=years,
        default=[2022, 2010, 2000, 1990, 1985],
        help="Escolha dois ou mais anos para calcular tendencia, variacao e correlacao."
    )

    st.markdown("---")
    st.markdown("### 2. Visualização")

    show_trendline = st.checkbox("Mostrar linha de tendência", value=True)
    smooth_lines = st.checkbox("Suavizar gráfico temporal", value=True)

    st.markdown("---")
    st.markdown("### 3. Estatística")

    correlation_method = st.selectbox(
        "Método de correlação",
        ["Pearson", "Spearman", "Kendall"],
        help="Pearson avalia relação linear; Spearman e Kendall avaliam relações monotônicas."
    )

    st.markdown("---")
    st.markdown("### 4. Exportação")

    download_mode = st.radio(
        "Tipo de download",
        ["Raster único", "Múltiplos rasters"],
        help="Exporte um ano específico ou um conjunto de rasters em lote."
    )

    if download_mode == "Raster único":
        download_year = st.selectbox(
            "Ano para download do raster",
            options=years,
            index=len(years)-1,
            help="Selecione o ano para baixar o raster da bacia"
        )
        download_years = []
        max_downloads = 5
        create_zip = False
    else:
        download_years = st.multiselect(
            "Selecione os anos para download",
            options=years,
            default=[2022, 2020, 2018],
            help="Selecione múltiplos anos para download em lote"
        )
        max_downloads = st.slider("Número máximo de rasters por download", 1, 10, 5)
        create_zip = st.checkbox("Compactar em arquivo ZIP", value=True)

    download_resolution = st.slider(
        "Resolução do raster (metros)",
        min_value=30,
        max_value=500,
        value=100,
        step=10,
        help="Resolução espacial usada no GeoTIFF exportado."
    )

    st.markdown("---")
    st.markdown("### Área de estudo")

    try:
        area_bacia = geometry.area().getInfo() / 1e6
        st.metric("Área total da bacia", f"{area_bacia:,.2f} km²")
    except:
        st.warning("⚠️ Não foi possível calcular a área da bacia.")

    st.info("""
    **💡 Sobre os dados:**
    - Fonte: MapBiomas Água Collection 4
    - Classes analisadas: Água, Temperatura e Pluviosidade
    - Resolução espacial: 30 metros
    - Período: 1985–2024
    """)

    st.markdown("---")
    st.markdown("### 🏙️ Sedes Municipais")
    
    show_municipios = st.checkbox("Mostrar sedes municipais", value=True)

    st.markdown("---")
    st.markdown("### 💧 Estações da ANA")
    
    show_ana_stations = st.checkbox("Mostrar estações da ANA", value=True)
    
    if show_ana_stations:
        tipos_estacoes = ["Todas", "Pluviométrica", "Fluviométrica"]
        filtro_tipo = st.selectbox("Tipo de estação", tipos_estacoes)

    st.markdown("---")
    st.markdown("### 🏠 Residências")
    default_property_asset = get_config_value("PROPERTY_ASSET", "")
    property_asset = st.text_input(
        "Asset Earth Engine (opcional)",
        value=default_property_asset,
        placeholder="projects/.../assets/propriedades",
        help="Opcional: use uma camada pronta para selecionar propriedades por polígono."
    )
    property_geojson_file = st.file_uploader(
        "Ou envie um GeoJSON (opcional)",
        type=["geojson", "json"],
        help="Opcional: o arquivo deve estar em coordenadas geográficas WGS84 (longitude/latitude)."
    )
    
    st.markdown("---")
    st.markdown("### 🔧 Controles do Mapa")
    
    if st.button("🗑️ Limpar ponto selecionado", use_container_width=True):
        st.session_state.selected_property = None
        st.session_state.map_click_coords = None
        st.rerun()

# ===================== FUNÇÃO DE CÁLCULO =====================
def calculate_water_area(year):
    """Calcula área de água usando o valor correto (1)"""
    band_name = f"classification_{year}"

    try:
        water_band = water_image.select(band_name)
        water_mask = water_band.eq(WATER_VALUE)

        area_m2 = water_mask.multiply(ee.Image.pixelArea())

        area_stats = area_m2.reduceRegion(
            reducer=ee.Reducer.sum(),
            geometry=geometry,
            scale=30,
            maxPixels=1e13,
            bestEffort=True
        )

        area_value = area_stats.get(band_name)
        area_m2_value = area_value.getInfo() if area_value else 0
        area_km2 = area_m2_value / 1e6

        return area_km2, water_mask

    except Exception as e:
        return 0, None

# ===================== FUNÇÕES PARA DOWNLOAD DE RASTER =====================
def download_raster_bacia(year, resolution, geometry):
    """Baixa o raster da bacia para o ano selecionado"""
    try:
        band_name = f"classification_{year}"
        water_band = water_image.select(band_name)
        raster_clipped = water_band.clip(geometry)

        export_params = {
            'scale': resolution,
            'region': geometry,
            'fileFormat': 'GeoTIFF',
            'formatOptions': {'cloudOptimized': True}
        }

        download_url = raster_clipped.getDownloadUrl(export_params)
        return download_url, None
    except Exception as e:
        return None, str(e)

def download_multiple_rasters(years, resolution, geometry, max_downloads=5):
    """Baixa múltiplos rasters de uma vez e retorna URLs"""
    try:
        if len(years) > max_downloads:
            return None, f"Selecione no máximo {max_downloads} anos por download"

        download_urls = {}
        for year in years:
            download_url, error = download_raster_bacia(year, resolution, geometry)
            if download_url:
                download_urls[year] = download_url
            else:
                return None, f"Erro no ano {year}: {error}"
        return download_urls, None
    except Exception as e:
        return None, str(e)

def create_zip_from_urls(download_urls):
    """Cria um arquivo ZIP a partir dos URLs de download"""
    try:
        zip_buffer = BytesIO()
        with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
            for year, url in download_urls.items():
                response = requests.get(url)
                if response.status_code == 200:
                    filename = f"agua_pericuma_{year}.tif"
                    zip_file.writestr(filename, response.content)
                else:
                    return None, f"Erro ao baixar arquivo do ano {year}"
        zip_buffer.seek(0)
        return zip_buffer, None
    except Exception as e:
        return None, str(e)

def get_individual_download_links(download_urls):
    """Gera links individuais para download"""
    links_html = ""
    for year, url in download_urls.items():
        links_html += f"""
        <div style="margin: 5px 0;">
            <strong>Ano {year}:</strong>
            <a href="{url}" target="_blank" style="margin-left: 10px;">📥 Baixar raster {year}</a>
        </div>
        """
    return links_html

# ===================== FUNÇÃO DE ANÁLISE DE CORRELAÇÃO =====================
def analyze_correlation(df, method='Pearson'):
    """Realiza análise de correlação entre ano e área de água"""
    try:
        if len(df) < 2:
            return None, "Dados insuficientes para análise de correlação"

        x = df['Ano'].values
        y = df['Área de Água (km²)'].values

        if method == 'Pearson':
            corr_coef, p_value = stats.pearsonr(x, y)
        elif method == 'Spearman':
            corr_coef, p_value = stats.spearmanr(x, y)
        elif method == 'Kendall':
            corr_coef, p_value = stats.kendalltau(x, y)
        else:
            corr_coef, p_value = stats.pearsonr(x, y)

        abs_corr = abs(corr_coef)
        if abs_corr >= 0.7:
            strength = "Forte"
            strength_class = "correlation-high"
        elif abs_corr >= 0.3:
            strength = "Moderada"
            strength_class = "correlation-medium"
        else:
            strength = "Fraca"
            strength_class = "correlation-low"

        direction = "positiva" if corr_coef > 0 else "negativa"
        slope, intercept = np.polyfit(x, y, 1)
        trend = "crescente" if slope > 0 else "decrescente"

        correlation_result = {
            'coeficiente': corr_coef,
            'p_valor': p_value,
            'força': strength,
            'direção': direction,
            'tendência': trend,
            'classe_css': strength_class,
            'inclinação': slope
        }

        return correlation_result, None

    except Exception as e:
        return None, str(e)


PROPERTY_LABEL_FIELDS = [
    "nome", "Nome", "name", "Name", "propriedade", "Propriedade",
    "imovel", "Imovel", "residencia", "Residencia", "id", "ID", "codigo", "Codigo"
]


def feature_label(feature, index):
    properties = feature.get("properties") or {}
    for field in PROPERTY_LABEL_FIELDS:
        value = properties.get(field)
        if value not in (None, ""):
            return str(value)
    return f"Propriedade {index + 1}"


def normalize_property_geojson(geojson):
    if not geojson:
        return None

    if geojson.get("type") == "FeatureCollection":
        features = geojson.get("features", [])
    elif geojson.get("type") == "Feature":
        features = [geojson]
    else:
        features = [{"type": "Feature", "properties": {}, "geometry": geojson}]

    normalized = []
    for index, feature in enumerate(features):
        if not feature.get("geometry"):
            continue
        properties = dict(feature.get("properties") or {})
        properties["_label"] = feature_label(feature, index)
        properties["_feature_index"] = index
        normalized.append({
            "type": "Feature",
            "properties": properties,
            "geometry": feature["geometry"]
        })

    if not normalized:
        return None

    return {"type": "FeatureCollection", "features": normalized}


@st.cache_data(ttl=3600, show_spinner=False)
def load_property_asset(asset_id):
    if not asset_id:
        return None, None
    try:
        geojson = ee.FeatureCollection(asset_id).limit(1000).getInfo()
        return normalize_property_geojson(geojson), None
    except Exception as e:
        return None, str(e)


def load_uploaded_property_geojson(uploaded_file):
    if uploaded_file is None:
        return None, None
    try:
        return normalize_property_geojson(json.load(uploaded_file)), None
    except Exception as e:
        return None, str(e)


def find_property_from_click(properties_geojson, click_data):
    if not properties_geojson or not click_data:
        return None

    lat = click_data.get("lat")
    lon = click_data.get("lng")
    if lat is None or lon is None:
        return None

    point = Point(lon, lat)
    for feature in properties_geojson.get("features", []):
        try:
            geometry = shape(feature["geometry"])
            if geometry.contains(point) or geometry.intersects(point):
                return feature
        except Exception:
            continue
    return None


def manual_point_from_click(click_data):
    if not click_data:
        return None

    lat = click_data.get("lat")
    lon = click_data.get("lng")
    if lat is None or lon is None:
        return None

    return {
        "type": "Feature",
        "properties": {
            "_label": f"Ponto manual ({lat:.5f}, {lon:.5f})",
            "_selection_type": "manual_point",
            "latitude": lat,
            "longitude": lon,
        },
        "geometry": {
            "type": "Point",
            "coordinates": [lon, lat],
        },
    }


def add_selected_point_to_map(map_obj, selected_feature):
    """Adiciona marcador visual no mapa para o ponto/propriedade selecionada"""
    if not selected_feature:
        return
    
    coords = None
    tooltip_text = ""
    popup_text = ""
    
    if selected_feature.get("geometry", {}).get("type") == "Point":
        coords = selected_feature["geometry"]["coordinates"]
        props = selected_feature.get("properties", {})
        
        if props.get("_selection_type") == "manual_point":
            tooltip_text = props.get("_label", "Ponto selecionado")
            popup_text = f"""
                <div style="min-width: 180px;">
                    <b>📍 Ponto selecionado</b><br>
                    <b>Latitude:</b> {coords[1]:.5f}<br>
                    <b>Longitude:</b> {coords[0]:.5f}<br>
                </div>
            """
        else:
            tooltip_text = props.get("_label", "Propriedade")
            popup_text = f"""
                <div style="min-width: 180px;">
                    <b>🏠 Propriedade</b><br>
                    <b>Nome:</b> {props.get('_label', 'N/A')}<br>
                    <b>Latitude:</b> {coords[1]:.5f}<br>
                    <b>Longitude:</b> {coords[0]:.5f}
                </div>
            """
        
        if coords and len(coords) >= 2:
            icon_color = "#F97316" if props.get("_selection_type") == "manual_point" else "#0F766E"
            icon_type = "info-sign" if props.get("_selection_type") == "manual_point" else "home"
            marker_color = "red" if props.get("_selection_type") == "manual_point" else "green"
            
            folium.Marker(
                location=[coords[1], coords[0]],
                popup=folium.Popup(popup_text, max_width=300),
                tooltip=tooltip_text,
                icon=folium.Icon(color=marker_color, icon=icon_type, prefix="glyphicon")
            ).add_to(map_obj)
            
            folium.CircleMarker(
                location=[coords[1], coords[0]],
                radius=15,
                color=icon_color,
                weight=3,
                fill=True,
                fill_color=icon_color,
                fill_opacity=0.25,
                popup=tooltip_text
            ).add_to(map_obj)


def add_properties_to_map(map_obj, properties_geojson):
    if not properties_geojson:
        return

    folium.GeoJson(
        properties_geojson,
        name="Propriedades",
        style_function=lambda _: {
            "color": "#0F766E",
            "weight": 2,
            "fillColor": "#14B8A6",
            "fillOpacity": 0.18,
        },
        highlight_function=lambda _: {
            "color": "#F97316",
            "weight": 4,
            "fillOpacity": 0.28,
        },
        tooltip=folium.GeoJsonTooltip(fields=["_label"], aliases=["Propriedade"], sticky=True),
        popup=folium.GeoJsonPopup(fields=["_label"], aliases=["Propriedade"], labels=True, max_width=320),
    ).add_to(map_obj)


def reduce_image_series(collection, band, output_name, property_geometry, scale):
    def image_to_feature(image):
        value = image.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=property_geometry,
            scale=scale,
            maxPixels=1e13,
            bestEffort=True
        ).get(band, None)
        return ee.Feature(None, {
            "date": ee.Date(image.get("system:time_start")).format("YYYY-MM-dd"),
            output_name: value
        })

    info = ee.FeatureCollection(collection.map(image_to_feature)).getInfo()
    rows = [feature.get("properties", {}) for feature in info.get("features", [])]
    return pd.DataFrame(rows)


def gpm_daily_series(property_geometry, start_date, end_date):
    start = ee.Date(start_date)
    end = ee.Date(end_date).advance(1, "day")
    n_days = end.difference(start, "day").toInt()
    collection = ee.ImageCollection("NASA/GPM_L3/IMERG_V07").select("precipitation")

    def day_feature(day_offset):
        day_start = start.advance(day_offset, "day")
        day_end = day_start.advance(1, "day")
        daily_collection = collection.filterDate(day_start, day_end)
        image = ee.Image(
            ee.Algorithms.If(
                daily_collection.size().gt(0),
                daily_collection.sum().rename("rain"),
                ee.Image.constant(0).rename("rain").updateMask(ee.Image.constant(0))
            )
        )
        value = image.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=property_geometry,
            scale=11132,
            maxPixels=1e13,
            bestEffort=True
        ).get("rain", None)
        return ee.Feature(None, {
            "date": day_start.format("YYYY-MM-dd"),
            "Chuva GPM (mm/dia)": value
        })

    features = ee.FeatureCollection(ee.List.sequence(0, n_days.subtract(1)).map(day_feature))
    info = features.getInfo()
    rows = [feature.get("properties", {}) for feature in info.get("features", [])]
    return pd.DataFrame(rows)


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_property_environment_series(geometry_json, start_date, end_date):
    geometry_data = json.loads(geometry_json)
    property_geometry = ee.Geometry(geometry_data)
    if geometry_data.get("type") == "Point":
        property_geometry = property_geometry.buffer(500)

    gpm_df = gpm_daily_series(property_geometry, start_date, end_date)

    era5_collection = (
        ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR")
        .filterDate(start_date, (datetime.strptime(end_date, "%Y-%m-%d") + timedelta(days=1)).strftime("%Y-%m-%d"))
        .select("temperature_2m")
        .map(lambda image: image.subtract(273.15).rename("temperature_2m").copyProperties(image, ["system:time_start"]))
    )
    era5_df = reduce_image_series(
        era5_collection,
        "temperature_2m",
        "Temperatura do ar ERA5-Land (C)",
        property_geometry,
        11132
    )

    modis_collection = (
        ee.ImageCollection("MODIS/061/MOD11A2")
        .filterDate(start_date, (datetime.strptime(end_date, "%Y-%m-%d") + timedelta(days=1)).strftime("%Y-%m-%d"))
        .select("LST_Day_1km")
        .map(lambda image: image.multiply(0.02).subtract(273.15).rename("LST_Day_1km").copyProperties(image, ["system:time_start"]))
    )
    modis_df = reduce_image_series(
        modis_collection,
        "LST_Day_1km",
        "Temperatura da superficie MODIS (C)",
        property_geometry,
        1000
    )

    series = gpm_df
    for dataset_df in [era5_df, modis_df]:
        if not dataset_df.empty:
            series = series.merge(dataset_df, on="date", how="outer") if not series.empty else dataset_df

    if series.empty:
        return series

    series["date"] = pd.to_datetime(series["date"])
    return series.sort_values("date")

# ===================== FUNÇÃO PARA CENTRALIZAR O MAPA NA BACIA =====================
def get_basin_center():
    """Calcula o centro da bacia para centralizar o mapa"""
    try:
        centroid = geometry.centroid()
        coords = centroid.coordinates().getInfo()
        return [coords[1], coords[0]]  # [lat, lon]
    except Exception:
        # Fallback para coordenadas aproximadas da bacia
        return [-2.8, -44.4]

# ===================== MAPA INTERATIVO =====================
st.markdown("## 🗺️ Mapa interativo")

properties_geojson = None
property_error = None
if property_geojson_file is not None:
    properties_geojson, property_error = load_uploaded_property_geojson(property_geojson_file)
elif property_asset.strip():
    properties_geojson, property_error = load_property_asset(property_asset.strip())

if property_error:
    st.warning(f"⚠️ Não foi possível carregar a camada de propriedades: {property_error}")

if "selected_property" not in st.session_state:
    st.session_state.selected_property = None
if "map_click_coords" not in st.session_state:
    st.session_state.map_click_coords = None

with st.spinner("🔄 Carregando mapa..."):

    import geemap.foliumap as geemap

    # Centralizar o mapa no centro da bacia
    basin_center = get_basin_center()
    
    # Criar mapa com centro na bacia
    m = geemap.Map(center=basin_center, zoom=10)

    study_area = ee.FeatureCollection([ee.Feature(geometry)])

    # Mapas base alternativos
    m.add_basemap('OpenStreetMap')
    m.add_basemap('Google Terrain')
    m.add_basemap('Google Satellite')

    try:
        m.add_basemap('Google Hybrid')
    except Exception:
        m.add_basemap('Google Satellite')

    # Adicionar camadas de água para anos selecionados
    if selected_years:
        for year in selected_years:
            area_km2, water_mask = calculate_water_area(year)
            if water_mask:
                water_clipped = water_mask.clip(geometry)
                m.addLayer(
                    water_clipped,
                    {'palette': ['00000000', '#1976D2'], 'min': 0, 'max': 1},
                    f"💧 Água {year} ({area_km2:.1f} km²)"
                )

    # ===================== ADICIONAR SEDES MUNICIPAIS =====================
    if show_municipios:
        add_municipalities_to_map(m, SEDES_MUNICIPAIS)
        st.sidebar.success(f"✅ {len(SEDES_MUNICIPAIS)} sedes municipais carregadas")

    # ===================== ADICIONAR ESTAÇÕES DA ANA =====================
    if show_ana_stations:
        if filtro_tipo != "Todas":
            estacoes_filtradas = [e for e in ESTACOES_ANA if e['tipo'] == filtro_tipo]
        else:
            estacoes_filtradas = ESTACOES_ANA
        
        add_ana_stations_to_map(m, estacoes_filtradas)
        st.sidebar.success(f"✅ {len(estacoes_filtradas)} estações da ANA carregadas")

    add_properties_to_map(m, properties_geojson)
    
    if st.session_state.selected_property:
        add_selected_point_to_map(m, st.session_state.selected_property)

    m.addLayer(study_area, {'color': '#E53935', 'fillColor': '00000000', 'width': 4}, '🗺️ Bacia do Pericumã')
    m.add_layer_control()

    st.markdown('<div class="map-container">', unsafe_allow_html=True)
    map_state = st_folium(
        m,
        height=620,
        use_container_width=True,
        returned_objects=["last_clicked"],
        key="pericuma_property_map"
    )
    st.markdown('</div>', unsafe_allow_html=True)

# Processar clique no mapa
last_click = map_state.get("last_clicked") if map_state else None

if last_click:
    lat = last_click.get("lat")
    lng = last_click.get("lng")
    
    if lat is not None and lng is not None:
        clicked_feature = find_property_from_click(properties_geojson, last_click) if properties_geojson else None
        
        if clicked_feature:
            st.session_state.selected_property = clicked_feature
            st.success(f"✅ Propriedade selecionada: {clicked_feature['properties']['_label']}")
        else:
            manual_feature = {
                "type": "Feature",
                "properties": {
                    "_label": f"📍 Ponto ({lat:.5f}, {lng:.5f})",
                    "_selection_type": "manual_point",
                    "latitude": lat,
                    "longitude": lng,
                    "click_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                },
                "geometry": {"type": "Point", "coordinates": [lng, lat]},
            }
            st.session_state.selected_property = manual_feature
            st.success(f"📍 Ponto marcado: {manual_feature['properties']['_label']}")
        
        st.rerun()
else:
    if not st.session_state.get("selected_property"):
        st.info(
            "💡 **Instruções:** Clique no mapa para marcar um ponto de interesse ou selecionar uma propriedade. "
            "As séries ambientais serão carregadas automaticamente para o ponto selecionado.\n\n"
            "📌 **Dica:** Aproxime o zoom para maior precisão."
        )
    else:
        prop = st.session_state.selected_property
        prop_name = prop["properties"]["_label"]
        coords = prop["geometry"]["coordinates"]
        st.info(f"📍 **Ponto ativo:** {prop_name}\n📍 **Coordenadas:** ({coords[1]:.5f}, {coords[0]:.5f})")

selected_property = st.session_state.get("selected_property")
if selected_property:
    property_name = selected_property["properties"]["_label"]
    selection_type = selected_property["properties"].get("_selection_type")
    selection_label = "ponto selecionado" if selection_type == "manual_point" else "propriedade"
    st.markdown(f"### 🌡️ Séries ambientais do {selection_label}: {property_name}")

    default_end = date.today()
    default_start = default_end - timedelta(days=90)
    period = st.date_input(
        "Período para filtrar os dados",
        value=(default_start, default_end),
        max_value=default_end,
        help="Períodos muito longos podem demorar porque as séries são calculadas no Google Earth Engine."
    )

    if isinstance(period, tuple) and len(period) == 2:
        start_period, end_period = period
    else:
        start_period, end_period = default_start, default_end

    if (end_period - start_period).days > 366:
        st.warning("⚠️ Selecione um período de até 366 dias para manter a consulta rápida.")
    else:
        with st.spinner("🔄 Consultando GPM, ERA5-Land e MODIS para o local selecionado..."):
            try:
                env_df = fetch_property_environment_series(
                    json.dumps(selected_property["geometry"]),
                    start_period.strftime("%Y-%m-%d"),
                    end_period.strftime("%Y-%m-%d")
                )
            except Exception as e:
                env_df = pd.DataFrame()
                st.error(f"❌ Não foi possível consultar as séries ambientais: {e}")

        if not env_df.empty:
            env_plot_df = env_df.rename(columns={"date": "Data"})

            rain_col = "Chuva GPM (mm/dia)"
            air_col = "Temperatura do ar ERA5-Land (C)"
            surface_col = "Temperatura da superficie MODIS (C)"

            col_rain, col_temp = st.columns([1, 1])
            
            with col_rain:
                if rain_col in env_plot_df.columns:
                    fig_rain = px.line(
                        env_plot_df,
                        x="Data",
                        y=rain_col,
                        markers=True,
                        title="🌧️ Chuva diária - GPM"
                    )
                    fig_rain.update_layout(
                        template="plotly_white",
                        height=350,
                        margin=dict(l=10, r=10, t=70, b=10),
                        yaxis_title="Precipitação (mm/dia)",
                        xaxis_title=None,
                        title=dict(
                            text="🌧️ Chuva diária - GPM",
                            font=dict(size=14, weight='bold'),
                            x=0.5,
                            xanchor='center',
                            y=0.92
                        ),
                        plot_bgcolor='rgba(0,0,0,0)',
                        paper_bgcolor='rgba(0,0,0,0)'
                    )
                    fig_rain.update_traces(
                        line=dict(color="#2196F3", width=2),
                        marker=dict(color="#2196F3", size=6)
                    )
                    fig_rain.update_xaxes(showgrid=True, gridcolor="#E5EAF2")
                    fig_rain.update_yaxes(showgrid=True, gridcolor="#E5EAF2", zeroline=False)
                    st.plotly_chart(fig_rain, use_container_width=True)

            with col_temp:
                temperature_columns = [col for col in [air_col, surface_col] if col in env_plot_df.columns]
                if temperature_columns:
                    plot_df = env_plot_df.copy()
                    if air_col in temperature_columns:
                        plot_df["Temperatura do ar (ERA5)"] = plot_df[air_col]
                    if surface_col in temperature_columns:
                        plot_df["Temperatura da superfície (MODIS)"] = plot_df[surface_col]
                    
                    cols_to_plot = []
                    if air_col in temperature_columns:
                        cols_to_plot.append("Temperatura do ar (ERA5)")
                    if surface_col in temperature_columns:
                        cols_to_plot.append("Temperatura da superfície (MODIS)")
                    
                    fig_temp = px.line(
                        plot_df,
                        x="Data",
                        y=cols_to_plot,
                        markers=True,
                        title="🌡️ Temperaturas - ERA5-Land e MODIS",
                        color_discrete_map={
                            "Temperatura do ar (ERA5)": "#0B72D9",
                            "Temperatura da superfície (MODIS)": "#D7261E"
                        }
                    )
                    
                    fig_temp.update_layout(
                        template="plotly_white",
                        height=350,
                        margin=dict(l=10, r=120, t=70, b=10),
                        yaxis_title="Temperatura (°C)",
                        xaxis_title=None,
                        title=dict(
                            text="🌡️ Temperaturas - ERA5-Land e MODIS",
                            font=dict(size=14, weight='bold'),
                            x=0.5,
                            xanchor='center',
                            y=0.92
                        ),
                        legend=dict(
                            orientation="v",
                            yanchor="middle",
                            y=0.5,
                            xanchor="left",
                            x=1.02,
                            bgcolor="rgba(255, 255, 255, 0.9)",
                            bordercolor="#D8E0EA",
                            borderwidth=1,
                            font=dict(size=11),
                            title=dict(text="")
                        ),
                        plot_bgcolor='rgba(0,0,0,0)',
                        paper_bgcolor='rgba(0,0,0,0)'
                    )
                    
                    fig_temp.update_traces(line=dict(width=2.5), marker=dict(size=6))
                    fig_temp.update_xaxes(showgrid=True, gridcolor="#E5EAF2")
                    fig_temp.update_yaxes(showgrid=True, gridcolor="#E5EAF2", zeroline=False)
                    
                    st.plotly_chart(fig_temp, use_container_width=True)
        else:
            st.info("ℹ️ Nenhum dado ambiental retornou para esse local e período.")

# ===================== CÁLCULO DAS ÁREAS =====================
if selected_years:
    with st.spinner('🔄 Calculando áreas de água...'):
        stats_data = []

        for year in selected_years:
            area_km2, _ = calculate_water_area(year)
            total_area_km2 = geometry.area().getInfo() / 1e6
            water_percentage = (area_km2 / total_area_km2) * 100 if total_area_km2 > 0 else 0

            stats_data.append({
                "Ano": year,
                "Área de Água (km²)": area_km2,
                "Área Total da Bacia (km²)": total_area_km2,
                "Percentual de Água (%)": water_percentage
            })

    df_water = pd.DataFrame(stats_data).sort_values('Ano')

    if df_water["Área de Água (km²)"].sum() > 0:
        # ===================== ANÁLISE DE CORRELAÇÃO =====================
        st.markdown("## 📈 Análise de correlação")

        correlation_result, error = analyze_correlation(df_water, correlation_method)

        if correlation_result:
            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.markdown(f"""
                <div class="metric-card {correlation_result['classe_css']}">
                    <h3> Coeficiente ({correlation_method})</h3>
                    <h2>{correlation_result['coeficiente']:.3f}</h2>
                    <p>Força: {correlation_result['força']}</p>
                </div>
                """, unsafe_allow_html=True)

            with col2:
                significance = "✅ Significativo" if correlation_result['p_valor'] < 0.05 else "⚠️ Não significativo"
                st.metric(" Valor-p", f"{correlation_result['p_valor']:.4f}", significance)

            with col3:
                st.metric(" Direção", correlation_result['direção'].title())

            with col4:
                st.metric(" Tendência", correlation_result['tendência'].title())

            st.markdown(f"""
            <div class="info-box">
                <h4> Interpretação da correlação</h4>
                <p>Existe uma correlação <strong>{correlation_result['força'].lower()}</strong> e
                <strong>{correlation_result['direção']}</strong> entre o ano e a área de água
                (r = {correlation_result['coeficiente']:.3f}, p = {correlation_result['p_valor']:.4f}).
                A tendência geral é <strong>{correlation_result['tendência']}</strong> com uma taxa de
                <strong>{abs(correlation_result['inclinação']):.3f} km²/ano</strong>.</p>
            </div>
            """, unsafe_allow_html=True)

        else:
            st.warning(f"⚠️ Não foi possível calcular a correlação: {error}")

        # ===================== GRÁFICOS =====================
        st.markdown("## 📉 Análise temporal da água")

        col1, col2 = st.columns([2, 1])

        with col1:
            st.markdown("### Evolução da área de água")

            fig_line = px.line(
                df_water,
                x="Ano",
                y="Área de Água (km²)",
                title="",
                markers=True,
                color_discrete_sequence=['#2196F3'],
                line_shape='spline' if smooth_lines else 'linear'
            )

            if show_trendline and correlation_result:
                z = np.polyfit(df_water['Ano'], df_water['Área de Água (km²)'], 1)
                p = np.poly1d(z)
                trend_line = p(df_water['Ano'])
                fig_line.add_trace(go.Scatter(
                    x=df_water['Ano'],
                    y=trend_line,
                    mode='lines',
                    name=f' Tendência (r = {correlation_result["coeficiente"]:.3f})',
                    line=dict(color='#FF5252', dash='dash', width=2),
                    hoverinfo='skip'
                ))

            fig_line.update_layout(
                template="plotly_white",
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(size=12, color="#132238"),
                height=400,
                showlegend=True,
                hovermode="x unified",
                margin=dict(l=10, r=10, t=12, b=10),
                xaxis_title="Ano",
                yaxis_title="Área de água (km²)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
            )
            fig_line.update_xaxes(showgrid=True, gridcolor="#E5EAF2")
            fig_line.update_yaxes(showgrid=True, gridcolor="#E5EAF2", zeroline=False)
            fig_line.update_traces(line=dict(width=4), marker=dict(size=8))
            st.plotly_chart(fig_line, use_container_width=True)

        with col2:
            st.markdown("### Indicadores")
            latest_year = max(selected_years)
            latest_data = df_water[df_water['Ano'] == latest_year].iloc[0]
            oldest_data = df_water[df_water['Ano'] == min(selected_years)].iloc[0]

            st.markdown(f"""
            <div class="metric-card">
                <h3>💧 Área de água em {latest_year}</h3>
                <h2>{latest_data['Área de Água (km²)']:,.1f} km²</h2>
                <p>{latest_data['Percentual de Água (%)']:.2f}% da bacia</p>
            </div>
            """, unsafe_allow_html=True)

            variation = ((latest_data['Área de Água (km²)'] - oldest_data['Área de Água (km²)']) /
                       oldest_data['Área de Água (km²)']) * 100 if oldest_data['Área de Água (km²)'] > 0 else 0
            variation_color = "#10B981" if variation >= 0 else "#EF4444"

            st.markdown(f"""
            <div class="metric-card">
                <h3>📊 Variação {min(selected_years)} → {latest_year}</h3>
                <h2 style="color: {variation_color}">{variation:+.1f}%</h2>
                <p>Evolução no período</p>
            </div>
            """, unsafe_allow_html=True)

            if correlation_result:
                st.markdown(f"""
                <div class="metric-card {correlation_result['classe_css']}">
                    <h3>🎯 Correlação</h3>
                    <h2>{correlation_result['coeficiente']:.3f}</h2>
                    <p>{correlation_result['força']} • {correlation_result['direção']}</p>
                </div>
                """, unsafe_allow_html=True)

        # Gráfico de dispersão
        st.markdown("### 📊 Dispersão temporal")
        fig_scatter = px.scatter(df_water, x="Ano", y="Área de Água (km²)", title="")
        if show_trendline and len(df_water) >= 2:
            z = np.polyfit(df_water["Ano"], df_water["Área de Água (km²)"], 1)
            p = np.poly1d(z)
            fig_scatter.add_trace(go.Scatter(
                x=df_water["Ano"],
                y=p(df_water["Ano"]),
                mode="lines",
                name=" Tendência",
                line=dict(color="red", dash="dash", width=2),
                hoverinfo="skip"
            ))
        fig_scatter.update_layout(
            template="plotly_white",
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(size=12, color="#132238"),
            height=400,
            hovermode="closest",
            margin=dict(l=10, r=10, t=12, b=10),
            xaxis_title="Ano",
            yaxis_title="Área de água (km²)",
            showlegend=True
        )
        fig_scatter.update_traces(marker=dict(size=9, color="#2563EB", line=dict(width=1, color="#FFFFFF")))
        fig_scatter.update_xaxes(showgrid=True, gridcolor="#E5EAF2")
        fig_scatter.update_yaxes(showgrid=True, gridcolor="#E5EAF2", zeroline=False)
        st.plotly_chart(fig_scatter, use_container_width=True)

        # ===================== GRÁFICO DE DISPERSÃO: PRECIPITAÇÃO vs ÁREA DE ÁGUA =====================
        st.markdown("## 💧 Relação Precipitação vs Área de Água")
        
        with st.spinner("🔄 Obtendo dados de precipitação anual..."):
            df_precip = get_annual_precipitation(selected_years, geometry)
        
        if not df_precip.empty and df_precip["Precipitação Anual (mm)"].sum() > 0:
            fig_scatter_precip, df_merged, precip_corr, precip_p, precip_strength, precip_direction = create_precipitation_water_scatter(
                df_water, df_precip, correlation_method
            )
            st.plotly_chart(fig_scatter_precip, use_container_width=True)
            
            # Exibir métricas da correlação
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("📊 Coeficiente", f"{precip_corr:.3f}")
            with col2:
                st.metric("📈 p-valor", f"{precip_p:.4f}", 
                         "Significativo" if precip_p < 0.05 else "Não significativo")
            with col3:
                st.metric("🎯 Força", f"{precip_strength} ({precip_direction})")
            
            # Tabela de dados combinados
            with st.expander("📋 Ver dados de precipitação e área de água"):
                st.dataframe(df_merged.style.format({
                    "Área de Água (km²)": "{:.2f}",
                    "Precipitação Anual (mm)": "{:.0f}"
                }), use_container_width=True)
        else:
            st.info("ℹ️ Não foi possível obter dados de precipitação para os anos selecionados.")

        # ===================== DOWNLOAD DE RASTERS =====================
        st.markdown("## 💾 Exportação de dados")
        st.markdown('<div class="download-section">', unsafe_allow_html=True)
        st.markdown("### 🗺️ Rasters")

        if download_mode == "Raster unico":
            col1, col2 = st.columns([3, 1])
            with col1:
                st.markdown(f"**Pronto para exportar:** ano {download_year}, {download_resolution} m")
            with col2:
                if st.button("🎯 Preparar GeoTIFF", use_container_width=True):
                    with st.spinner(f"🔄 Preparando download do raster {download_year}..."):
                        download_url, error = download_raster_bacia(download_year, download_resolution, geometry)
                        if download_url:
                            st.success(f"✅ Raster de {download_year} preparado para download!")
                            st.markdown(f'<div class="success-box"><h4>📋 Detalhes do Download:</h4><p><strong>Ano:</strong> {download_year}</p><p><strong>Resolução:</strong> {download_resolution} metros</p><p><strong>Formato:</strong> GeoTIFF</p><p><a href="{download_url}" target="_blank" style="color: #2196F3; font-weight: bold;">🎯 Clique aqui para baixar o arquivo</a></p></div>', unsafe_allow_html=True)
                        else:
                            st.error(f"❌ Erro ao preparar download: {error}")

        else:  # Multiplos rasters
            if not download_years:
                st.warning("⚠️ Selecione pelo menos um ano para download múltiplo.")
            else:
                if len(download_years) > max_downloads:
                    st.error(f"⚠️ Selecione no máximo {max_downloads} anos por download.")
                else:
                    col1, col2 = st.columns([3, 1])
                    with col1:
                        st.markdown(f"**Pronto para exportar:** {len(download_years)} anos, {download_resolution} m")
                        st.markdown(f"**Anos selecionados:** {', '.join(map(str, sorted(download_years)))}")
                    with col2:
                        download_button_text = "📦 Preparar ZIP" if create_zip else "🎯 Preparar rasters"
                        if st.button(download_button_text, use_container_width=True):
                            with st.spinner(f"🔄 Preparando download de {len(download_years)} rasters..."):
                                download_urls, error = download_multiple_rasters(download_years, download_resolution, geometry, max_downloads)
                                if download_urls:
                                    if create_zip:
                                        zip_buffer, error = create_zip_from_urls(download_urls)
                                        if zip_buffer:
                                            st.success(f"✅ ZIP com {len(download_urls)} rasters preparado!")
                                            zip_filename = f"rasters_pericuma_{datetime.now().strftime('%Y%m%d_%H%M')}.zip"
                                            st.download_button(label="📥 Baixar Arquivo ZIP", data=zip_buffer.getvalue(), file_name=zip_filename, mime="application/zip", use_container_width=True)
                                            st.markdown(f'<div class="success-box"><h4>📦 Conteúdo do ZIP:</h4><p><strong>Arquivos incluídos:</strong> {len(download_urls)} rasters</p><p><strong>Anos:</strong> {", ".join(map(str, sorted(download_years)))}</p><p><strong>Resolução:</strong> {download_resolution}m</p></div>', unsafe_allow_html=True)
                                        else:
                                            st.error(f"❌ Erro ao criar ZIP: {error}")
                                    else:
                                        st.success(f"✅ {len(download_urls)} rasters preparados para download!")
                                        st.markdown(f'<div class="success-box">{get_individual_download_links(download_urls)}</div>', unsafe_allow_html=True)
                                else:
                                    st.error(f"❌ Erro ao preparar downloads: {error}")

        st.markdown('</div>', unsafe_allow_html=True)

        # ===================== DOWNLOAD DE DADOS TABULARES =====================
        st.markdown("### 📋 Tabela e relatório")

        col1, col2 = st.columns(2)

        with col1:
            csv = df_water.to_csv(index=False).encode('utf-8')
            st.download_button("📥 Baixar CSV com áreas", data=csv, file_name=f"agua_pericuma_{datetime.now().strftime('%Y%m%d')}.csv", mime="text/csv", use_container_width=True)

        with col2:
            if correlation_result:
                report_text = f"""RELATÓRIO DE ANÁLISE - BACIA DO RIO PERICUMÃ
Data: {datetime.now().strftime('%d/%m/%Y %H:%M')}
Método de correlação: {correlation_method}

RESULTADOS DA CORRELAÇÃO:
- Coeficiente de correlação: {correlation_result['coeficiente']:.3f}
- Valor-p: {correlation_result['p_valor']:.4f}
- Força: {correlation_result['força']}
- Direção: {correlation_result['direção']}
- Tendência: {correlation_result['tendência']}
- Inclinação: {correlation_result['inclinação']:.3f} km²/ano

DADOS BRUTOS:
{df_water.to_string(index=False)}"""
                st.download_button("📄 Baixar relatório de correlação", data=report_text.encode('utf-8'), file_name=f"relatorio_correlacao_pericuma_{datetime.now().strftime('%Y%m%d')}.txt", mime="text/plain", use_container_width=True)

        # ===================== ANÁLISE DETALHADA =====================
        st.markdown("## 🔍 Análise detalhada")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### 📊 Dados completos")
            styled_df = df_water.style.format({"Área de Água (km²)": "{:,.2f}", "Área Total da Bacia (km²)": "{:,.2f}", "Percentual de Água (%)": "{:.3f}%"}).background_gradient(subset=["Área de Água (km²)"], cmap='Blues')
            st.dataframe(styled_df, use_container_width=True)

        with col2:
            st.markdown("### 📈 Estatísticas descritivas")
            stats_summary = {
                "Média": df_water["Área de Água (km²)"].mean(),
                "Máximo": df_water["Área de Água (km²)"].max(),
                "Mínimo": df_water["Área de Água (km²)"].min(),
                "Desvio Padrão": df_water["Área de Água (km²)"].std(),
                "Coeficiente de Variação": (df_water["Área de Água (km²)"].std() / df_water["Área de Água (km²)"].mean()) * 100,
                "Variação Total": f"{variation:+.1f}%"
            }
            for key, value in stats_summary.items():
                if isinstance(value, float):
                    if key == "Coeficiente de Variação":
                        st.metric(key, f"{value:.1f}%")
                    else:
                        st.metric(key, f"{value:,.2f} km²")
                else:
                    st.metric(key, value)

# ===================== RODAPÉ =====================
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #64748B; padding: 2rem 0;">
    <div style="display: flex; justify-content: center; gap: 1rem; margin-bottom: 1rem; flex-wrap: wrap;">
        <span style="background: #DBEAFE; color: #1E40AF; padding: 4px 12px; border-radius: 20px;">🗺️ MapBiomas Água Collection 4</span>
        <span style="background: #D1FAE5; color: #065F46; padding: 4px 12px; border-radius: 20px;">🛰️ Google Earth Engine</span>
        <span style="background: #CCFBF1; color: #0F766E; padding: 4px 12px; border-radius: 20px;">💧 ANA HidroWeb</span>
    </div>
    <p><strong> Análise de Água - Bacia do Rio Pericumã</strong></p>
    <p>Desenvolvido com MapBiomas Água Collection 4 e Google Earth Engine</p>
    <p>📅 Dados atualizados: 1985-2024 | 📏 Resolução: 30 metros</p>
    <p>📊 Análise de correlação: Pearson, Spearman e Kendall</p>
    <p>💾 Download: Rasters individuais ou múltiplos em lote</p>
</div>
""", unsafe_allow_html=True)