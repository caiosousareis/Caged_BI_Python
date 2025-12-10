# =========================================================
# Relatório CAGED | BI em Streamlit
# Baseado em 2 longitudinais:
# 1) caged_mov_dimensoes_longitudinal.csv
# 2) caged_salario_medio_longitudinal.csv
#
# Estratégia confirmada:
# - Linha São Paulo: SEMPRE derivada de nivel == "municipio_sp"
#   por agregação dos municípios.
# - Linha Brasil: soma de nivel == "uf" + SP reconstruído.
# - Salário linhas: média aritmética municipal para SP.
# - Mapa salário municipal: apenas mês selecionado,
#   usar salario_medio (não mediana).
#
# Correção crítica de mapas:
# - Merge municipal por chave de 6 dígitos
#   (longitudinal sem DV vs malha com DV).
#
# Botão "Gerar Relatório" chama:
#   codigo_relatorio.py
# =========================================================

from __future__ import annotations

import sys
import subprocess
from pathlib import Path
from typing import Dict, Optional, List

import numpy as np
import pandas as pd
import streamlit as st
import altair as alt
import plotly.express as px
import geopandas as gpd

# geobr python
try:
    from geobr import read_municipality
except Exception:
    read_municipality = None


# =========================================================
# CONFIG BÁSICA
# =========================================================

APP_TITLE = "Relatório CAGED"

BASE_DIR = Path(__file__).resolve().parent

MOV_LONG_PATH = BASE_DIR / "caged_mov_dimensoes_longitudinal.csv"
SAL_LONG_PATH = BASE_DIR / "caged_salario_medio_longitudinal.csv"

# ÍCONES
# Pasta confirmada pelo usuário:
ICON_DIR = Path(r"C:\Users\Caio Sousa\Codigos\Processo Seletivo Secretaria\Icones")
ICON_ES_PATH = ICON_DIR / "icon_ES.png"
ICON_SP_PATH = ICON_DIR / "icon_SP.png"

# ajuste para ícones claramente maiores
# pelo menos 4x do tamanho percebido anterior
ICON_WIDTH = 220

RELATORIO_SCRIPT = BASE_DIR / "codigo_relatorio.py"


# =========================================================
# ESTILO FORÇADO LIGHT MODE + CONTROLES + TOOLTIP
# =========================================================

st.set_page_config(
    page_title=APP_TITLE,
    layout="wide",
    initial_sidebar_state="expanded",
)

LIGHT_CSS = """
<style>
/* Base geral */
html, body, [class*="stApp"] {
    background: #ffffff !important;
    color: #111111 !important;
}

/* Área principal */
section.main > div {
    background: #ffffff !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #ffffff !important;
    color: #111111 !important;
}

/* Tipografia global */
h1, h2, h3, h4, h5, h6, p, span, label, div, small {
    color: #111111 !important;
}

/* Remove sombras e efeitos escuros herdados */
* {
    text-shadow: none !important;
}

/* Espaçamento */
.block-container {
    padding-top: 1.5rem !important;
    padding-bottom: 2rem !important;
}

/* Botões */
.stButton > button {
    background: #ffffff !important;
    color: #111111 !important;
    border: 1px solid #111111 !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
}

/* Selectbox e inputs baseweb */
div[data-baseweb="select"] > div {
    background-color: #ffffff !important;
    color: #111111 !important;
    border: 1px solid #111111 !important;
}

/* Texto interno do select */
div[data-baseweb="select"] span,
div[data-baseweb="select"] input {
    color: #111111 !important;
}

/* Dataframes e tabelas: fundo branco e texto preto */
[data-testid="stDataFrame"] {
    background: #ffffff !important;
    color: #111111 !important;
    border: 1px solid #111111 !important;
}
[data-testid="stDataFrame"] * {
    color: #111111 !important;
}

/* Vega/Altair tooltip */
.vega-tooltip {
    background: #ffffff !important;
    color: #111111 !important;
    border: 1px solid #111111 !important;
    box-shadow: none !important;
}

/* Plotly tooltip */
.js-plotly-plot .hoverlayer .hovertext {
    fill: #111111 !important;
}
</style>
"""
st.markdown(LIGHT_CSS, unsafe_allow_html=True)


# =========================================================
# UTILITÁRIOS DE DATA E CÓDIGOS
# =========================================================

def ensure_data_str(s: pd.Series) -> pd.Series:
    return (
        s.astype(str)
         .str.strip()
         .str.replace(r"\.0$", "", regex=True)
         .str.replace("nan", "", regex=False)
         .str.zfill(6)
    )

def data_to_year_month(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["data"] = ensure_data_str(d["data"])
    d = d[d["data"].str.len() == 6].copy()
    d["ano"] = d["data"].str[:4].astype(int)
    d["mes"] = d["data"].str[4:6].astype(int)
    d["data_dt"] = pd.to_datetime(d["ano"].astype(str) + "-" + d["mes"].astype(str) + "-01")
    return d

def last_available_month(df: pd.DataFrame) -> str:
    vals = sorted(df["data"].dropna().astype(str).unique().tolist())
    vals = [v for v in vals if len(v) == 6]
    return vals[-1] if vals else "202001"

def municipio_to_6(series: pd.Series) -> pd.Series:
    """
    Normaliza códigos municipais para chave de 6 dígitos.
    Evidência diagnóstica: longitudinal tende a usar 6 dígitos (sem DV),
    enquanto a malha geobr usa 7 dígitos (com DV).
    """
    s = (
        series.astype(str)
              .str.strip()
              .str.replace(r"\.0$", "", regex=True)
    )
    s = s.replace({"nan": "", "None": "", "<NA>": ""})

    # mantém apenas dígitos
    s = s.str.replace(r"\D+", "", regex=True)

    # regras de comprimento
    # 7 dígitos: remove DV
    s = s.where(s != "", other=pd.NA)

    def _to6(x: str) -> Optional[str]:
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return None
        x = str(x)
        if len(x) >= 7:
            return x[:6]
        if len(x) == 6:
            return x
        if len(x) < 6:
            return x.zfill(6)
        return x[:6]

    out = s.apply(_to6).astype("string")
    return out


# =========================================================
# LEITURA ROBUSTA DOS LONGITUDINAIS
# =========================================================

@st.cache_data(show_spinner=False)
def read_long_mov(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {path}")
    df = pd.read_csv(path, sep=",", low_memory=False)

    for c in ["data", "nivel", "uf", "municipio"]:
        if c in df.columns:
            df[c] = df[c].astype("string")

    for c in ["admissoes", "desligamentos", "saldo", "eventos"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=["data", "nivel"])
    df["data"] = ensure_data_str(df["data"])
    return df

@st.cache_data(show_spinner=False)
def read_long_sal(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {path}")
    df = pd.read_csv(path, sep=",", low_memory=False)

    for c in ["data", "nivel", "uf", "municipio"]:
        if c in df.columns:
            df[c] = df[c].astype("string")

    for c in ["salario_medio", "salario_mediano", "n_sal_validos"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=["data", "nivel"])
    df["data"] = ensure_data_str(df["data"])
    return df


# =========================================================
# CONSTRUÇÃO DAS LINHAS BRASIL E SP
# =========================================================

@st.cache_data(show_spinner=False)
def build_series_mov(df_mov: pd.DataFrame) -> pd.DataFrame:
    sp_mun = df_mov[df_mov["nivel"] == "municipio_sp"].copy()
    sp_state = (
        sp_mun.groupby("data", dropna=False)[["admissoes", "desligamentos", "saldo", "eventos"]]
              .sum()
              .reset_index()
    )
    sp_state["regiao"] = "São Paulo"

    uf = df_mov[df_mov["nivel"] == "uf"].copy()
    br_uf = (
        uf.groupby("data", dropna=False)[["admissoes", "desligamentos", "saldo", "eventos"]]
          .sum()
          .reset_index()
    )

    br = br_uf.merge(
        sp_state[["data", "admissoes", "desligamentos", "saldo", "eventos"]],
        on="data",
        how="left",
        suffixes=("", "_sp")
    )

    for c in ["admissoes", "desligamentos", "saldo", "eventos"]:
        br[c] = br[c].fillna(0) + br.get(f"{c}_sp", 0).fillna(0)

    br = br[["data", "admissoes", "desligamentos", "saldo", "eventos"]]
    br["regiao"] = "Brasil"

    out = pd.concat([br, sp_state], ignore_index=True)
    out = data_to_year_month(out)
    out = out.sort_values(["regiao", "data"])
    return out

@st.cache_data(show_spinner=False)
def build_series_sal(df_sal: pd.DataFrame) -> pd.DataFrame:
    sp_mun = df_sal[df_sal["nivel"] == "municipio_sp"].copy()
    sp_state = (
        sp_mun.groupby("data", dropna=False)["salario_medio"]
              .mean()
              .reset_index()
    )
    sp_state["regiao"] = "São Paulo"

    uf = df_sal[df_sal["nivel"] == "uf"].copy()
    br_uf = uf[["data", "uf", "salario_medio"]].copy()

    sp_add = sp_state.copy()
    sp_add["uf"] = "35"
    sp_add = sp_add[["data", "uf", "salario_medio"]]

    br_uf_plus = pd.concat([br_uf, sp_add], ignore_index=True)

    br = (
        br_uf_plus.groupby("data", dropna=False)["salario_medio"]
                  .mean()
                  .reset_index()
    )
    br["regiao"] = "Brasil"

    out = pd.concat([br, sp_state], ignore_index=True)
    out = data_to_year_month(out)
    out = out.sort_values(["regiao", "data"])
    return out


# =========================================================
# MÉTRICAS DE CRESCIMENTO
# =========================================================

def growth_mom(series: pd.Series) -> pd.Series:
    return series.pct_change()

def compute_ytd(df_reg: pd.DataFrame, value_col: str, year: int, month: int) -> float:
    d = df_reg[(df_reg["ano"] == year) & (df_reg["mes"] <= month)]
    return float(d[value_col].sum()) if not d.empty else 0.0

def compute_l12(df_reg: pd.DataFrame, value_col: str, end_dt: pd.Timestamp) -> float:
    start_dt = (end_dt - pd.DateOffset(months=11)).replace(day=1)
    d = df_reg[(df_reg["data_dt"] >= start_dt) & (df_reg["data_dt"] <= end_dt)]
    return float(d[value_col].sum()) if not d.empty else 0.0

def safe_pct(num: float, den: float) -> Optional[float]:
    if den is None or den == 0 or np.isnan(den):
        return None
    return (num / den) - 1.0


# =========================================================
# FORMATADORES
# =========================================================

def fmt_int(x: Optional[float]) -> str:
    if x is None or pd.isna(x):
        return "NA"
    return f"{int(round(x)):,}".replace(",", ".")

def fmt_pct(x: Optional[float]) -> str:
    if x is None or pd.isna(x):
        return "NA"
    return f"{x*100:.1f}%".replace(".", ",")


# =========================================================
# TABELAS DE EXERCÍCIO
# =========================================================

def build_emprego_table(series_mov: pd.DataFrame, exercise: str, metric: str) -> Dict[str, Dict[str, Optional[float]]]:
    d = series_mov[series_mov["regiao"].isin(["Brasil", "São Paulo"])].copy()
    d = d.sort_values(["regiao", "data_dt"])

    year = int(exercise[:4])
    month = int(exercise[4:6])
    ex_dt = pd.to_datetime(f"{year}-{month:02d}-01")

    out: Dict[str, Dict[str, Optional[float]]] = {}

    for reg in ["Brasil", "São Paulo"]:
        dr = d[d["regiao"] == reg].copy()

        cur = dr[dr["data"] == exercise]
        mes_val = float(cur[metric].iloc[0]) if not cur.empty else 0.0

        dr[f"{metric}_mom"] = growth_mom(dr[metric])
        cur_mom = dr[dr["data"] == exercise]
        mes_cres = None
        if not cur_mom.empty:
            mes_cres = cur_mom[f"{metric}_mom"].iloc[0]
            if month == 1:
                mes_cres = np.nan

        ytd_val = compute_ytd(dr, metric, year, month)
        ytd_prev = compute_ytd(dr, metric, year - 1, month)
        ytd_cres = safe_pct(ytd_val, ytd_prev)

        l12_val = compute_l12(dr, metric, ex_dt)
        l12_prev_end = (ex_dt - pd.DateOffset(months=12)).replace(day=1)
        l12_prev = compute_l12(dr, metric, l12_prev_end)
        l12_cres = safe_pct(l12_val, l12_prev)

        out[reg] = {
            "mes_valor": mes_val,
            "mes_crescimento": float(mes_cres) if mes_cres is not None and not pd.isna(mes_cres) else None,
            "ytd_valor": ytd_val,
            "ytd_crescimento": float(ytd_cres) if ytd_cres is not None else None,
            "l12_valor": l12_val,
            "l12_crescimento": float(l12_cres) if l12_cres is not None else None,
        }

    return out


# =========================================================
# SETORIAL SP
# =========================================================

SETORES_5 = ["Agricultura", "Comércio", "Construção", "Indústria", "Serviços"]

def map_setor_primario(x: str) -> Optional[str]:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    s = str(x).strip().lower()
    if s.startswith("agric"):
        return "Agricultura"
    if s.startswith("com"):
        return "Comércio"
    if s.startswith("const"):
        return "Construção"
    if s.startswith("ind"):
        return "Indústria"
    if s.startswith("serv"):
        return "Serviços"
    return None

@st.cache_data(show_spinner=False)
def build_setorial_sp(df_mov: pd.DataFrame) -> pd.DataFrame:
    d = df_mov[df_mov["nivel"] == "municipio_sp"].copy()
    if "secao_primaria" not in d.columns:
        d["secao_primaria"] = pd.NA

    d["setor5"] = d["secao_primaria"].astype("string").apply(map_setor_primario)
    d = d[d["setor5"].notna()].copy()

    agg = (
        d.groupby(["data", "setor5"], dropna=False)[["admissoes", "desligamentos", "saldo"]]
         .sum()
         .reset_index()
    )
    agg = data_to_year_month(agg)
    return agg


# =========================================================
# SALDO ACUMULADO ESTADUAL SP
# =========================================================

@st.cache_data(show_spinner=False)
def build_sp_saldo_ytd_series(df_mov: pd.DataFrame) -> pd.DataFrame:
    d = df_mov[df_mov["nivel"] == "municipio_sp"].copy()
    sp_month = (
        d.groupby("data", dropna=False)[["saldo"]]
         .sum()
         .reset_index()
    )
    sp_month = data_to_year_month(sp_month)
    sp_month = sp_month.sort_values("data_dt")
    sp_month["saldo_ytd"] = sp_month.groupby("ano")["saldo"].cumsum()
    return sp_month


# =========================================================
# GEOMETRIA SP COM CHAVES 7 E 6
# =========================================================

@st.cache_data(show_spinner=False)
def get_sp_municipalities_geo() -> gpd.GeoDataFrame:
    if read_municipality is None:
        raise ImportError("Pacote geobr não disponível no ambiente Python.")

    gdf = read_municipality(code_muni="all")

    cols = {c.lower(): c for c in gdf.columns}
    code_col = None
    for key in ["code_muni", "codigo_muni", "cd_mun", "code"]:
        if key in cols:
            code_col = cols[key]
            break
    if code_col is None:
        raise KeyError("Não foi possível identificar a coluna de código municipal na malha do geobr.")

    gdf = gdf.rename(columns={code_col: "code_muni"})

    gdf["code_muni"] = (
        gdf["code_muni"]
            .astype(str)
            .str.replace(r"\.0$", "", regex=True)
            .str.strip()
    )

    # chave 7 e 6
    gdf["code_muni_7"] = (
        gdf["code_muni"]
            .str.replace(r"\D+", "", regex=True)
            .str.zfill(7)
    )
    gdf["code_muni_6"] = gdf["code_muni_7"].str[:6]

    # filtra SP
    gdf = gdf[gdf["code_muni_7"].str.startswith("35", na=False)].copy()
    return gdf


# =========================================================
# MAPAS: INSUMOS MUNICIPAIS COM CHAVE 6
# =========================================================

@st.cache_data(show_spinner=False)
def build_sp_mun_saldo_ytd(df_mov: pd.DataFrame, exercise: str) -> pd.DataFrame:
    year = int(exercise[:4])
    month = int(exercise[4:6])

    d = df_mov[(df_mov["nivel"] == "municipio_sp")].copy()
    if "municipio" not in d.columns:
        raise KeyError("Coluna municipio ausente em movimentos longitudinal.")

    d["data"] = ensure_data_str(d["data"])
    d = data_to_year_month(d)

    d = d[(d["ano"] == year) & (d["mes"] <= month)]

    mun_ytd = (
        d.groupby("municipio", dropna=False)[["saldo"]]
         .sum()
         .reset_index()
         .rename(columns={"saldo": "saldo_ytd"})
    )

    mun_ytd["municipio_6"] = municipio_to_6(mun_ytd["municipio"])
    return mun_ytd[["municipio_6", "saldo_ytd"]]

@st.cache_data(show_spinner=False)
def build_sp_mun_salario_mes(df_sal: pd.DataFrame, exercise: str) -> pd.DataFrame:
    d = df_sal[(df_sal["nivel"] == "municipio_sp") & (df_sal["data"] == exercise)].copy()

    if "municipio" not in d.columns:
        raise KeyError("Coluna municipio ausente em salários longitudinal.")

    out = d[["municipio", "salario_medio"]].copy()
    out["municipio_6"] = municipio_to_6(out["municipio"])
    return out[["municipio_6", "salario_medio"]]


# =========================================================
# PLOTLY CHOROPLETH SP
# =========================================================

def plot_choropleth_sp(gdf: gpd.GeoDataFrame, value_col: str, title: str):
    geojson = gdf.__geo_interface__
    fig = px.choropleth(
        gdf,
        geojson=geojson,
        locations="code_muni_7",
        featureidkey="properties.code_muni_7" if "code_muni_7" in gdf.columns else None,
        color=value_col,
        color_continuous_scale="Reds",
        hover_name="name_muni" if "name_muni" in gdf.columns else "code_muni_7",
        title=title,
    )

    fig.update_geos(fitbounds="locations", visible=False)

    fig.update_layout(
        margin=dict(l=0, r=0, t=50, b=0),
        paper_bgcolor="white",
        plot_bgcolor="white",
        height=560,
        coloraxis_colorbar=dict(title="")
    )
    return fig


# =========================================================
# ALTair COM CORES CONTROLADAS
# =========================================================

def alt_line_emprego(df: pd.DataFrame, y: str, title: str):
    scale = alt.Scale(
        domain=["Brasil", "São Paulo"],
        range=["#222222", "#e57373"]  # São Paulo em vermelho leve
    )

    chart = (
        alt.Chart(df)
        .mark_line()
        .encode(
            x=alt.X("data_dt:T", title="Mês"),
            y=alt.Y(f"{y}:Q", title=None),
            color=alt.Color("regiao:N", scale=scale, legend=alt.Legend(title=None)),
            tooltip=["regiao:N", "data:N", alt.Tooltip(f"{y}:Q")]
        )
        .properties(title=title, height=280)
        .configure_view(strokeWidth=0)
        .configure(background="white")
        .configure_axis(labelColor="#111111", titleColor="#111111")
        .configure_title(color="#111111")
        .configure_legend(labelColor="#111111", titleColor="#111111")
    )
    return chart

def alt_line_generic(df: pd.DataFrame, x: str, y: str, color: str, title: str, height: int = 260, legend_size_mult: float = 1.0):
    chart = (
        alt.Chart(df)
        .mark_line()
        .encode(
            x=alt.X(x, title="Mês"),
            y=alt.Y(y, title=None),
            color=alt.Color(
                color,
                legend=alt.Legend(
                    title=None,
                    labelFontSize=int(12 * legend_size_mult),
                    titleFontSize=int(12 * legend_size_mult),
                )
            ),
            tooltip=[color, "ano", "mes", y] if "ano" in df.columns and "mes" in df.columns else [x, y, color]
        )
        .properties(title=title, height=height)
        .configure_view(strokeWidth=0)
        .configure(background="white")
        .configure_axis(labelColor="#111111", titleColor="#111111")
        .configure_title(color="#111111")
        .configure_legend(labelColor="#111111", titleColor="#111111")
    )
    return chart


# =========================================================
# TABELA EMPREGO COM DESTAQUE SP
# =========================================================

def emprego_table_df(table_dict: Dict[str, Dict[str, Optional[float]]]) -> pd.DataFrame:
    rows = []
    for reg in ["Brasil", "São Paulo"]:
        d = table_dict.get(reg, {})
        rows.append({
            "Região": reg,
            "Mês (valor)": fmt_int(d.get("mes_valor")),
            "Mês (crescimento)": fmt_pct(d.get("mes_crescimento")),
            "Acumulado no ano": fmt_int(d.get("ytd_valor")),
            "Acum. ano (crescimento)": fmt_pct(d.get("ytd_crescimento")),
            "Últimos 12 meses": fmt_int(d.get("l12_valor")),
            "12M (crescimento)": fmt_pct(d.get("l12_crescimento")),
        })
    return pd.DataFrame(rows)

def style_emprego_table(df: pd.DataFrame):
    def _row_style(row):
        if str(row.get("Região", "")) == "São Paulo":
            return ["background-color: #fde8e8; color: #111111;"] * len(row)
        return ["background-color: #ffffff; color: #111111;"] * len(row)

    return (
        df.style
          .apply(_row_style, axis=1)
          .set_table_styles([
              {"selector": "th", "props": "background-color: #ffffff; color: #111111; border: 1px solid #111111;"},
              {"selector": "td", "props": "border: 1px solid #111111;"},
              {"selector": "table", "props": "border-collapse: collapse; width: 100%;"},
          ])
    )


# =========================================================
# CABEÇALHO
# =========================================================

def render_header(exercise_label: str):
    col1, col2, col3, col4 = st.columns([3.4, 1.0, 1.0, 1.6], vertical_alignment="center")

    with col1:
        st.title(APP_TITLE)
        st.caption(f"Exercício: {exercise_label}")

    with col2:
        if ICON_ES_PATH.exists():
            st.image(str(ICON_ES_PATH), width=ICON_WIDTH)
        else:
            st.caption("icon_ES.png não encontrado")

    with col3:
        if ICON_SP_PATH.exists():
            st.image(str(ICON_SP_PATH), width=ICON_WIDTH)
        else:
            st.caption("icon_SP.png não encontrado")

    with col4:
        if st.button("Gerar Relatório", use_container_width=True):
            if RELATORIO_SCRIPT.exists():
                try:
                    subprocess.run(
                        [sys.executable, str(RELATORIO_SCRIPT), "--competencia", exercise_label.replace("-", "")],
                        check=False
                    )
                    st.success("Comando de geração de PDF acionado.")
                except Exception as e:
                    st.error(f"Falha ao chamar codigo_relatorio.py: {e}")
            else:
                st.warning("codigo_relatorio.py não encontrado no diretório do app.")


# =========================================================
# MAIN APP
# =========================================================

def main():
    # 1) Carrega dados
    df_mov = read_long_mov(MOV_LONG_PATH)
    df_sal = read_long_sal(SAL_LONG_PATH)

    # 2) Último mês e seletor
    last_mov = last_available_month(df_mov)
    last_sal = last_available_month(df_sal)
    last_m = max(last_mov, last_sal)

    all_comps = sorted(set(df_mov["data"].unique().tolist()) | set(df_sal["data"].unique().tolist()))
    all_comps = [c for c in all_comps if isinstance(c, str) and len(c) == 6]

    with st.sidebar:
        st.header("Seleção de exercício")
        exercise = st.selectbox(
            "Competência (AAAAMM)",
            options=all_comps,
            index=all_comps.index(last_m) if last_m in all_comps else len(all_comps) - 1
        )

    ex_label = f"{exercise[:4]}-{exercise[4:6]}"
    ex_year = int(exercise[:4])
    ex_month = int(exercise[4:6])

    # 3) Cabeçalho
    render_header(ex_label)

    st.divider()

    # 4) Séries Brasil e SP
    series_mov = build_series_mov(df_mov)
    series_sal = build_series_sal(df_sal)

    # =====================================================
    # SEÇÃO EMPREGO
    # =====================================================

    st.header("Emprego")

    t_adm = build_emprego_table(series_mov, exercise, "admissoes")
    t_des = build_emprego_table(series_mov, exercise, "desligamentos")
    t_sld = build_emprego_table(series_mov, exercise, "saldo")

    # agora empilhado, não lado a lado
    st.subheader("Admissões")
    df_adm = emprego_table_df(t_adm)
    st.dataframe(
        style_emprego_table(df_adm),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Desligamentos")
    df_des = emprego_table_df(t_des)
    st.dataframe(
        style_emprego_table(df_des),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Saldo")
    df_sld = emprego_table_df(t_sld)
    st.dataframe(
        style_emprego_table(df_sld),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Séries mensais")

    d_plot = series_mov[series_mov["regiao"].isin(["Brasil", "São Paulo"])].copy()
    d_plot = d_plot.sort_values(["regiao", "data_dt"])

    ch1 = alt_line_emprego(d_plot, "admissoes", "Admissões")
    ch2 = alt_line_emprego(d_plot, "desligamentos", "Desligamentos")
    ch3 = alt_line_emprego(d_plot, "saldo", "Saldo")

    st.altair_chart(ch1, use_container_width=True)
    st.altair_chart(ch2, use_container_width=True)
    st.altair_chart(ch3, use_container_width=True)

    # =====================================================
    # SEÇÃO SALDO ACUMULADO ESTADUAL
    # =====================================================

    st.header("Saldo acumulado estadual")

    sp_saldo_ytd = build_sp_saldo_ytd_series(df_mov)

    # legenda com tamanho dobrado
    ch_ytd = alt_line_generic(
        sp_saldo_ytd,
        x="mes:O",
        y="saldo_ytd:Q",
        color="ano:N",
        title="Saldo acumulado no ano por mês | SP",
        height=340,
        legend_size_mult=2.0
    ).encode(
        x=alt.X("mes:O", title="Mês"),
        y=alt.Y("saldo_ytd:Q", title="Saldo acumulado no ano"),
        tooltip=["ano:N", "mes:O", "saldo_ytd:Q"]
    )

    st.altair_chart(ch_ytd, use_container_width=True)

    # =====================================================
    # SEÇÃO SETORIAL SP
    # =====================================================

    st.header("Setorial")

    set_sp = build_setorial_sp(df_mov)

    set_sp_ex = set_sp[(set_sp["ano"] == ex_year)].copy()

    set_mes = (
        set_sp_ex[set_sp_ex["mes"] == ex_month]
        .groupby("setor5")[["admissoes", "desligamentos", "saldo"]]
        .sum()
        .reset_index()
        .rename(columns={
            "admissoes": "Admissões mês",
            "desligamentos": "Desligamentos mês",
            "saldo": "Saldo mês"
        })
    )

    set_ytd = (
        set_sp_ex[set_sp_ex["mes"] <= ex_month]
        .groupby("setor5")[["admissoes", "desligamentos", "saldo"]]
        .sum()
        .reset_index()
        .rename(columns={
            "admissoes": "Admissões YTD",
            "desligamentos": "Desligamentos YTD",
            "saldo": "Saldo YTD"
        })
    )

    set_tbl = pd.merge(set_mes, set_ytd, on="setor5", how="outer").fillna(0)
    set_tbl = set_tbl[set_tbl["setor5"].isin(SETORES_5)].copy()

    # crescimento mês a mês
    all_comp_sorted = sorted(all_comps)
    prev_comp = None
    if exercise in all_comp_sorted:
        idx = all_comp_sorted.index(exercise)
        if idx > 0:
            prev_comp = all_comp_sorted[idx - 1]

    def build_set_snapshot(comp: Optional[str]) -> pd.DataFrame:
        if not comp:
            return pd.DataFrame(columns=["setor5", "adm", "desl", "sld"])
        d = set_sp[set_sp["data"] == comp].copy()
        if d.empty:
            return pd.DataFrame(columns=["setor5", "adm", "desl", "sld"])
        g = d.groupby("setor5")[["admissoes", "desligamentos", "saldo"]].sum().reset_index()
        return g.rename(columns={"admissoes": "adm", "desligamentos": "desl", "saldo": "sld"})

    set_prev = build_set_snapshot(prev_comp)
    set_cur = build_set_snapshot(exercise)

    set_growth = pd.merge(set_cur, set_prev, on="setor5", how="left", suffixes=("_cur", "_prev"))

    def _pct(cur, prev):
        return (cur / prev) - 1 if prev and prev != 0 else np.nan

    set_growth["Admissões mês %"] = set_growth.apply(lambda r: _pct(r.get("adm_cur", 0), r.get("adm_prev", 0)), axis=1)
    set_growth["Desligamentos mês %"] = set_growth.apply(lambda r: _pct(r.get("desl_cur", 0), r.get("desl_prev", 0)), axis=1)
    set_growth["Saldo mês %"] = set_growth.apply(lambda r: _pct(r.get("sld_cur", 0), r.get("sld_prev", 0)), axis=1)

    # YTD crescimento contra ano anterior mesma janela
    set_prev_year = set_sp[(set_sp["ano"] == ex_year - 1) & (set_sp["mes"] <= ex_month)].copy()
    set_prev_year = (
        set_prev_year.groupby("setor5")[["admissoes", "desligamentos", "saldo"]]
                     .sum()
                     .reset_index()
                     .rename(columns={
                         "admissoes": "Admissões YTD prev",
                         "desligamentos": "Desligamentos YTD prev",
                         "saldo": "Saldo YTD prev"
                     })
    )

    set_tbl = pd.merge(set_tbl, set_prev_year, on="setor5", how="left").fillna(0)

    set_tbl["Admissões YTD %"] = set_tbl.apply(lambda r: _pct(r.get("Admissões YTD", 0), r.get("Admissões YTD prev", 0)), axis=1)
    set_tbl["Desligamentos YTD %"] = set_tbl.apply(lambda r: _pct(r.get("Desligamentos YTD", 0), r.get("Desligamentos YTD prev", 0)), axis=1)
    set_tbl["Saldo YTD %"] = set_tbl.apply(lambda r: _pct(r.get("Saldo YTD", 0), r.get("Saldo YTD prev", 0)), axis=1)

    set_tbl = pd.merge(
        set_tbl,
        set_growth[["setor5", "Admissões mês %", "Desligamentos mês %", "Saldo mês %"]],
        on="setor5",
        how="left"
    )

    # tabela final mais legível
    set_tbl = set_tbl.rename(columns={"setor5": "Setor"})
    set_tbl = set_tbl.sort_values("Setor")

    cols_display = [
        "Setor",
        "Admissões mês", "Admissões mês %",
        "Desligamentos mês", "Desligamentos mês %",
        "Saldo mês", "Saldo mês %",
        "Admissões YTD", "Admissões YTD %",
        "Desligamentos YTD", "Desligamentos YTD %",
        "Saldo YTD", "Saldo YTD %",
    ]

    # formatação leve para visual
    tbl_show = set_tbl[cols_display].copy()

    st.dataframe(
        tbl_show,
        use_container_width=True,
        hide_index=True
    )

    # =====================================================
    # SEÇÃO MAPAS
    # =====================================================

    st.header("Mapas")

    try:
        sp_geo = get_sp_municipalities_geo()

        mun_saldo_ytd = build_sp_mun_saldo_ytd(df_mov, exercise)
        g1 = sp_geo.merge(
            mun_saldo_ytd,
            left_on="code_muni_6",
            right_on="municipio_6",
            how="left"
        )
        g1["saldo_ytd"] = pd.to_numeric(g1["saldo_ytd"], errors="coerce")

        mun_sal_mes = build_sp_mun_salario_mes(df_sal, exercise)
        g2 = sp_geo.merge(
            mun_sal_mes,
            left_on="code_muni_6",
            right_on="municipio_6",
            how="left"
        )
        g2["salario_medio"] = pd.to_numeric(g2["salario_medio"], errors="coerce")

        mcol1, mcol2 = st.columns(2, gap="large")

        with mcol1:
            fig1 = plot_choropleth_sp(
                g1,
                "saldo_ytd",
                f"Saldo acumulado no ano | SP | {ex_year} até {ex_month:02d}"
            )
            st.plotly_chart(fig1, use_container_width=True)

        with mcol2:
            fig2 = plot_choropleth_sp(
                g2,
                "salario_medio",
                f"Salário médio | Municípios SP | {exercise}"
            )
            st.plotly_chart(fig2, use_container_width=True)

    except Exception as e:
        st.warning(
            "Falha na construção dos mapas. "
            "Detalhe técnico: "
            f"{e}"
        )

    # =====================================================
    # SEÇÃO SALÁRIO MÉDIO ESTADUAL
    # =====================================================

    st.header("Salário médio estadual")

    # restrição solicitada para contornar efeito de outlier
    sal_plot = series_sal[series_sal["regiao"].isin(["Brasil", "São Paulo"])].copy()
    sal_plot = sal_plot[sal_plot["ano"] >= 2024].copy()
    sal_plot = sal_plot.sort_values(["regiao", "data_dt"])

    # cores consistentes com emprego
    scale_sal = alt.Scale(
        domain=["Brasil", "São Paulo"],
        range=["#222222", "#e57373"]
    )

    ch_sal = (
        alt.Chart(sal_plot)
        .mark_line()
        .encode(
            x=alt.X("data_dt:T", title="Mês"),
            y=alt.Y("salario_medio:Q", title="Salário médio"),
            color=alt.Color("regiao:N", scale=scale_sal, legend=alt.Legend(title=None)),
            tooltip=["regiao:N", "data:N", "salario_medio:Q"]
        )
        .properties(title="Salário médio estadual", height=300)
        .configure_view(strokeWidth=0)
        .configure(background="white")
        .configure_axis(labelColor="#111111", titleColor="#111111")
        .configure_title(color="#111111")
        .configure_legend(labelColor="#111111", titleColor="#111111")
    )

    st.altair_chart(ch_sal, use_container_width=True)

    # =====================================================
    # DIAGNÓSTICO OPERACIONAL RESUMIDO
    # =====================================================

    with st.expander("Diagnóstico operacional"):
        st.write("Movimentos:", df_mov.shape)
        st.write("Salários:", df_sal.shape)
        st.write("Último mês detectado:", last_m)
        st.write("Níveis Movimentos:", sorted(df_mov["nivel"].dropna().unique().tolist()))
        st.write("Níveis Salários:", sorted(df_sal["nivel"].dropna().unique().tolist()))
        st.write("Chave mapas:", "merge municipal por 6 dígitos")


if __name__ == "__main__":
    main()

