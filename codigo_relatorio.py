# =========================================================
# Relatório CAGED | Gerador de PDF
# Consome os longitudinais e gera PDF do exercício
# =========================================================

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional, Tuple, List, Dict

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.image as mpimg

import geopandas as gpd
from geobr import read_municipality


# =========================================================
# PARÂMETROS FIXOS DO PROJETO
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

MOV_LONG_PATH = Path(
    r"C:\Users\Caio Sousa\Codigos\Processo Seletivo Secretaria\caged_mov_dimensoes_longitudinal.csv"
)

SAL_LONG_PATH = Path(
    r"C:\Users\Caio Sousa\Codigos\Processo Seletivo Secretaria\caged_salario_medio_longitudinal.csv"
)

ICON_DIR = BASE_DIR / "icones"
ICON_ES = ICON_DIR / "icon_ES.png"
ICON_SP = ICON_DIR / "icon_SP.png"

OUT_DIR = BASE_DIR / "relatorios_pdf"
OUT_DIR.mkdir(parents=True, exist_ok=True)

UF_SP = 35


# =========================================================
# UTILITÁRIOS
# =========================================================

def parse_aaaamm(x: pd.Series) -> pd.Series:
    s = pd.to_numeric(x, errors="coerce")
    return s.astype("Int64")

def year_month_from_aaaamm(aaaamm: pd.Series) -> Tuple[pd.Series, pd.Series]:
    a = parse_aaaamm(aaaamm)
    ano = (a // 100).astype("Int64")
    mes = (a % 100).astype("Int64")
    return ano, mes

def fmt_int(x) -> str:
    if x is None or pd.isna(x):
        return ""
    try:
        return f"{int(round(float(x))):,}".replace(",", ".")
    except Exception:
        return ""

def fmt_pct(x) -> str:
    if x is None or pd.isna(x):
        return ""
    try:
        return f"{float(x)*100:.1f}%".replace(".", ",")
    except Exception:
        return ""

def ensure_exists(path: Path, label: str):
    if not path.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {label} -> {path}")

def safe_read_icon(path: Path):
    if path.exists():
        try:
            return mpimg.imread(str(path))
        except Exception:
            return None
    return None


# =========================================================
# LEITURA DOS DADOS
# =========================================================

def load_mov_long(path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        sep=",",
        decimal=".",
        low_memory=False,
        dtype={
            "nivel": "string",
            "uf": "string",
            "municipio": "string",
            "uf_nome": "string",
            "secao_cnae": "string",
            "secao_cnae_desc": "string",
            "secao_primaria": "string",
            "sexo_cat": "string",
            "fx_idade": "string",
            "esc_grupo": "string",
        },
    )
    if "data" in df.columns:
        df["data"] = parse_aaaamm(df["data"])
    if "uf" in df.columns:
        df["uf_num"] = pd.to_numeric(df["uf"], errors="coerce").astype("Int64")
    else:
        df["uf_num"] = pd.Series([pd.NA] * len(df), dtype="Int64")

    if "municipio" in df.columns:
        df["municipio_num"] = pd.to_numeric(df["municipio"], errors="coerce").astype("Int64")
    else:
        df["municipio_num"] = pd.Series([pd.NA] * len(df), dtype="Int64")

    for col in ["admissoes", "desligamentos", "saldo", "eventos"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df

def load_sal_long(path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        sep=",",
        decimal=".",
        low_memory=False,
        dtype={
            "nivel": "string",
            "uf": "string",
            "municipio": "string",
            "uf_nome": "string",
        },
    )
    if "data" in df.columns:
        df["data"] = parse_aaaamm(df["data"])
    if "uf" in df.columns:
        df["uf_num"] = pd.to_numeric(df["uf"], errors="coerce").astype("Int64")
    else:
        df["uf_num"] = pd.Series([pd.NA] * len(df), dtype="Int64")

    if "municipio" in df.columns:
        df["municipio_num"] = pd.to_numeric(df["municipio"], errors="coerce").astype("Int64")
    else:
        df["municipio_num"] = pd.Series([pd.NA] * len(df), dtype="Int64")

    for col in ["salario_medio", "salario_mediano", "n_sal_validos"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


# =========================================================
# SÉRIES UF
# =========================================================

def build_uf_series_mov(df_mov: pd.DataFrame) -> pd.DataFrame:
    d = df_mov.copy()
    d = d[d["nivel"].fillna("") == "uf"]
    d = d[d["data"].notna()]

    # Brasil como soma de todas as UFs incluindo SP
    br = (
        d.groupby("data", dropna=False)[["admissoes", "desligamentos", "saldo", "eventos"]]
        .sum(min_count=1)
        .reset_index()
    )
    br["linha"] = "Brasil"

    sp = d[d["uf_num"] == UF_SP].copy()
    sp = (
        sp.groupby("data", dropna=False)[["admissoes", "desligamentos", "saldo", "eventos"]]
        .sum(min_count=1)
        .reset_index()
    )
    sp["linha"] = "São Paulo"

    out = pd.concat([br, sp], ignore_index=True)
    out["ano"], out["mes"] = year_month_from_aaaamm(out["data"])
    out = out.sort_values(["linha", "data"])
    return out

def add_derived_windows(series_df: pd.DataFrame, metric: str) -> pd.DataFrame:
    s = series_df[["linha", "data", "ano", "mes", metric]].copy()
    s = s.sort_values(["linha", "data"])

    s["prev_mes"] = s.groupby("linha")[metric].shift(1)
    s["cres_mes"] = (s[metric] - s["prev_mes"]) / s["prev_mes"]
    s.loc[s["mes"] == 1, "cres_mes"] = np.nan

    s["ytd"] = s.groupby(["linha", "ano"])[metric].cumsum()
    s["ytd_prev_ano"] = s.groupby("linha")["ytd"].shift(12)
    s["cres_ytd"] = (s["ytd"] - s["ytd_prev_ano"]) / s["ytd_prev_ano"]

    s["sum12"] = (
        s.groupby("linha")[metric]
        .rolling(window=12, min_periods=12)
        .sum()
        .reset_index(level=0, drop=True)
    )
    s["sum12_prev"] = s.groupby("linha")["sum12"].shift(12)
    s["cres_12m"] = (s["sum12"] - s["sum12_prev"]) / s["sum12_prev"]

    return s


# =========================================================
# SETORIAL
# =========================================================

SETOR_MAP = {
    "Agricultura": ["agricultura", "pecuária", "produção florestal", "pesca", "aquicultura"],
    "Comércio": ["comércio", "reparação de veículos"],
    "Construção": ["construção"],
    "Indústria": ["indústria"],
    "Serviços": ["serviços", "administração pública", "educação", "saúde", "informação", "transporte",
                 "alojamento", "atividades financeiras", "atividades imobiliárias",
                 "atividades profissionais", "atividades administrativas", "artes", "serviços domésticos"],
}

def map_setor_primario(x: str) -> str:
    if x is None or pd.isna(x):
        return "Serviços"
    t = str(x).strip().lower()
    for setor, keys in SETOR_MAP.items():
        for k in keys:
            if t.startswith(k):
                return setor
    if t.startswith("agric"):
        return "Agricultura"
    if t.startswith("com"):
        return "Comércio"
    if t.startswith("cons"):
        return "Construção"
    if t.startswith("ind"):
        return "Indústria"
    return "Serviços"

def build_setorial_tables_sp(df_mov: pd.DataFrame, exercicio: int) -> Dict[str, pd.DataFrame]:
    ano_ex, mes_ex = int(exercicio // 100), int(exercicio % 100)

    d = df_mov.copy()
    d = d[(d["nivel"].fillna("") == "uf") & (d["uf_num"] == UF_SP)]
    d = d[d["data"].notna()]

    if "secao_primaria" not in d.columns:
        return {}

    d["setor"] = d["secao_primaria"].map(map_setor_primario)
    d["ano"], d["mes"] = year_month_from_aaaamm(d["data"])

    d_mes = d[d["data"] == exercicio].copy()
    g_mes = d_mes.groupby("setor")[["admissoes", "desligamentos", "saldo"]].sum(min_count=1)

    d_ytd = d[(d["ano"] == ano_ex) & (d["mes"] <= mes_ex)]
    g_ytd = d_ytd.groupby("setor")[["admissoes", "desligamentos", "saldo"]].sum(min_count=1)

    series_setor = (
        d.groupby(["data", "setor"])[["admissoes", "desligamentos", "saldo"]]
        .sum(min_count=1)
        .reset_index()
        .sort_values(["setor", "data"])
    )
    series_setor["ano"], series_setor["mes"] = year_month_from_aaaamm(series_setor["data"])

    for m in ["admissoes", "desligamentos", "saldo"]:
        series_setor[f"cres_mes_{m}"] = (
            (series_setor[m] - series_setor.groupby("setor")[m].shift(1))
            / series_setor.groupby("setor")[m].shift(1)
        )
    series_setor.loc[series_setor["mes"] == 1, [f"cres_mes_{m}" for m in ["admissoes", "desligamentos", "saldo"]]] = np.nan
    cres_mes_ex = series_setor[series_setor["data"] == exercicio].set_index("setor")

    tmp = series_setor.copy()
    tmp["ytd_adm"] = tmp.groupby(["setor", "ano"])["admissoes"].cumsum()
    tmp["ytd_desl"] = tmp.groupby(["setor", "ano"])["desligamentos"].cumsum()
    tmp["ytd_saldo"] = tmp.groupby(["setor", "ano"])["saldo"].cumsum()

    tmp["ytd_adm_prev"] = tmp.groupby("setor")["ytd_adm"].shift(12)
    tmp["ytd_desl_prev"] = tmp.groupby("setor")["ytd_desl"].shift(12)
    tmp["ytd_saldo_prev"] = tmp.groupby("setor")["ytd_saldo"].shift(12)

    tmp["cres_ytd_adm"] = (tmp["ytd_adm"] - tmp["ytd_adm_prev"]) / tmp["ytd_adm_prev"]
    tmp["cres_ytd_desl"] = (tmp["ytd_desl"] - tmp["ytd_desl_prev"]) / tmp["ytd_desl_prev"]
    tmp["cres_ytd_saldo"] = (tmp["ytd_saldo"] - tmp["ytd_saldo_prev"]) / tmp["ytd_saldo_prev"]

    cres_ytd_ex = tmp[tmp["data"] == exercicio].set_index("setor")

    setores_ord = ["Agricultura", "Comércio", "Construção", "Indústria", "Serviços"]

    def make_df(metric: str, cres_ytd_col: str):
        rows = []
        for sset in setores_ord:
            v_mes = g_mes[metric].get(sset, np.nan) if sset in g_mes.index else np.nan
            v_ytd = g_ytd[metric].get(sset, np.nan) if sset in g_ytd.index else np.nan
            c_mes = cres_mes_ex.get(f"cres_mes_{metric}", pd.Series(dtype="float64")).get(sset, np.nan)
            c_ytd = cres_ytd_ex.get(cres_ytd_col, pd.Series(dtype="float64")).get(sset, np.nan)

            rows.append({
                "Setor": sset,
                "Mes_valor": v_mes,
                "Mes_cres": c_mes,
                "YTD_valor": v_ytd,
                "YTD_cres": c_ytd,
            })
        return pd.DataFrame(rows)

    return {
        "admissoes": make_df("admissoes", "cres_ytd_adm"),
        "desligamentos": make_df("desligamentos", "cres_ytd_desl"),
        "saldo": make_df("saldo", "cres_ytd_saldo"),
    }


# =========================================================
# MAPAS
# =========================================================

def load_sp_municipal_geoms() -> gpd.GeoDataFrame:
    try:
        gdf = read_municipality(code_muni="SP", year=2020)
    except TypeError:
        gdf = read_municipality(code_muni="SP")
    return gdf.to_crs(4674)

def build_map_df_saldo_mun(df_mov: pd.DataFrame, exercicio: int) -> pd.DataFrame:
    ano_ex, mes_ex = int(exercicio // 100), int(exercicio % 100)

    d = df_mov.copy()
    d = d[d["nivel"].fillna("") == "municipio_sp"]
    d = d[d["data"].notna()]
    d["ano"], d["mes"] = year_month_from_aaaamm(d["data"])

    d = d[(d["ano"] == ano_ex) & (d["mes"] <= mes_ex)]

    out = (
        d.groupby("municipio_num", dropna=False)["saldo"]
        .sum(min_count=1)
        .reset_index()
        .rename(columns={"municipio_num": "code_muni", "saldo": "saldo_acum"})
    )
    out = out[out["code_muni"].notna()]
    out["code_muni"] = out["code_muni"].astype("Int64")
    return out

def build_map_df_sal_mun(df_sal: pd.DataFrame, exercicio: int) -> pd.DataFrame:
    d = df_sal.copy()
    d = d[(d["nivel"].fillna("") == "municipio_sp") & (d["data"] == exercicio)]

    out = (
        d.groupby("municipio_num", dropna=False)["salario_medio"]
        .mean()
        .reset_index()
        .rename(columns={"municipio_num": "code_muni", "salario_medio": "salario_medio_ex"})
    )
    out = out[out["code_muni"].notna()]
    out["code_muni"] = out["code_muni"].astype("Int64")
    return out


# =========================================================
# SEÇÃO EMPREGO EM TABELA PARA PDF
# =========================================================

def build_emprego_table(derived_df: pd.DataFrame, metric_key: str, exercicio: int) -> pd.DataFrame:
    d = derived_df.copy()
    d_ex = d[d["data"] == exercicio].copy()

    linhas = ["Brasil", "São Paulo"]
    rows = []

    for linha in linhas:
        sub = d_ex[d_ex["linha"] == linha]
        if sub.empty:
            rows.append({
                "Linha": linha,
                "Mes_valor": np.nan,
                "Mes_cres": np.nan,
                "YTD_valor": np.nan,
                "YTD_cres": np.nan,
                "12M_valor": np.nan,
                "12M_cres": np.nan,
            })
            continue

        r = sub.iloc[0]
        rows.append({
            "Linha": linha,
            "Mes_valor": r[metric_key],
            "Mes_cres": r["cres_mes"],
            "YTD_valor": r["ytd"],
            "YTD_cres": r["cres_ytd"],
            "12M_valor": r["sum12"],
            "12M_cres": r["cres_12m"],
        })

    return pd.DataFrame(rows)


def render_table_ax(ax, df: pd.DataFrame, title: str, exercicio: int):
    ax.axis("off")
    mes_ex = str(exercicio)[4:6]
    ano_ex = str(exercicio)[:4]

    show = df.copy()
    show[f"{mes_ex}/{ano_ex}"] = show["Mes_valor"].apply(fmt_int) + show["Mes_cres"].apply(lambda x: f" ({fmt_pct(x)})" if fmt_pct(x) else "")
    show["Acum. Ano"] = show["YTD_valor"].apply(fmt_int) + show["YTD_cres"].apply(lambda x: f" ({fmt_pct(x)})" if fmt_pct(x) else "")
    show["12 Meses"] = show["12M_valor"].apply(fmt_int) + show["12M_cres"].apply(lambda x: f" ({fmt_pct(x)})" if fmt_pct(x) else "")

    show = show[["Linha", f"{mes_ex}/{ano_ex}", "Acum. Ano", "12 Meses"]]

    table = ax.table(
        cellText=show.values,
        colLabels=show.columns,
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.4)

    ax.set_title(title, fontsize=13)


# =========================================================
# GRÁFICOS
# =========================================================

def plot_saldo_acum_estadual(ax, sp_monthly: pd.DataFrame, exercicio: int):
    s = sp_monthly.copy()
    s = s.sort_values("data")
    s["saldo_ytd"] = s.groupby("ano")["saldo"].cumsum()

    # Mantém observações até o mês do exercício no ano do exercício
    ano_ex, mes_ex = int(exercicio // 100), int(exercicio % 100)
    s = s[(s["ano"] < ano_ex) | ((s["ano"] == ano_ex) & (s["mes"] <= mes_ex))]

    for ano, g in s.groupby("ano"):
        ax.plot(g["mes"], g["saldo_ytd"], marker=None, label=str(int(ano)))

        # ponto por mês, exceto janeiro
        g_pts = g[g["mes"] != 1]
        ax.scatter(g_pts["mes"], g_pts["saldo_ytd"], s=18)

    ax.set_title("Saldo acumulado estadual de São Paulo", fontsize=12)
    ax.set_xlabel("Mês")
    ax.set_ylabel("Saldo acumulado no ano")
    ax.set_xticks(range(1, 13))
    ax.legend(ncol=6, fontsize=8, frameon=False)


def plot_salario_estadual(ax, df_sal: pd.DataFrame, exercicio: int):
    d = df_sal.copy()
    d = d[(d["nivel"].fillna("") == "uf") & (d["uf_num"] == UF_SP)]
    d = d[d["data"].notna()]

    d["ano"], d["mes"] = year_month_from_aaaamm(d["data"])
    d = d.sort_values(["ano", "mes"])

    ano_ex, mes_ex = int(exercicio // 100), int(exercicio % 100)
    d = d[(d["ano"] < ano_ex) | ((d["ano"] == ano_ex) & (d["mes"] <= mes_ex))]

    for ano, g in d.groupby("ano"):
        ax.plot(g["mes"], g["salario_medio"], label=str(int(ano)))

    ax.set_title("Salário médio estadual de São Paulo", fontsize=12)
    ax.set_xlabel("Mês")
    ax.set_ylabel("Salário médio")
    ax.set_xticks(range(1, 13))
    ax.legend(ncol=6, fontsize=8, frameon=False)


# =========================================================
# PÁGINAS DO PDF
# =========================================================

def page_capa(pdf: PdfPages, exercicio: int):
    fig = plt.figure(figsize=(11.69, 8.27))  # A4 paisagem
    ax = fig.add_subplot(111)
    ax.axis("off")

    ax.text(0.02, 0.90, "Relatório CAGED", fontsize=22, weight="bold")
    ax.text(0.02, 0.83, "Exercício", fontsize=12)
    ax.text(0.14, 0.83, f"{str(exercicio)[4:6]}/{str(exercicio)[:4]}", fontsize=12)

    img_es = safe_read_icon(ICON_ES)
    img_sp = safe_read_icon(ICON_SP)

    if img_es is not None:
        ax.imshow(img_es, extent=(0.80, 0.90, 0.86, 0.96), aspect="auto")
    if img_sp is not None:
        ax.imshow(img_sp, extent=(0.91, 0.99, 0.86, 0.96), aspect="auto")

    ax.text(
        0.02, 0.10,
        "Fonte operacional: Novo CAGED. Construção analítica via pipelines locais.",
        fontsize=9
    )

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def page_emprego(pdf: PdfPages, df_mov: pd.DataFrame, exercicio: int):
    uf_series = build_uf_series_mov(df_mov)

    derived_adm = add_derived_windows(uf_series, "admissoes")
    derived_des = add_derived_windows(uf_series, "desligamentos")
    derived_sal = add_derived_windows(uf_series, "saldo")

    tab_adm = build_emprego_table(derived_adm, "admissoes", exercicio)
    tab_des = build_emprego_table(derived_des, "desligamentos", exercicio)
    tab_sld = build_emprego_table(derived_sal, "saldo", exercicio)

    fig, axes = plt.subplots(3, 1, figsize=(11.69, 8.27))
    fig.suptitle("Emprego", fontsize=16, y=0.98)

    render_table_ax(axes[0], tab_adm, "Admissões", exercicio)
    render_table_ax(axes[1], tab_des, "Desligamentos", exercicio)
    render_table_ax(axes[2], tab_sld, "Saldo", exercicio)

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def page_saldo_acum_estadual(pdf: PdfPages, df_mov: pd.DataFrame, exercicio: int):
    uf_series = build_uf_series_mov(df_mov)
    sp_monthly = uf_series[uf_series["linha"] == "São Paulo"][["data", "ano", "mes", "saldo"]].copy()

    fig = plt.figure(figsize=(11.69, 8.27))
    ax = fig.add_subplot(111)

    plot_saldo_acum_estadual(ax, sp_monthly, exercicio)

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def page_setorial(pdf: PdfPages, df_mov: pd.DataFrame, exercicio: int):
    tables = build_setorial_tables_sp(df_mov, exercicio)
    if not tables:
        fig = plt.figure(figsize=(11.69, 8.27))
        ax = fig.add_subplot(111)
        ax.axis("off")
        ax.text(0.02, 0.90, "Setorial", fontsize=16, weight="bold")
        ax.text(0.02, 0.80, "Coluna secao_primaria não localizada.", fontsize=11)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)
        return

    fig, axes = plt.subplots(3, 1, figsize=(11.69, 8.27))
    fig.suptitle("Setorial de São Paulo", fontsize=16, y=0.98)

    def render_simple(ax, df, title):
        ax.axis("off")
        mes_ex = str(exercicio)[4:6]
        ano_ex = str(exercicio)[:4]

        show = df.copy()
        show[f"{mes_ex}/{ano_ex}"] = show["Mes_valor"].apply(fmt_int) + show["Mes_cres"].apply(
            lambda x: f" ({fmt_pct(x)})" if fmt_pct(x) else ""
        )
        show["Acum. Ano"] = show["YTD_valor"].apply(fmt_int) + show["YTD_cres"].apply(
            lambda x: f" ({fmt_pct(x)})" if fmt_pct(x) else ""
        )
        show = show[["Setor", f"{mes_ex}/{ano_ex}", "Acum. Ano"]]

        table = ax.table(
            cellText=show.values,
            colLabels=show.columns,
            cellLoc="center",
            loc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 1.4)
        ax.set_title(title, fontsize=13)

    render_simple(axes[0], tables["admissoes"], "Admissões")
    render_simple(axes[1], tables["desligamentos"], "Desligamentos")
    render_simple(axes[2], tables["saldo"], "Saldo")

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def page_map_saldo(pdf: PdfPages, df_mov: pd.DataFrame, exercicio: int):
    base_map = load_sp_municipal_geoms()
    agg = build_map_df_saldo_mun(df_mov, exercicio)
    gdf = base_map.merge(agg, on="code_muni", how="left")

    fig = plt.figure(figsize=(11.69, 8.27))
    ax = fig.add_subplot(111)

    gdf.plot(
        column="saldo_acum",
        ax=ax,
        legend=True,
        missing_kwds={"color": "lightgrey", "label": "Sem dado"},
    )
    ax.set_axis_off()
    ax.set_title("Saldo municipal acumulado no ano em São Paulo", fontsize=14)

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def page_salario_estadual(pdf: PdfPages, df_sal: pd.DataFrame, exercicio: int):
    fig = plt.figure(figsize=(11.69, 8.27))
    ax = fig.add_subplot(111)

    plot_salario_estadual(ax, df_sal, exercicio)

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def page_map_salario(pdf: PdfPages, df_sal: pd.DataFrame, exercicio: int):
    base_map = load_sp_municipal_geoms()
    agg = build_map_df_sal_mun(df_sal, exercicio)
    gdf = base_map.merge(agg, on="code_muni", how="left")

    fig = plt.figure(figsize=(11.69, 8.27))
    ax = fig.add_subplot(111)

    gdf.plot(
        column="salario_medio_ex",
        ax=ax,
        legend=True,
        missing_kwds={"color": "lightgrey", "label": "Sem dado"},
    )
    ax.set_axis_off()
    ax.set_title("Salário médio municipal em São Paulo no exercício", fontsize=14)

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


# =========================================================
# SELEÇÃO DO EXERCÍCIO
# =========================================================

def resolve_exercicio(df_mov: pd.DataFrame, df_sal: pd.DataFrame, arg: Optional[str]) -> int:
    ex_mov = sorted([int(x) for x in df_mov["data"].dropna().unique().tolist()])
    ex_sal = sorted([int(x) for x in df_sal["data"].dropna().unique().tolist()])

    exercicios = sorted(list(set(ex_mov).intersection(set(ex_sal))))
    if not exercicios:
        exercicios = sorted(list(set(ex_mov).union(set(ex_sal))))

    if not exercicios:
        raise ValueError("Não foi possível identificar exercícios disponíveis.")

    if arg:
        try:
            ex_arg = int(arg)
            if ex_arg in exercicios:
                return ex_arg
        except Exception:
            pass

    return exercicios[-1]


# =========================================================
# MAIN
# =========================================================

def main():
    ensure_exists(MOV_LONG_PATH, "Movimentação longitudinal")
    ensure_exists(SAL_LONG_PATH, "Salário médio longitudinal")

    df_mov = load_mov_long(MOV_LONG_PATH)
    df_sal = load_sal_long(SAL_LONG_PATH)

    arg_ex = sys.argv[1] if len(sys.argv) > 1 else None
    exercicio = resolve_exercicio(df_mov, df_sal, arg_ex)

    out_pdf = OUT_DIR / f"relatorio_caged_{exercicio}.pdf"

    with PdfPages(out_pdf) as pdf:
        page_capa(pdf, exercicio)
        page_emprego(pdf, df_mov, exercicio)
        page_saldo_acum_estadual(pdf, df_mov, exercicio)
        page_setorial(pdf, df_mov, exercicio)
        page_map_saldo(pdf, df_mov, exercicio)
        page_salario_estadual(pdf, df_sal, exercicio)
        page_map_salario(pdf, df_sal, exercicio)

    print(f"PDF gerado em: {out_pdf}")


if __name__ == "__main__":
    main()
