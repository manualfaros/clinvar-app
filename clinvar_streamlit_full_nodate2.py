
from __future__ import annotations
import io, re, base64
from typing import Optional, Tuple
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt

# ----------------------------
# Page config
# ----------------------------
st.set_page_config(page_title="ClinVar EDA (sin fechas)", page_icon="🧬", layout="wide")

# ----------------------------
# Altair theme
# ----------------------------
def make_alt_theme():
    def _theme():
        return {"config": {
            "axis": {"labelFontSize": 12, "titleFontSize": 13},
            "legend": {"labelFontSize": 12, "titleFontSize": 13},
            "view": {"strokeWidth": 0},
            "title": {"fontSize": 16}
        }}
    return _theme
alt.themes.register("clean", make_alt_theme()); alt.themes.enable("clean")

# ----------------------------
# Utils
# ----------------------------
def bytes_download_link(data: bytes, filename: str, label: str) -> str:
    b64 = base64.b64encode(data).decode()
    return f'<a download="{filename}" href="data:file/octet-stream;base64,{b64}">{label}</a>'

@st.cache_data(show_spinner=False)
def read_table(file, sep: Optional[str], low_memory: bool, nrows_preview: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    name = file.name.lower()
    if name.endswith((".xlsx",".xls")):
        df = pd.read_excel(file)
    else:
        if sep is None or sep == "auto":
            sniff = pd.read_csv(file, sep=None, engine="python", nrows=1000)
            file.seek(0)
            df = pd.read_csv(file, sep=sniff.attrs.get("delimiter", ","), low_memory=low_memory)
        else:
            df = pd.read_csv(file, sep=sep, low_memory=low_memory)
    return df, df.head(nrows_preview).copy()

def normalize_class_from_clnsig_like(val: str) -> str | None:
    if pd.isna(val): return None
    labels = []
    parts = str(val).lower().replace(" ", "_").split("|")
    for p in parts:
        if ":" in p: p = p.split(":")[-1]
        for sp in re.split(r"[+/]", p.strip()):
            if not sp: continue
            if "conflict" in sp: out = "Conflicting"
            elif "uncertain" in sp or "vus" in sp: out = "Uncertain significance"
            elif "likely_pathogenic" in sp: out = "Likely pathogenic"
            elif sp == "pathogenic": out = "Pathogenic"
            elif "likely_benign" in sp: out = "Likely benign"
            elif sp == "benign": out = "Benign"
            else: out = sp.replace("_"," ").title()
            if out not in labels: labels.append(out)
    return "|".join(labels) if labels else None

def first_label(x: str):
    if pd.isna(x): return np.nan
    return str(x).split("|")[0].strip()

def ensure_class_norm(df: pd.DataFrame) -> pd.DataFrame:
    if "CLASS_norm" in df.columns:
        if "CLASS_first" not in df.columns:
            df = df.copy(); df["CLASS_first"] = df["CLASS_norm"].map(first_label)
        return df
    df = df.copy()
    src = next((c for c in ["CLNSIGINCL","CLNSIG","CLNSIGCONF","CLNSIGCONFIDENCE"] if c in df.columns), None)
    if src is not None:
        df["CLASS_norm"] = df[src].map(normalize_class_from_clnsig_like)
    elif "CLASS" in df.columns:
        def map01(v):
            try:
                return "Pathogenic" if float(v) >= 0.5 else "Benign"
            except Exception:
                return None
        df["CLASS_norm"] = df["CLASS"].map(map01)
    else:
        df["CLASS_norm"] = np.nan
    df["CLASS_first"] = df["CLASS_norm"].map(first_label)
    return df

# ----------------------------
# Sidebar: load + filters (no date)
# ----------------------------
st.sidebar.title("⚙️ Carga y filtros")
uploaded = st.sidebar.file_uploader("Sube ClinVar (CSV/TSV/TXT/XLSX)", type=["csv","tsv","txt","xlsx","xls"])
sep_choice = st.sidebar.selectbox("Separador", ["auto", ",", ";", "\\t", "|"])
low_memory = st.sidebar.checkbox("low_memory (lectura CSV)", value=True)
preview_n = st.sidebar.number_input("Filas de previsualización", 5, 200, 10)

df = None; preview = None
if uploaded is not None:
    sep = None if sep_choice=="auto" else ("\t" if sep_choice=="\\t" else sep_choice)
    try:
        df, preview = read_table(uploaded, sep, low_memory, preview_n)
        st.sidebar.success(f"Cargado: {df.shape[0]} filas × {df.shape[1]} columnas")
        df = ensure_class_norm(df)
        # --- Session state: guarda original y activa ---
        if 'df_orig_loaded' not in st.session_state:
            st.session_state['df_orig_loaded'] = True
            st.session_state['df_orig_shape'] = (df.shape[0], df.shape[1])
            st.session_state['df_active_is_filtered'] = False
        st.session_state['df_orig'] = df.copy()
        if 'df_active' not in st.session_state:
            st.session_state['df_active'] = df.copy()
    except Exception as e:
        st.sidebar.error(f"Error leyendo archivo: {e}")

# Global filters (no date)
# Usa df_active si existe
if df is not None:
    base_df = st.session_state.get('df_active', df)
    df = base_df.copy()

    with st.sidebar:
        st.markdown("### 🔎 Filtros globales")
        if st.session_state.get('df_active_is_filtered', False):
            st.success('Usando dataset FILTRADO por NA')
            if st.button('Restablecer dataset original'):
                st.session_state['df_active'] = st.session_state.get('df_orig', df).copy()
                st.session_state['df_active_is_filtered'] = False
                st.rerun()
        else:
            st.info('Usando dataset original')

        genes_sel = []
        if "SYMBOL" in df.columns:
            genes_sel = st.multiselect("Genes (SYMBOL)",
                sorted(df["SYMBOL"].dropna().astype(str).unique().tolist()))
        impact_sel = st.multiselect("IMPACT",
            sorted(df["IMPACT"].dropna().astype(str).unique().tolist()) if "IMPACT" in df.columns else [])
        cons_sel = st.multiselect("Consequence",
            sorted(df["Consequence"].dropna().astype(str).unique().tolist()) if "Consequence" in df.columns else [])
    mask = pd.Series(True, index=df.index)
    if genes_sel: mask &= df["SYMBOL"].astype(str).isin(genes_sel)
    if impact_sel: mask &= df["IMPACT"].astype(str).isin(impact_sel)
    if cons_sel: mask &= df["Consequence"].astype(str).isin(cons_sel)
    df = df.loc[mask].copy()
    st.sidebar.info(f"Filtrado global: {df.shape[0]} filas")

# ----------------------------
# Tabs
# ----------------------------
tabs = st.tabs([
    "🔎 Exploración",
    "🧼 Limpieza NA",
    "🧩 Clases clínicas",
    "🧬 Heterogeneidad por gen",
    "✅ Concordancia",
    "🔍 Explorador por gen"
])

# ----------------------------
# Exploración
# ----------------------------
with tabs[0]:
    st.header("🔎 Exploración")
    if df is None:
        st.info("Sube un archivo para comenzar.")
    else:
        st.subheader("Preview")
        st.dataframe(preview if preview is not None else df.head(10), use_container_width=True)
        st.subheader("Tipos de dato")
        dtypes = pd.DataFrame(df.dtypes, columns=["dtype"]).reset_index().rename(columns={"index":"column"})
        st.dataframe(dtypes, use_container_width=True)
        st.subheader("Valores nulos por columna (Top 20)")
        na_counts = df.isna().mean().sort_values(ascending=False).head(20) * 100
        st.bar_chart(na_counts, use_container_width=True)

# ----------------------------
# Limpieza NA
# ----------------------------
with tabs[1]:
    st.header("🧼 Filtro de filas/columnas con demasiados NA")
    if df is None:
        st.info("Sube un archivo para ver esta sección.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            thr_row = st.slider("Máx. % NA permitido por **fila**", 0, 100, 40, 5)
        with col2:
            thr_col = st.slider("Máx. % NA permitido por **columna**", 0, 100, 60, 5)
        # Calcular porcentajes
        row_na_pct = df.isna().mean(axis=1) * 100
        col_na_pct = df.isna().mean(axis=0) * 100
        # Filtrar columnas primero
        keep_cols = col_na_pct[col_na_pct <= thr_col].index.tolist()
        df_cols = df[keep_cols].copy()
        # Luego filtrar filas
        keep_rows = (df_cols.isna().mean(axis=1) * 100) <= thr_row
        df_clean = df_cols.loc[keep_rows].copy()
        st.write(f"**Resultado**: {df_clean.shape[0]} filas × {df_clean.shape[1]} columnas "
                 f"(de {df.shape[0]}×{df.shape[1]})")
        st.dataframe(df_clean.head(100), use_container_width=True)

        # Descarga
        out = io.StringIO(); df_clean.to_csv(out, index=False)
        st.markdown(bytes_download_link(out.getvalue().encode(), "clinvar_clean.csv", "⬇️ Descargar filtrado (.csv)"),
                    unsafe_allow_html=True)

# ----------------------------
# Clases clínicas
# ----------------------------
with tabs[2]:
    st.header("🧩 Clases clínicas desde CLNSIGINCL → CLASS_norm")
    if df is None:
        st.info("Sube un archivo para ver esta sección.")
    else:
        if "CLASS_norm" not in df.columns:
            st.warning("CLASS_norm no encontrado. Asegúrate de tener CLNSIGINCL/CLNSIG o revisa la lectura de datos.")
        else:
            st.subheader("Distribución de CLASS_norm")
            work = df.copy()
            work["__cls__"] = work["CLASS_norm"].astype(str).str.split("|")
            work = work.explode("__cls__"); work["__cls__"] = work["__cls__"].str.strip()
            vc = work["__cls__"].fillna("NA").value_counts().reset_index()
            vc.columns = ["CLASS", "count"]
            st.dataframe(vc, use_container_width=True)
            chart = alt.Chart(vc).mark_bar().encode(
                x=alt.X("CLASS:N", sort='-y'),
                y=alt.Y("count:Q"),
                tooltip=["CLASS","count"]
            )
            st.altair_chart(chart, use_container_width=True)
            st.subheader("Top genes (por nº de variantes)")
            if "SYMBOL" in df.columns:
                topg = df["SYMBOL"].fillna("NA").value_counts().head(30).reset_index()
                topg.columns = ["SYMBOL","count"]
                st.dataframe(topg, use_container_width=True)
                gchart = alt.Chart(topg).mark_bar().encode(
                    x=alt.X("SYMBOL:N", sort='-y'),
                    y=alt.Y("count:Q"),
                    tooltip=["SYMBOL","count"]
                )
                st.altair_chart(gchart, use_container_width=True)

# ----------------------------
# Heterogeneidad por gen
# ----------------------------
with tabs[3]:
    st.header("🧬 Heterogeneidad por gen")
    if df is None:
        st.info("Sube un archivo para ver esta sección.")
    else:
        if "SYMBOL" not in df.columns or "CLASS_norm" not in df.columns:
            st.warning("Se requieren columnas 'SYMBOL' y 'CLASS_norm'.")
        else:
            dfg = df.dropna(subset=["SYMBOL"]).copy()
            dfg["__cls__"] = dfg["CLASS_norm"].astype(str).str.split("|")
            dfg = dfg.explode("__cls__"); dfg["__cls__"] = dfg["__cls__"].str.strip()

            by_gene = (dfg.groupby("SYMBOL", dropna=False)
                         .agg(n_variants=("CLASS_norm","size"),
                              n_clases_distintas=("__cls__", lambda s: len(set([v for v in s if pd.notna(v)]))))
                         ).reset_index()
            def disc_gene(s):
                ss = set([v for v in s if pd.notna(v)])
                has_pat = any(v in {"Pathogenic","Likely pathogenic"} for v in ss)
                has_ben = any(v in {"Benign","Likely benign"} for v in ss)
                return int(has_pat and has_ben)
            disc_by_gene = dfg.groupby("SYMBOL")["__cls__"].apply(disc_gene).reset_index(name="discordancia_interna")
            agg = by_gene.merge(disc_by_gene, on="SYMBOL", how="left").fillna({"discordancia_interna":0})
            agg = agg.sort_values(["discordancia_interna","n_clases_distintas","n_variants"], ascending=[False,False,False])

            st.subheader("Resumen por gen")
            top_n = st.slider("Mostrar Top N", 10, 200, 50, key="het_topn")
            st.dataframe(agg.head(top_n)[["SYMBOL","n_variants","n_clases_distintas","discordancia_interna"]],
                         use_container_width=True)

            st.subheader("Top genes por nº de clases distintas")
            top_k = st.slider("Top K", 10, 200, 30, key="het_topk")
            _p = agg.head(top_k)[["SYMBOL","n_clases_distintas","n_variants"]].copy()
            _p["n_clases_distintas"] = _p["n_clases_distintas"].astype(int); _p["n_variants"] = _p["n_variants"].astype(int)
            chart = alt.Chart(_p).mark_bar().encode(
                x=alt.X("SYMBOL:N", sort='-y', title="Gen"),
                y=alt.Y("n_clases_distintas:Q", title="Nº clases distintas"),
                tooltip=[alt.Tooltip("SYMBOL:N"), alt.Tooltip("n_clases_distintas:Q"), alt.Tooltip("n_variants:Q")]
            ).properties(height=400)
            st.altair_chart(chart, use_container_width=True)

            st.subheader("Distribución de clases por gen (apilada)")
            classes_top = (dfg.groupby(["SYMBOL","__cls__"]).size().reset_index(name="count"))
            keep = agg.head(top_k)["SYMBOL"].tolist()
            classes_top = classes_top[classes_top["SYMBOL"].isin(keep)]
            bar_stack = alt.Chart(classes_top).mark_bar().encode(
                x=alt.X("SYMBOL:N", sort=keep, title="Gen"),
                y=alt.Y("count:Q", stack="zero", title="Frecuencia"),
                color=alt.Color("__cls__:N", title="CLASS"),
                tooltip=["SYMBOL","__cls__","count"]
            ).properties(height=420)
            st.altair_chart(bar_stack, use_container_width=True)

            st.subheader("Balance Patogénica/Benigna por gen y entropía")
            def map_bin(cls: str) -> str:
                if cls in {"Pathogenic","Likely pathogenic"}: return "Patogénica"
                if cls in {"Benign","Likely benign"}: return "Benigna"
                return "Incierta"
            wb = classes_top.copy(); wb["bin"] = wb["__cls__"].map(map_bin)
            wb = wb[wb["bin"].isin(["Patogénica","Benigna"])]
            prop = (wb.pivot_table(index="SYMBOL", columns="bin", values="count", aggfunc="sum", fill_value=0).reset_index())
            for c in ["Patogénica","Benigna"]:
                if c not in prop.columns: prop[c] = 0
            prop["n"] = prop["Patogénica"] + prop["Benigna"]
            prop = prop[prop["n"]>0].copy(); prop["p_pat"] = prop["Patogénica"]/prop["n"]
            def shannon(p):
                p = np.clip(p, 1e-12, 1-1e-12); return -(p*np.log2(p) + (1-p)*np.log2(1-p))
            prop["entropy"] = prop["p_pat"].apply(shannon)
            st.dataframe(prop.sort_values("entropy", ascending=False).head(50)[["SYMBOL","n","Patogénica","Benigna","p_pat","entropy"]], use_container_width=True)

# ----------------------------
# Concordancia
# ----------------------------
with tabs[4]:
    st.header("✅ Concordancia ClinVar vs Predictores")
    if df is None:
        st.info("Sube un archivo para ver esta sección.")
    else:
        dfc = df.copy()
        st.subheader("1) Definir binario clínico a partir de CLASS_norm")
        clin_pat_values = ["Pathogenic","Likely pathogenic","Conflicting","Uncertain significance","Benign","Likely benign"]
        selected_as_pathogenic = st.multiselect("Clasificaciones consideradas 'Patogénica'",
                                                clin_pat_values, default=["Pathogenic","Likely pathogenic"])
        def map_clinical_binary(x: str) -> str:
            if pd.isna(x): return "Incierta"
            lab = str(x).split("|")[0].strip()
            return "Patogénica" if lab in selected_as_pathogenic else ("Benigna" if lab in ["Benign","Likely benign"] else "Incierta")
        dfc["ClinVar_binaria"] = dfc["CLASS_norm"].map(map_clinical_binary) if "CLASS_norm" in dfc.columns else "Incierta"

        st.subheader("2) Predicción por ensamble de predictores (configurable)")
        pred_opts = [c for c in ["CADD_PHRED","SIFT","PolyPhen","BLOSUM62"] if c in dfc.columns]
        selected_preds = st.multiselect("Predictores a incluir", pred_opts, default=pred_opts)
        cadd_harm = st.number_input("Umbral CADD_PHRED para 'Dañina' (≥)", 0.0, 100.0, 20.0, 0.5)
        cadd_ben  = st.number_input("Umbral CADD_PHRED para 'Benigna' (≤)", 0.0, 100.0, 10.0, 0.5)
        blosum_thr = st.number_input("Umbral BLOSUM62 ( < da dañina, ≥ benigna )", -10.0, 10.0, 0.0, 0.5)
        def ensemble_vote(row) -> str:
            votes = []
            if "CADD_PHRED" in selected_preds and "CADD_PHRED" in row and pd.notna(row["CADD_PHRED"]):
                try:
                    c = float(row["CADD_PHRED"]); votes.append("Dañina" if c >= cadd_harm else ("Benigna" if c <= cadd_ben else ""))
                except: pass
            if "SIFT" in selected_preds and "SIFT" in row and isinstance(row["SIFT"], str):
                s = row["SIFT"].lower(); 
                if "deleterious" in s: votes.append("Dañina")
                elif "tolerated" in s: votes.append("Benigna")
            if "PolyPhen" in selected_preds and "PolyPhen" in row and isinstance(row["PolyPhen"], str):
                p = row["PolyPhen"].lower()
                if "damaging" in p: votes.append("Dañina")
                elif "benign" in p: votes.append("Benigna")
            if "BLOSUM62" in selected_preds and "BLOSUM62" in row and pd.notna(row["BLOSUM62"]):
                try:
                    b = float(row["BLOSUM62"]); votes.append("Dañina" if b < blosum_thr else "Benigna")
                except: pass
            votes = [v for v in votes if v]
            if not votes: return "Incierta"
            if all(v=="Dañina" for v in votes): return "Dañina"
            if all(v=="Benigna" for v in votes): return "Benigna"
            return "Dañina" if votes.count("Dañina") >= votes.count("Benigna") else "Benigna"
        dfc["PrediccionEnsamble"] = dfc.apply(ensemble_vote, axis=1)

        st.subheader("3) Métricas y visualizaciones")
        mapping_pred_to_clin = {"Dañina":"Patogénica", "Benigna":"Benigna"}
        df_eval = dfc.copy(); df_eval["Pred_binaria_clin"] = df_eval["PrediccionEnsamble"].map(mapping_pred_to_clin).fillna("Incierta")
        usable = df_eval[(df_eval["ClinVar_binaria"].isin(["Benigna","Patogénica"])) & (df_eval["Pred_binaria_clin"].isin(["Benigna","Patogénica"]))].copy()
        total, n_usable = len(df_eval), len(usable)
        st.caption(f"Casos evaluables: {n_usable}/{total} ({(n_usable/total*100 if total else 0):.2f}%)")
        if usable.empty or usable["ClinVar_binaria"].nunique()<2 or usable["Pred_binaria_clin"].nunique()<2:
            st.warning("No hay suficientes casos comparables. Ajusta umbrales o añade predictores.")
        else:
            cm = pd.crosstab(usable["ClinVar_binaria"], usable["Pred_binaria_clin"], dropna=False)
            st.write("**Matriz de confusión (ClinVar_binaria vs Pred_binaria_clin)**"); st.dataframe(cm, use_container_width=True)
            cm_long = cm.reset_index().melt("ClinVar_binaria", var_name="Pred_binaria_clin", value_name="count")
            heat = alt.Chart(cm_long).mark_rect().encode(
                x=alt.X("Pred_binaria_clin:N", title="Predicción"),
                y=alt.Y("ClinVar_binaria:N", title="ClinVar (verdad)"),
                color=alt.Color("count:Q"),
                tooltip=["ClinVar_binaria","Pred_binaria_clin","count"]
            ).properties(title="Matriz de confusión (heatmap)", height=300)
            st.altair_chart(heat, use_container_width=True)

            # Métricas
            for lab in ["Benigna","Patogénica"]:
                if lab not in cm.index: cm.loc[lab] = 0
                if lab not in cm.columns: cm[lab] = 0
            cm = cm.loc[["Benigna","Patogénica"], ["Benigna","Patogénica"]]
            tn, fp = int(cm.loc["Benigna","Benigna"]), int(cm.loc["Patogénica","Benigna"])
            fn, tp = int(cm.loc["Benigna","Patogénica"]), int(cm.loc["Patogénica","Patogénica"])
            tot = tn+fp+fn+tp
            acc = (tp+tn)/tot if tot else np.nan
            sens = tp/(tp+fn) if (tp+fn) else np.nan
            spec = tn/(tn+fp) if (tn+fp) else np.nan
            prec = tp/(tp+fp) if (tp+fp) else np.nan
            f1 = 2*prec*sens/(prec+sens) if (prec+sens) else np.nan

            c1,c2,c3,c4,c5 = st.columns(5)
            c1.metric("Exactitud", f"{acc*100:.2f}%")
            c2.metric("Sensibilidad (Recall)", f"{sens*100:.2f}%")
            c3.metric("Especificidad", f"{spec*100:.2f}%")
            c4.metric("Precisión (PPV)", f"{prec*100:.2f}%")
            c5.metric("F1", f"{f1*100:.2f}%")
            st.caption(f"TP={tp}, TN={tn}, FP={fp}, FN={fn}, N={tot}")

            with st.expander("¿Qué significan matriz de confusión, exactitud, precisión, etc.?"):
                st.markdown("""
**Matriz de confusión (2×2)** cruza la **clase real (ClinVar)** con la **predicción**:

- **TP (verdaderos positivos)**: patogénicas predichas como patogénicas.
- **TN (verdaderos negativos)**: benignas predichas como benignas.
- **FP (falsos positivos)**: benignas predichas como patogénicas.
- **FN (falsos negativos)**: patogénicas predichas como benignas.

**Métricas** (a partir de TP, TN, FP, FN):

- **Exactitud** = (TP+TN) / N → aciertos globales.
- **Sensibilidad (Recall)** = TP / (TP+FN) → de las patogénicas reales, ¿cuántas detecto?
- **Especificidad** = TN / (TN+FP) → de las benignas reales, ¿cuántas identifico bien?
- **Precisión (PPV)** = TP / (TP+FP) → de las predichas como patogénicas, ¿cuántas lo son?
- **F1** = 2·Prec·Sens / (Prec+Sens) → balance Precisión/Recall.
                """)

# ----------------------------
# Explorador por gen
# ----------------------------
with tabs[5]:
    st.header("🔍 Explorador por gen")
    if df is None:
        st.info("Sube un archivo para ver esta sección.")
    else:
        if "SYMBOL" not in df.columns:
            st.warning("No se encontró columna 'SYMBOL'.")
        else:
            gene = st.selectbox("Gen", sorted(df["SYMBOL"].dropna().astype(str).unique().tolist()))
            sub = df[df["SYMBOL"] == gene].copy()
            st.write(f"**Variantes en {gene}**: {sub.shape[0]}")
            show_cols = [c for c in ["CHROM","POS","REF","ALT","SYMBOL","CLASS_norm","IMPACT","Consequence",
                                     "CADD_PHRED","SIFT","PolyPhen","BLOSUM62","CLNHGVS","CLNDN","CLNSIGINCL"] if c in sub.columns]
            st.dataframe(sub[show_cols], use_container_width=True)

            if "CLASS_norm" in sub.columns:
                gwork = sub.copy(); gwork["__cls__"] = gwork["CLASS_norm"].astype(str).str.split("|")
                gwork = gwork.explode("__cls__"); gwork["__cls__"] = gwork["__cls__"].str.strip()
                gvc = gwork["__cls__"].fillna("NA").value_counts().reset_index(); gvc.columns = ["CLASS","count"]
                gchart = alt.Chart(gvc).mark_bar().encode(x=alt.X("CLASS:N", sort='-y'), y=alt.Y("count:Q"), tooltip=["CLASS","count"])
                st.altair_chart(gchart, use_container_width=True)
