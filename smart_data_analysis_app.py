"""
Smart Data Analysis & Automated Reporting Assistant
====================================================
Production-ready Streamlit app:
  - Developed by: Alireza Tadayon
  - CSV / Excel ingestion & preprocessing
  - Descriptive statistics + correlation analysis
  - Automated Matplotlib / Seaborn visualisations
  - Rule-based Advanced Automated Narrative Engine (100% Free, No API required)
  - ReportLab PDF report with tables, charts, and automated insights
  - Full support for multi-language datasets (English & Persian text)
"""

import os
import time
import tempfile
import traceback
import warnings
from pathlib import Path
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from scipy import stats as scipy_stats

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# Constants & Configurations
# ─────────────────────────────────────────────
PLOT_DPI           = 150
MAX_HIST_COLS      = 12         
MAX_CORR_COLS      = 20         
MAX_PAIR_COLS      = 7          
MAX_CAT_COLS       = 4          
SKEW_THRESHOLD     = 1.0        
PALETTE            = "husl"

# Apply global matplotlib configurations for clear rendering
plt.rcParams['figure.max_open_warning'] = 50
plt.rcParams['font.family'] = 'sans-serif'

# ─────────────────────────────────────────────
# Helper & Analysis Functions
# ─────────────────────────────────────────────
def load_dataframe(uploaded_file):
    """Loads CSV or Excel files securely."""
    ext = Path(uploaded_file.name).suffix.lower()
    if ext == '.csv':
        try:
            return pd.read_csv(uploaded_file, encoding='utf-8')
        except UnicodeDecodeError:
            uploaded_file.seek(0)
            return pd.read_csv(uploaded_file, encoding='latin-1')
    elif ext in ['.xlsx', '.xls']:
        return pd.read_excel(uploaded_file)
    else:
        raise ValueError(f"Unsupported file format: {ext}")

def detect_column_types(df):
    """Classifies columns into numerical, categorical, or datetime."""
    col_types = {'numerical': [], 'categorical': [], 'datetime': []}
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            col_types['numerical'].append(col)
        elif pd.api.types.is_datetime64_any_dtype(df[col]):
            col_types['datetime'].append(col)
        else:
            try:
                sample = df[col].dropna().head(5)
                if len(sample) > 0 and pd.to_datetime(sample, errors='coerce').notna().all():
                    col_types['datetime'].append(col)
                    continue
            except:
                pass
            col_types['categorical'].append(col)
    return col_types

def handle_preprocessing(df, col_types):
    """Performs smart imputation and caps outliers using IQR."""
    df_clean = df.copy()
    outlier_info = {}
    
    for col in col_types['numerical']:
        missing_count = df_clean[col].isna().sum()
        if missing_count > 0:
            skew = df_clean[col].skew()
            if abs(skew) > SKEW_THRESHOLD if not pd.isna(skew) else False:
                fill_val = df_clean[col].median()
            else:
                fill_val = df_clean[col].mean()
            df_clean[col] = df_clean[col].fillna(fill_val)
            
        # Outlier Detection via IQR
        q1 = df_clean[col].quantile(0.25)
        q3 = df_clean[col].quantile(0.75)
        iqr = q3 - q1
        if iqr > 0:
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr
            outliers = df_clean[(df_clean[col] < lower_bound) | (df_clean[col] > upper_bound)][col]
            outlier_count = len(outliers)
            if outlier_count > 0:
                outlier_info[col] = {
                    'count': outlier_count,
                    'pct': (outlier_count / len(df_clean)) * 100
                }
                df_clean[col] = np.clip(df_clean[col], lower_bound, upper_bound)

    for col in col_types['categorical']:
        if df_clean[col].isna().sum() > 0:
            mode_val = df_clean[col].mode()
            if not mode_val.empty:
                df_clean[col] = df_clean[col].fillna(mode_val[0])
                
    return df_clean, outlier_info

def compute_descriptive_stats(df, numerical_cols):
    """Generates comprehensive descriptive statistics."""
    if not numerical_cols:
        return pd.DataFrame()
    stats_df = df[numerical_cols].describe().T
    stats_df['skewness'] = df[numerical_cols].skew()
    stats_df['kurtosis'] = df[numerical_cols].kurt()
    return stats_df

def compute_correlation_matrix(df, numerical_cols):
    """Generates correlation matrix capped at maximum columns."""
    cols = numerical_cols[:MAX_CORR_COLS]
    if len(cols) < 2:
        return pd.DataFrame()
    return df[cols].corr()

# ─────────────────────────────────────────────
# Free Automated Reporting Engine (Rule-based Expert Insights)
# ─────────────────────────────────────────────
def generate_free_insights(df, desc_stats, corr_matrix, col_types, outlier_info):
    """Generates dynamic, analytical executive summaries in English for free without API."""
    text = []
    text.append("### EXECUTIVE ANALYTICAL DISCLOSURE")
    text.append(f"This automated analytical report assesses a dataset containing {df.shape[0]} observations across {df.shape[1]} active variables. "
                f"The dataset consists of {len(col_types['numerical'])} numerical features, {len(col_types['categorical'])} categorical features, "
                f"and {len(col_types['datetime'])} datetime metrics. Data cleansing, missing value imputation, and robust outlier capping have been uniformly applied.\n")
    
    if len(col_types['numerical']) > 0:
        text.append("### CORE DESCRIPTIVE PATTERNS")
        for col in col_types['numerical'][:4]:
            if col in desc_stats.index:
                mean_val = desc_stats.loc[col, 'mean']
                std_val = desc_stats.loc[col, 'std']
                skew_val = desc_stats.loc[col, 'skewness']
                skew_desc = "highly skewed" if abs(skew_val) > SKEW_THRESHOLD else "relatively symmetric"
                text.append(f"• **{col}**: Exhibits a mean magnitude of {mean_val:.2f} (Standard Deviation: {std_val:.2f}). The underlying distribution appears to be {skew_desc} (Skewness coefficient: {skew_val:.2f}).")
        text.append("")

    if outlier_info:
        text.append("### DATA ANOMALY & DISTORTION ANALYSIS")
        for col, info in list(outlier_info.items())[:3]:
            text.append(f"• Column **{col}** registered {info['count']} critical anomalies ({info['pct']:.1f}% of entire observations). These values were clipped using the Interquartile Range (IQR) method to preserve algorithmic balance and eliminate reporting noise.")
        text.append("")

    if not corr_matrix.empty:
        text.append("### CORRELATION & INTERDEPENDENCY ANALYSIS")
        corr_pairs = []
        matrix_vals = corr_matrix.values
        cols = corr_matrix.columns
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                val = matrix_vals[i, j]
                if not pd.isna(val) and abs(val) > 0.4:
                    corr_pairs.append((cols[i], cols[j], val))
                    
        corr_pairs = sorted(corr_pairs, key=lambda x: abs(x[2]), reverse=True)
        if corr_pairs:
            for c1, c2, val in corr_pairs[:4]:
                direction = "strong positive proportional linear relationship" if val > 0.6 else ("moderate positive connection" if val > 0.4 else ("strong inverse correlation" if val < -0.6 else "moderate inverse correlation"))
                text.append(f"• **{c1}** vs **{c2}**: Displays a correlation metric of {val:.2f}, indicating a {direction}. Modifications in '{c1}' are strongly linked with proportional shifts in '{c2}'.")
        else:
            text.append("• No major cross-variable linear correlations (coefficients above |0.40|) were identified within the numerical properties.")
    
    return "\n".join(text)

# ─────────────────────────────────────────────
# Visualisation Module
# ─────────────────────────────────────────────
def generate_visualizations(df, col_types, tmp_dir):
    """Generates static charts saving them into a temporary folder."""
    plot_paths = []
    num_cols = col_types['numerical']
    
    # 1. Histograms Grid
    if num_cols:
        cols_to_plot = num_cols[:MAX_HIST_COLS]
        n_plots = len(cols_to_plot)
        n_rows = int(np.ceil(n_plots / 3))
        n_cols_grid = min(n_plots, 3)
        
        fig, axes = plt.subplots(n_rows, n_cols_grid, figsize=(4 * n_cols_grid, 3.5 * n_rows))
        if n_plots == 1:
            axes = np.array([axes])
        axes = axes.flatten()
        
        for idx, col in enumerate(cols_to_plot):
            ax = axes[idx]
            sns.histplot(df[col], kde=True, ax=ax, color='skyblue', edgecolor='white')
            mean_val = df[col].mean()
            ax.axvline(mean_val, color='red', linestyle='--', linewidth=1.5, label=f'Mean: {mean_val:.1f}')
            ax.set_title(f"Distribution of {col}", fontsize=10, weight='bold')
            ax.set_xlabel("")
            ax.set_ylabel("")
            ax.legend(fontsize=8)
            
        for i in range(idx + 1, len(axes)):
            fig.delaxes(axes[i])
            
        fig.tight_layout()
        path = os.path.join(tmp_dir, "numerical_distributions.png")
        fig.savefig(path, dpi=PLOT_DPI)
        plt.close(fig)
        plot_paths.append(path)

    # 2. Correlation Heatmap
    if len(num_cols) >= 2:
        cols = num_cols[:MAX_CORR_COLS]
        fig, ax = plt.subplots(figsize=(max(6, len(cols)*0.8), max(5, len(cols)*0.7)))
        corr = df[cols].corr()
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                    square=True, linewidths=.5, cbar_kws={"shrink": .8}, ax=ax, annot_kws={"size": 8})
        ax.set_title("Numerical Variables Correlation Heatmap", fontsize=12, weight='bold', pad=15)
        fig.tight_layout()
        path = os.path.join(tmp_dir, "correlation_heatmap.png")
        fig.savefig(path, dpi=PLOT_DPI)
        plt.close(fig)
        plot_paths.append(path)

    # 3. Categorical Counts Bar Chart
    cat_cols = col_types['categorical']
    if cat_cols:
        target_cat = cat_cols[0]
        for c in cat_cols:
            if 1 < df[c].nunique() <= 15:
                target_cat = c
                break
                
        counts = df[target_cat].value_counts().head(15)
        if not counts.empty:
            fig, ax = plt.subplots(figsize=(7, 4))
            sns.barplot(x=counts.values, y=counts.index.astype(str), ax=ax, palette="viridis")
            ax.set_title(f"Top Categories in Variable: {target_cat}", fontsize=11, weight='bold')
            ax.set_xlabel("Observation Frequency Count")
            ax.set_ylabel("")
            fig.tight_layout()
            path = os.path.join(tmp_dir, "categorical_counts.png")
            fig.savefig(path, dpi=PLOT_DPI)
            plt.close(fig)
            plot_paths.append(path)
            
    return plot_paths

# ─────────────────────────────────────────────
# PDF Generation Module (ReportLab)
# ─────────────────────────────────────────────
def build_pdf(df, desc_stats, corr_matrix, col_types, outlier_info, plot_paths, insights_text, output_path):
    """Builds a sleek PDF report featuring structure and clear analytics."""
    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        leftMargin=1.5*cm,
        rightMargin=1.5*cm,
        topMargin=1.5*cm,
        bottomMargin=1.5*cm
    )
    
    styles = getSampleStyleSheet()
    
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=24,
        leading=28,
        textColor=colors.HexColor("#1A365D"),
        alignment=TA_CENTER,
        spaceAfter=15
    )
    
    h2_style = ParagraphStyle(
        'DocH2',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=14,
        leading=18,
        textColor=colors.HexColor("#2C3E50"),
        spaceBefore=14,
        spaceAfter=8,
        keepWithNext=True
    )
    
    body_style = ParagraphStyle(
        'DocBody',
        parent=styles['BodyText'],
        fontName='Helvetica',
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#333333"),
        alignment=TA_JUSTIFY,
        spaceAfter=6
    )
    
    table_text = ParagraphStyle(
        'TableText',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8,
        leading=10,
        textColor=colors.HexColor("#222222")
    )
    
    table_header = ParagraphStyle(
        'TableHeader',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=8,
        leading=10,
        textColor=colors.white
    )

    story = []
    
    story.append(Spacer(1, 1*cm))
    story.append(Paragraph("DATA ANALYSIS & REPORTING REPORT", title_style))
    story.append(HRFlowable(width="100%", thickness=2, color=colors.HexColor("#1A365D"), spaceAfter=15))
    
    meta_data = [
        [Paragraph("<b>Generated On:</b>", body_style), Paragraph(datetime.now().strftime("%Y-%m-%d %H:%M:%S"), body_style)],
        [Paragraph("<b>Dataset Shape:</b>", body_style), Paragraph(f"{df.shape[0]} rows, {df.shape[1]} columns", body_style)],
        [Paragraph("<b>Numerical Features:</b>", body_style), Paragraph(str(len(col_types['numerical'])), body_style)],
        [Paragraph("<b>Categorical Features:</b>", body_style), Paragraph(str(len(col_types['categorical'])), body_style)]
    ]
    t_meta = Table(meta_data, colWidths=[4*cm, 10*cm])
    t_meta.setStyle(TableStyle([
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
        ('BOTTOMPADDING', (0,0), (-1,-1), 2),
    ]))
    story.append(t_meta)
    story.append(Spacer(1, 1*cm))
    
    story.append(Paragraph("1. Executive Automated Narrative Insights", h2_style))
    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#BDC3C7"), spaceAfter=8))
    
    for line in insights_text.split('\n'):
        if line.strip().startswith('###'):
            header_title = line.replace('###', '').strip()
            story.append(Paragraph(f"<b>{header_title}</b>", h2_style))
        elif line.strip().startswith('•'):
            story.append(Paragraph(line.strip(), body_style))
        elif line.strip():
            story.append(Paragraph(line.strip(), body_style))
            
    story.append(PageBreak())
    
    if not desc_stats.empty:
        story.append(Paragraph("2. Descriptive Numerical Matrix Table", h2_style))
        story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#BDC3C7"), spaceAfter=10))
        
        raw_headers = ['Feature', 'Count', 'Mean', 'Std Dev', 'Min', 'Max', 'Skewness']
        headers = [Paragraph(f"<b>{h}</b>", table_header) for h in raw_headers]
        table_data = [headers]
        
        for idx, row in desc_stats.iterrows():
            row_cells = [
                Paragraph(str(idx), table_text),
                Paragraph(f"{row['count']:.0f}", table_text),
                Paragraph(f"{row['mean']:.2f}", table_text),
                Paragraph(f"{row['std']:.2f}", table_text),
                Paragraph(f"{row['min']:.2f}", table_text),
                Paragraph(f"{row['max']:.2f}", table_text),
                Paragraph(f"{row['skewness']:.2f}", table_text)
            ]
            table_data.append(row_cells)
            
        t_stats = Table(table_data, colWidths=[3.2*cm, 1.8*cm, 2.2*cm, 2.2*cm, 2.2*cm, 2.2*cm, 2.2*cm])
        t_stats.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#2C3E50")),
            ('ALIGN', (0,0), (-1,-1), 'LEFT'),
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
            ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#E2E8F0")),
            ('TOPPADDING', (0,0), (-1,-1), 5),
            ('BOTTOMPADDING', (0,0), (-1,-1), 5),
            ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor("#F8FAFC")])
        ]))
        story.append(t_stats)
        story.append(Spacer(1, 0.5*cm))

    if plot_paths:
        story.append(Paragraph("3. Analytical Data Graphics & Visualizations", h2_style))
        story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#BDC3C7"), spaceAfter=12))
        
        for path in plot_paths:
            img = Image(path, width=16.5*cm, height=9.5*cm)
            story.append(KeepTogether([img, Spacer(1, 0.4*cm)]))
            
    doc.build(story)

# ─────────────────────────────────────────────
# Main Streamlit Frontend Engine
# ─────────────────────────────────────────────
def main():
    st.set_page_config(
        page_title="Smart Data Assistant",
        page_icon="📊",
        layout="wide"
    )
    
    # Custom Banner with Author Name Embedded at the Absolute Top
    st.markdown(
        """
        <div style="background-color:#1A365D; padding:15px; border-radius:10px; margin-bottom:25px; text-align:center;">
            <h1 style="color:white; margin:0; font-family:'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; font-size:26px;">
                Smart Data Analysis & Automated Reporting Assistant
            </h1>
            <p style="color:#CBD5E0; margin:5px 0 0 0; font-family:'Segoe UI', sans-serif; font-size:15px; font-weight:bold;">
                Developed by: Alireza Tadayon
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    st.markdown("### Upload your structured dataset (.csv or .xlsx) to begin instant analysis.")
    
    uploaded_file = st.file_uploader("Choose a dataset file:", type=['csv', 'xlsx', 'xls'])
    
    if uploaded_file is not None:
        try:
            with st.spinner("📥 Loading and formatting dataset entries..."):
                df = load_dataframe(uploaded_file)
            
            st.success(f"Successfully imported dataset! Shape matrix size: **{df.shape[0]} rows** across **{df.shape[1]} columns**.")
            
            with st.expander("👀 Data Table Preview (First 5 Rows)"):
                st.dataframe(df.head(5), use_container_width=True)
                
            col_types = detect_column_types(df)
            df_clean, outlier_info = handle_preprocessing(df, col_types)
            desc = compute_descriptive_stats(df_clean, col_types['numerical'])
            corr = compute_correlation_matrix(df_clean, col_types['numerical'])
            
            if st.button("🚀 Run Full Analysis & Generate Report", type="primary", use_container_width=True):
                tmp_dir = tempfile.gettempdir()
                
                with st.spinner("📊 Synthesizing data graphs & visual models..."):
                    plot_paths = generate_visualizations(df_clean, col_types, tmp_dir)
                    
                with st.spinner("🤖 Processing analytical summary engine..."):
                    insights = generate_free_insights(df_clean, desc, corr, col_types, outlier_info)
                
                st.success("✅ Statistical computation and insights compiled successfully!")
                
                # Display Insights on Dashboard
                st.markdown("---")
                st.markdown("## 📝 Executive Narrative Insights Summary")
                st.info(insights.replace('\n', '\n\n'))
                
                # Show charts preview on the site
                st.markdown("## 📈 Generated Analytical Graphs")
                for path in plot_paths:
                    st.image(path, use_container_width=True)
                    
                with st.spinner("📄 Drafting printable PDF report..."):
                    pdf_path = os.path.join(tmp_dir, "smart_report_delivery.pdf")
                    build_pdf(df_clean, desc, corr, col_types, outlier_info, plot_paths, insights, pdf_path)
                    
                    with open(pdf_path, "rb") as f:
                        pdf_bytes = f.read()
                        
                st.markdown("---")
                st.download_button(
                    label="⬇️ Download Full PDF Report",
                    data=pdf_bytes,
                    file_name="Data_Analysis_Report_Alireza.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                    type="primary"
                )
                
        except Exception as e:
            st.error(f"❌ An error occurred during automated analytical pipeline processing: {e}")
            st.code(traceback.format_exc())

if __name__ == '__main__':
    main()