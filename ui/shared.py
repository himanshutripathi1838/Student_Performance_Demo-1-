import io
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
import pandas as pd
import streamlit as st


def render_html(html_str: str):
    """Strip leading indentation so Streamlit renders clean HTML without Markdown code-block artifacts."""
    cleaned = "\n".join(line.lstrip() for line in html_str.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def clear_auth_query_params():
    """Remove persisted auth/tab/portal query params on sign-out or session invalidation."""
    for qp_key in ("auth", "tab", "portal"):
        try:
            st.query_params.pop(qp_key, None)
        except Exception:
            pass


def chip_html(category: str, small: bool = False) -> str:
    cls = "chip-good" if category == "Good" else ("chip-risk" if category == "At Risk" else "chip-average")
    size_cls = "chip-sm" if small else "chip"
    return f'<span class="{size_cls} {cls}">{category}</span>'


def status_pill_html(status: str) -> str:
    s = str(status or "").strip().lower()
    if s == "active":
        bg, fg = "#D1FAE5", "#065F46"
    elif s == "pending":
        bg, fg = "#FEF3C7", "#92400E"
    else:
        bg, fg = "#FEE2E2", "#991B1B"
    return (
        f'<span style="display:inline-block; padding:2px 9px; border-radius:999px; '
        f'font-size:11.5px; font-weight:600; background-color:{bg}; color:{fg};">{s.capitalize()}</span>'
    )


_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def sanitize_spreadsheet_cell(val):
    """Prevent CSV/Excel formula injection (CWE-1236) on untrusted string cells."""
    if isinstance(val, str) and val and val[0] in _FORMULA_PREFIXES:
        return "'" + val
    return val


def sanitize_df_for_spreadsheet(df: pd.DataFrame) -> pd.DataFrame:
    """Return a clean copy of DataFrame with string cells protected from Excel/CSV formula injection."""
    if df is None or df.empty:
        return pd.DataFrame() if df is None else df.copy()
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_string_dtype(out[col]) or out[col].dtype == object:
            out[col] = out[col].map(sanitize_spreadsheet_cell)
    return out


def dataframe_to_excel_bytes(df: pd.DataFrame, sheet_name: str = "Report") -> bytes:
    safe_df = sanitize_df_for_spreadsheet(df)
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        safe_df.to_excel(writer, index=False, sheet_name=sheet_name[:31])
    return buf.getvalue()


def dataframe_to_pdf_bytes(title: str, metadata: dict, df: pd.DataFrame) -> bytes:
    """Generate a clean multi-page landscape PDF report using matplotlib PdfPages (OO Figure API)."""
    buf = io.BytesIO()
    rows_per_page = 16
    disp_df = df.copy()
    if len(disp_df.columns) > 10:
        disp_df = disp_df.iloc[:, :10]

    total_pages = max(1, (len(disp_df) + rows_per_page - 1) // rows_per_page) if not disp_df.empty else 1
    meta_line_1 = (
        f"College: {metadata.get('college_name', 'N/A')}  |  "
        f"Faculty: {metadata.get('faculty_name', 'N/A')}  |  "
        f"Session: {metadata.get('session', 'All Sessions')}"
    )
    meta_line_2 = (
        f"Class: {metadata.get('class_name', 'All Classes')}  |  "
        f"Subject: {metadata.get('subject', 'All Subjects')}  |  "
        f"Model Version: {metadata.get('model_version', 'N/A')}  |  "
        f"Generated: {metadata.get('generated_at', '')}"
    )

    with PdfPages(buf) as pdf:
        for p_idx in range(total_pages):
            fig = Figure(figsize=(11.69, 8.27), dpi=150)
            ax = fig.add_axes([0.04, 0.08, 0.92, 0.72])
            ax.axis("off")

            # Header banner
            fig.text(0.04, 0.94, str(title), fontsize=15, fontweight="bold", color="#1B2340")
            fig.text(0.04, 0.895, meta_line_1, fontsize=9, color="#334155")
            fig.text(0.04, 0.865, meta_line_2, fontsize=8.5, color="#475569")

            if disp_df.empty:
                ax.text(0.5, 0.5, "No authorized records available for the selected filters.", ha="center", va="center", fontsize=11, color="#64748B")
            else:
                chunk = disp_df.iloc[p_idx * rows_per_page : (p_idx + 1) * rows_per_page]
                cell_vals = [
                    [
                        (str(v)[:28] + "...") if len(str(v)) > 31 else str(v)
                        for v in row
                    ]
                    for row in chunk.fillna("—").values.tolist()
                ]
                col_labels = [
                    (str(c)[:20] + "..") if len(str(c)) > 22 else str(c)
                    for c in chunk.columns.tolist()
                ]
                tbl = ax.table(
                    cellText=cell_vals,
                    colLabels=col_labels,
                    loc="upper center",
                    cellLoc="left",
                )
                tbl.auto_set_font_size(False)
                tbl.set_fontsize(7.2)
                tbl.scale(1.0, 1.45)

                for (r_i, _c_i), cell in tbl.get_celld().items():
                    cell.set_edgecolor("#CBD5E1")
                    cell.set_linewidth(0.5)
                    if r_i == 0:
                        cell.set_facecolor("#1B2340")
                        cell.set_text_props(color="#FFFFFF", fontweight="bold")
                    elif r_i % 2 == 0:
                        cell.set_facecolor("#F8FAFC")
                    else:
                        cell.set_facecolor("#FFFFFF")

            fig.text(
                0.04,
                0.03,
                "Confidential Academic Decision-Support Report • Anonymised Student IDs • Predictions are estimates, not final results.",
                fontsize=7.5,
                color="#64748B",
            )
            fig.text(0.96, 0.03, f"Page {p_idx + 1} of {total_pages}", ha="right", fontsize=7.5, color="#475569")
            pdf.savefig(fig)

    return buf.getvalue()
