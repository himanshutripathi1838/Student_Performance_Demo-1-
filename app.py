import base64
from contextlib import ExitStack
import html
import importlib
import os
import time
from datetime import date
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
import database
import ml_engine
from backend import ml_pipeline
from backend import repositories as repo
from ui import analytics_views, college_admin_views, faculty_dashboard_views, hod_views, mentoring_views, ml_training_views, my_classes_views, prediction_views, principal_views, profile_views, reports_views, upload_views
from ui.shared import clear_auth_query_params


def select_portal(role_key):
    st.session_state.selected_role = role_key
    st.session_state.auth_mode = "login"
    st.session_state.portal_transition = "forward"
    try:
        st.query_params["portal"] = str(role_key)
    except Exception:
        pass


def back_to_portals():
    st.session_state.selected_role = None
    st.session_state.auth_mode = "login"
    st.session_state.portal_transition = "back"
    try:
        st.query_params.pop("portal", None)
    except Exception:
        pass


def set_auth_mode(mode: str):
    st.session_state.auth_mode = mode

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOGO_PATH = os.path.join(BASE_DIR, "assets", "sistec-logo.png")

st.set_page_config(
    page_title="Student Performance Predictor",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_data
def get_logo_base64():
    if os.path.exists(LOGO_PATH):
        with open(LOGO_PATH, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    return ""


LOGO_B64 = get_logo_base64()

# ---------------------------------------------------------
# Design System CSS (Responsive Desktop / Tablet / Mobile)
# - Top navbar: #1B2340, white text, active link teal #2DD4A0
# - Page background: #EEF1FB, white cards 14px radius
# - Category colours: Good #2DD4A0 (dark text), Average #F5B731 (dark text), At Risk #B91C1C (white text)
# - Font: Inter, no emojis, no gradients
# ---------------------------------------------------------
st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"], .stApp {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
        background-color: #EEF1FB !important;
        color: #1B2340 !important;
        overflow-x: clip !important;
    }

    header[data-testid="stHeader"] {
        display: none !important;
    }

    .block-container {
        padding-top: 0rem !important;
        padding-bottom: 3rem !important;
        padding-left: 1.5rem !important;
        padding-right: 1.5rem !important;
        max-width: 1440px !important;
        margin: 0 auto !important;
    }

    /* Full-bleed sticky-ready navbar without horizontal overflow */
    .top-nav-strip {
        background-color: #1B2340;
        box-shadow: 0 2px 12px rgba(27, 35, 64, 0.16), 0 0 0 100vmax #1B2340;
        clip-path: inset(0 -100vmax -18px -100vmax);
        margin-bottom: 20px;
    }

    .nav-bar-inner {
        max-width: 1440px;
        margin: 0 auto;
        min-height: 62px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 8px 14px;
        padding: 10px 0;
    }

    .nav-brand {
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 10px;
        color: #FFFFFF;
        font-size: clamp(13.5px, 1.45vw, 15.5px);
        font-weight: 600;
        letter-spacing: -0.01em;
    }

    .nav-logo {
        height: 38px;
        width: auto;
        object-fit: contain;
        background-color: #FFFFFF;
        padding: 2px 6px;
        border-radius: 7px;
        display: block;
    }

    .nav-sep {
        color: #94A3B8;
        font-weight: 400;
    }

    .nav-badges-wrap {
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 6px;
        justify-content: flex-end;
    }

    .role-badge-nav {
        background-color: #27335C;
        color: #E2E8F0;
        padding: 4px 11px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 600;
        text-transform: none;
        white-space: nowrap;
        display: inline-flex;
        align-items: center;
        border: 1px solid rgba(255, 255, 255, 0.08);
    }

    .nav-tab-btn button {
        background-color: transparent !important;
        color: #475569 !important;
        border: none !important;
        border-bottom: 2px solid transparent !important;
        border-radius: 0 !important;
        font-size: 13.5px !important;
        font-weight: 600 !important;
        padding: 10px 6px !important;
        box-shadow: none !important;
        white-space: nowrap !important;
    }
    .nav-tab-btn button:hover {
        color: #1B2340 !important;
        background-color: transparent !important;
    }
    .nav-tab-btn.active button {
        color: #1B2340 !important;
        border-bottom: 2px solid #2DD4A0 !important;
    }

    /* Typography */
    .page-title {
        font-size: clamp(20px, 2.2vw, 26px);
        font-weight: 700;
        color: #1B2340;
        margin-top: 6px;
        margin-bottom: 4px;
        letter-spacing: -0.02em;
        line-height: 1.25;
    }
    .page-subtitle {
        font-size: clamp(13px, 1.3vw, 14.5px);
        color: #64748B;
        margin-bottom: 18px;
        line-height: 1.5;
    }

    /* Front page Hero Banner */
    .hero-banner {
        max-width: 1180px;
        margin: 2px auto 14px auto;
        text-align: center;
        padding: 0 10px;
    }
    .hero-eyebrow {
        display: inline-block;
        background-color: #FFFFFF;
        color: #1B2340;
        border: 1px solid #CBD5E1;
        border-radius: 999px;
        padding: 3px 12px;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        margin-bottom: 8px;
        box-shadow: 0 2px 6px rgba(27, 35, 64, 0.05);
    }
    .hero-title {
        font-size: clamp(18px, 2.05vw, 26px) !important;
        font-weight: 700 !important;
        color: #1B2340 !important;
        letter-spacing: -0.02em !important;
        line-height: 1.22 !important;
        padding: 0 !important;
        margin: 0 0 6px 0 !important;
    }
    .hero-desc {
        font-size: clamp(12px, 1.15vw, 13px);
        color: #475569;
        line-height: 1.45;
        margin: 0 auto 10px auto;
        max-width: 100%;
    }
    .hero-pills {
        display: flex;
        align-items: center;
        justify-content: center;
        flex-wrap: wrap;
        gap: 6px;
    }
    .hero-pill {
        position: relative;
        background-color: #FFFFFF;
        color: #334155;
        border: 1px solid #E2E8F0;
        border-radius: 999px;
        padding: 5px 13px;
        font-size: 11.5px;
        font-weight: 600;
        box-shadow: 0 1px 4px rgba(27, 35, 64, 0.05);
        cursor: pointer;
        user-select: none;
        transition: transform 0.2s cubic-bezier(0.22, 1, 0.36, 1), background-color 0.2s ease, color 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
    }
    .hero-pill:hover {
        transform: translateY(-3px);
        background-color: #1B2340;
        color: #FFFFFF;
        border-color: #2DD4A0;
        box-shadow: 0 8px 18px rgba(27, 35, 64, 0.16);
    }
    .hero-pill[data-tip]::after {
        content: attr(data-tip);
        position: absolute;
        left: 50%;
        top: calc(100% + 8px);
        transform: translateX(-50%) translateY(4px);
        background-color: #1B2340;
        color: #F8FAFC;
        border: 1px solid #2DD4A0;
        border-radius: 8px;
        padding: 6px 11px;
        font-size: 11.5px;
        font-weight: 500;
        line-height: 1.35;
        white-space: nowrap;
        box-shadow: 0 10px 24px rgba(27, 35, 64, 0.2);
        opacity: 0;
        pointer-events: none;
        z-index: 60;
        transition: opacity 0.18s ease, transform 0.18s ease;
    }
    .hero-pill[data-tip]:hover::after {
        opacity: 1;
        transform: translateX(-50%) translateY(0);
    }
    @media (max-width: 640px) {
        .hero-pill[data-tip]::after {
            white-space: normal;
            width: 210px;
            text-align: center;
        }
    }

    /* Cards & Containers */
    .white-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 20px 22px;
        box-shadow: 0 2px 10px rgba(27, 35, 64, 0.04);
        margin-bottom: 16px;
        transition: box-shadow 0.18s ease;
    }
    .card-heading {
        font-size: 15.5px;
        font-weight: 700;
        color: #1B2340;
        margin-bottom: 12px;
        letter-spacing: -0.01em;
    }
    .card-subtext {
        font-size: 13px;
        color: #64748B;
        margin-top: 6px;
    }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFF !important;
        border-radius: 14px !important;
        border: 1px solid #CBD5E1 !important;
        box-shadow: 0 2px 12px rgba(27, 35, 64, 0.04) !important;
        padding: 18px 20px !important;
    }

    div[class*="st-key-portal_box_"] {
        background-color: #FFFFFF !important;
        border-radius: 14px !important;
        border: 1.5px solid #CBD5E1 !important;
        box-shadow: 0 8px 22px rgba(27, 35, 64, 0.07) !important;
        padding: 28px 26px 24px 26px !important;
        min-height: 310px !important;
        transition: transform 0.2s cubic-bezier(0.4, 0, 0.2, 1), box-shadow 0.2s cubic-bezier(0.4, 0, 0.2, 1), border-color 0.2s ease !important;
    }
    div[class*="st-key-portal_box_"] > div[data-testid="stVerticalBlock"] {
        min-height: 256px !important;
        justify-content: space-between !important;
    }
    div[class*="st-key-portal_box_"] .stButton > button[kind="primary"] {
        min-height: 46px !important;
        font-size: 15px !important;
        border-radius: 10px !important;
    }
    div[class*="st-key-portal_box_admin"] {
        border-top: 4px solid #312E81 !important;
    }
    div[class*="st-key-portal_box_hod"] {
        border-top: 4px solid #1B2340 !important;
    }
    div[class*="st-key-portal_box_faculty"] {
        border-top: 4px solid #0D9488 !important;
    }
    div[class*="st-key-login_card_box"] {
        background-color: #FFFFFF !important;
        border-radius: 16px !important;
        border: 1.5px solid #CBD5E1 !important;
        box-shadow: 0 6px 20px rgba(27, 35, 64, 0.07) !important;
        padding: 24px 22px 22px 22px !important;
        transition: transform 0.2s cubic-bezier(0.4, 0, 0.2, 1), box-shadow 0.2s cubic-bezier(0.4, 0, 0.2, 1), border-color 0.2s ease !important;
    }
    div[class*="st-key-portal_box_"]:hover {
        transform: translateY(-4px) !important;
        box-shadow: 0 14px 30px rgba(27, 35, 64, 0.12) !important;
        border-color: #2DD4A0 !important;
    }

    div[data-testid="InputInstructions"],
    [data-testid="stInputInstructions"] {
        display: none !important;
    }

    .portal-icon-box {
        width: 54px;
        height: 54px;
        border-radius: 14px;
        display: flex;
        align-items: center;
        justify-content: center;
        margin-bottom: 16px;
    }
    .portal-tag {
        display: block;
        font-size: 19px;
        font-weight: 700;
        color: #1B2340;
        margin-bottom: 8px;
        letter-spacing: -0.015em;
        line-height: 1.25;
    }
    .portal-role-name {
        display: block;
        color: #0D9488;
        font-size: 12.5px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 6px;
        line-height: 1.25;
    }
    .portal-desc {
        display: block;
        color: #64748B;
        font-size: 14px;
        font-weight: 400;
        line-height: 1.55;
        margin-bottom: 22px;
        min-height: 66px;
    }

    .chip {
        display: inline-block;
        padding: 6px 18px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 14.5px;
        text-align: center;
    }
    .chip-sm {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 16px;
        font-weight: 600;
        font-size: 12px;
    }
    .chip-good {
        background-color: #2DD4A0;
        color: #1B2340;
    }
    .chip-average {
        background-color: #F5B731;
        color: #1B2340;
    }
    .chip-risk {
        background-color: #B91C1C;
        color: #FFFFFF;
    }

    /* Unified KPI & st.metric Cards */
    .kpi-card, .fac-kpi-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 16px 18px;
        box-shadow: 0 2px 10px rgba(27, 35, 64, 0.04);
        min-height: 104px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        transition: transform 0.18s ease, box-shadow 0.18s ease;
    }
    .kpi-card:hover, .fac-kpi-card:hover, div[data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(27, 35, 64, 0.08) !important;
    }
    .kpi-title {
        font-size: 12.5px;
        color: #64748B;
        font-weight: 600;
    }
    .kpi-number {
        font-size: clamp(21px, 2.1vw, 26px);
        font-weight: 700;
        color: #1B2340;
        line-height: 1.2;
        margin-top: 8px;
        word-break: keep-all;
        overflow-wrap: anywhere;
    }

    div[data-testid="stMetric"] {
        background-color: #FFFFFF !important;
        border: 1px solid #E2E8F0 !important;
        border-top: 3px solid #1B2340 !important;
        border-radius: 14px !important;
        padding: 15px 18px !important;
        box-shadow: 0 2px 10px rgba(27, 35, 64, 0.04) !important;
        transition: transform 0.18s ease, box-shadow 0.18s ease !important;
        height: 100% !important;
    }
    div[data-testid="stMetricLabel"] {
        font-size: 12.5px !important;
        font-weight: 600 !important;
        color: #64748B !important;
    }
    div[data-testid="stMetricLabel"] p {
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: unset !important;
        line-height: 1.3 !important;
    }
    div[data-testid="stMetricValue"] {
        font-size: clamp(20px, 2vw, 26px) !important;
        font-weight: 700 !important;
        color: #1B2340 !important;
    }

    .factor-row {
        margin-bottom: 13px;
    }
    .factor-header {
        display: flex;
        justify-content: space-between;
        gap: 8px;
        font-size: 13px;
        font-weight: 500;
        color: #1B2340;
        margin-bottom: 5px;
    }
    .factor-val {
        color: #64748B;
        font-size: 12.5px;
    }
    .factor-track {
        width: 100%;
        height: 9px;
        background-color: #E2E8F0;
        border-radius: 6px;
        overflow: hidden;
    }
    .factor-fill {
        height: 100%;
        border-radius: 6px;
    }

    /* Tactile Buttons & Micro-interactions */
    .stButton > button,
    .stDownloadButton > button,
    div[data-testid="stForm"] button {
        transition: background-color 0.16s ease, border-color 0.16s ease, transform 0.12s ease, box-shadow 0.16s ease !important;
    }
    .stButton > button:active,
    .stDownloadButton > button:active,
    div[data-testid="stForm"] button:active {
        transform: scale(0.985) !important;
    }
    .stButton > button:focus-visible,
    .stDownloadButton > button:focus-visible {
        outline: none !important;
        box-shadow: 0 0 0 3px rgba(45, 212, 160, 0.38) !important;
    }

    .stButton > button[kind="primary"],
    div[data-testid="stForm"] button[kind="primaryFormSubmit"],
    div[data-testid="stForm"] button {
        background-color: #1B2340 !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 9px !important;
        font-size: 14px !important;
        font-weight: 600 !important;
        padding: 10px 16px !important;
        min-height: 42px !important;
        box-shadow: 0 2px 6px rgba(27, 35, 64, 0.14) !important;
    }
    .stButton > button[kind="primary"]:hover,
    div[data-testid="stForm"] button:hover {
        background-color: #27335C !important;
        box-shadow: 0 4px 12px rgba(27, 35, 64, 0.2) !important;
    }
    .stButton > button[kind="secondary"] {
        background-color: #FFFFFF !important;
        color: #1B2340 !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 9px !important;
        font-size: 13.5px !important;
        font-weight: 600 !important;
        min-height: 40px !important;
    }
    .stButton > button[kind="secondary"]:hover {
        background-color: #F8FAFC !important;
        border-color: #94A3B8 !important;
    }
    .stDownloadButton > button {
        background-color: #1B2340 !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 9px !important;
        font-size: 13.5px !important;
        font-weight: 600 !important;
        min-height: 40px !important;
    }
    .stDownloadButton > button * {
        color: #FFFFFF !important;
    }
    .stDownloadButton > button:hover {
        background-color: #27335C !important;
        color: #FFFFFF !important;
    }

    /* Responsive Scrollable Tab Bar */
    div[data-baseweb="tab-list"] {
        background-color: #FFFFFF !important;
        padding: 5px 6px !important;
        border-radius: 12px !important;
        border: 1px solid #E2E8F0 !important;
        gap: 4px !important;
        overflow-x: auto !important;
        flex-wrap: nowrap !important;
        scrollbar-width: thin !important;
        -webkit-overflow-scrolling: touch !important;
        margin-bottom: 10px !important;
    }
    div[data-baseweb="tab-highlight"] {
        display: none !important;
    }
    button[data-baseweb="tab"] {
        color: #475569 !important;
        font-weight: 600 !important;
        font-size: 13.5px !important;
        padding: 8px 14px !important;
        border-radius: 8px !important;
        white-space: nowrap !important;
        flex-shrink: 0 !important;
        transition: background-color 0.15s ease, color 0.15s ease !important;
    }
    button[data-baseweb="tab"]:hover {
        background-color: #EEF1FB !important;
        color: #1B2340 !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background-color: #1B2340 !important;
        color: #FFFFFF !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] p {
        color: #FFFFFF !important;
    }

    input:disabled, textarea:disabled {
        color: #334155 !important;
        -webkit-text-fill-color: #334155 !important;
        background-color: #F8FAFC !important;
        opacity: 1 !important;
    }

    .stTextInput input, .stNumberInput input, .stTextArea textarea, .stSelectbox [data-baseweb="select"] {
        border-radius: 9px !important;
        border: 1px solid #CBD5E1 !important;
        font-size: 14px !important;
        color: #1B2340 !important;
        background-color: #FFFFFF !important;
        transition: border-color 0.15s ease, box-shadow 0.15s ease !important;
    }
    .stTextInput input:focus, .stNumberInput input:focus, .stTextArea textarea:focus {
        border-color: #0D9488 !important;
        box-shadow: 0 0 0 3px rgba(45, 212, 160, 0.22) !important;
    }
    .stTextInput label, .stNumberInput label, .stTextArea label, .stSelectbox label {
        font-size: 13px !important;
        font-weight: 600 !important;
        color: #1B2340 !important;
    }

    div[data-testid="stAlert"],
    div[data-testid="stExpander"],
    div[data-testid="stDataFrame"] {
        border-radius: 12px !important;
    }

    /* Tables & Responsive Scroll Wrapper */
    .table-responsive {
        width: 100%;
        overflow-x: auto;
        -webkit-overflow-scrolling: touch;
    }
    .custom-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 13.5px;
    }
    .custom-table th {
        text-align: left;
        padding: 10px 12px;
        color: #64748B;
        font-weight: 600;
        font-size: 12.5px;
        border-bottom: 1px solid #E2E8F0;
        white-space: nowrap;
    }
    .custom-table td {
        padding: 11px 12px;
        color: #1B2340;
        border-bottom: 1px solid #F1F5F9;
        vertical-align: middle;
    }
    .custom-table tr:last-child td {
        border-bottom: none;
    }
    .custom-table tbody tr:hover {
        background-color: #F8FAFC;
    }

    .info-strip {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-left: 3px solid #2DD4A0;
        border-radius: 10px;
        padding: 11px 14px;
        font-size: 12.5px;
        color: #475569;
        margin-bottom: 14px;
        line-height: 1.5;
    }

    .footer-note {
        font-size: 12.5px;
        color: #64748B;
        margin-top: 20px;
        margin-bottom: 24px;
    }

    .desktop-label-spacer {
        height: 27px;
    }

    /* Desktop Independent Scrollable Sidebar & Main Content Panes */
    @media (min-width: 961px) {
        .stApp:has(div[class*="st-key-principal_nav_rail"]),
        .stApp:has(div[class*="st-key-hod_nav_rail"]),
        .stApp:has(div[class*="st-key-faculty_nav_rail"]),
        section[data-testid="stMain"]:has(div[class*="st-key-principal_nav_rail"]),
        section[data-testid="stMain"]:has(div[class*="st-key-hod_nav_rail"]),
        section[data-testid="stMain"]:has(div[class*="st-key-faculty_nav_rail"]) {
            overflow-y: hidden !important;
        }
        .block-container:has(div[class*="st-key-principal_nav_rail"]),
        .block-container:has(div[class*="st-key-hod_nav_rail"]),
        .block-container:has(div[class*="st-key-faculty_nav_rail"]) {
            padding-bottom: 0.75rem !important;
        }
        div[data-testid="stHorizontalBlock"]:has(> div[data-testid="stColumn"] div[class*="st-key-principal_nav_rail"]),
        div[data-testid="stHorizontalBlock"]:has(> div[data-testid="stColumn"] div[class*="st-key-hod_nav_rail"]),
        div[data-testid="stHorizontalBlock"]:has(> div[data-testid="stColumn"] div[class*="st-key-faculty_nav_rail"]) {
            align-items: flex-start !important;
        }
        div[data-testid="stHorizontalBlock"]:has(> div[data-testid="stColumn"] div[class*="st-key-principal_nav_rail"]) > div[data-testid="stColumn"]:first-child,
        div[data-testid="stHorizontalBlock"]:has(> div[data-testid="stColumn"] div[class*="st-key-hod_nav_rail"]) > div[data-testid="stColumn"]:first-child,
        div[data-testid="stHorizontalBlock"]:has(> div[data-testid="stColumn"] div[class*="st-key-faculty_nav_rail"]) > div[data-testid="stColumn"]:first-child {
            min-width: 245px !important;
            max-width: 295px !important;
            height: calc(100vh - 142px) !important;
            max-height: calc(100vh - 142px) !important;
            overflow-y: auto !important;
            overscroll-behavior: contain !important;
            padding-right: 4px !important;
            scrollbar-width: thin !important;
            scrollbar-color: #CBD5E1 transparent !important;
        }
        div[data-testid="stHorizontalBlock"]:has(> div[data-testid="stColumn"] div[class*="st-key-principal_nav_rail"]) > div[data-testid="stColumn"]:last-child,
        div[data-testid="stHorizontalBlock"]:has(> div[data-testid="stColumn"] div[class*="st-key-hod_nav_rail"]) > div[data-testid="stColumn"]:last-child,
        div[data-testid="stHorizontalBlock"]:has(> div[data-testid="stColumn"] div[class*="st-key-faculty_nav_rail"]) > div[data-testid="stColumn"]:last-child {
            flex: 1 1 0% !important;
            min-width: 0 !important;
            height: calc(100vh - 142px) !important;
            max-height: calc(100vh - 142px) !important;
            overflow-y: auto !important;
            overscroll-behavior: contain !important;
            padding-right: 8px !important;
            padding-bottom: 24px !important;
            scrollbar-width: thin !important;
            scrollbar-color: #CBD5E1 transparent !important;
        }
        div[data-testid="stHorizontalBlock"]:has(> div[data-testid="stColumn"] div[class*="_nav_rail"]) > div[data-testid="stColumn"]::-webkit-scrollbar {
            width: 6px;
        }
        div[data-testid="stHorizontalBlock"]:has(> div[data-testid="stColumn"] div[class*="_nav_rail"]) > div[data-testid="stColumn"]::-webkit-scrollbar-thumb {
            background: #CBD5E1;
            border-radius: 999px;
        }
    }

    /* Tablet Breakpoint (<= 1024px) */
    @media (max-width: 1024px) {
        .block-container {
            padding-left: 1rem !important;
            padding-right: 1rem !important;
        }
        div[data-testid="stHorizontalBlock"] {
            flex-wrap: wrap !important;
            gap: 12px !important;
        }
        div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
            flex: 1 1 calc(50% - 12px) !important;
            min-width: min(230px, 100%) !important;
        }
        /* Center login card comfortably on tablet & mobile */
        div[data-testid="stHorizontalBlock"]:has(div[class*="st-key-login_card_box"]) > div[data-testid="stColumn"]:first-child,
        div[data-testid="stHorizontalBlock"]:has(div[class*="st-key-login_card_box"]) > div[data-testid="stColumn"]:last-child {
            display: none !important;
        }
        div[data-testid="stHorizontalBlock"]:has(div[class*="st-key-login_card_box"]) > div[data-testid="stColumn"]:nth-child(2) {
            flex: 1 1 100% !important;
            max-width: 520px !important;
            margin: 0 auto !important;
        }
    }

    /* Stack Sidebar above Main Content on Medium/Small Screens (<= 960px) */
    @media (max-width: 960px) {
        div[data-testid="stHorizontalBlock"]:has(> div[data-testid="stColumn"] div[class*="st-key-principal_nav_rail"]) > div[data-testid="stColumn"],
        div[data-testid="stHorizontalBlock"]:has(> div[data-testid="stColumn"] div[class*="st-key-hod_nav_rail"]) > div[data-testid="stColumn"],
        div[data-testid="stHorizontalBlock"]:has(> div[data-testid="stColumn"] div[class*="st-key-faculty_nav_rail"]) > div[data-testid="stColumn"] {
            flex: 1 1 100% !important;
            width: 100% !important;
            min-width: 100% !important;
            position: static !important;
        }
        .custom-table {
            display: block;
            overflow-x: auto;
            white-space: nowrap;
            -webkit-overflow-scrolling: touch;
        }
    }

    /* Mobile Breakpoint (<= 640px) */
    @media (max-width: 640px) {
        .block-container {
            padding-left: 0.75rem !important;
            padding-right: 0.75rem !important;
            padding-bottom: 2rem !important;
        }
        .nav-bar-inner {
            padding: 8px 0 !important;
            gap: 8px !important;
        }
        .nav-logo {
            height: 32px !important;
        }
        .nav-badges-wrap {
            justify-content: flex-start !important;
        }
        .hero-banner {
            margin: 6px auto 18px auto !important;
        }
        .portal-desc {
            min-height: 0 !important;
            margin-bottom: 14px !important;
        }
        div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
            flex: 1 1 100% !important;
            width: 100% !important;
            min-width: 100% !important;
        }
        div[data-testid="stVerticalBlockBorderWrapper"],
        div[class*="st-key-portal_box_"],
        div[class*="st-key-login_card_box"] {
            padding: 16px 14px !important;
        }
        .desktop-label-spacer,
        div[style*="height:27px"],
        div[style*="height: 27px"] {
            display: none !important;
        }
        .stButton > button,
        .stDownloadButton > button {
            min-height: 44px !important;
        }
        .sk-grid-3, .sk-grid-4 {
            grid-template-columns: 1fr !important;
        }
    }

    /* Skeleton Shimmer System */
    @keyframes skShimmer {
        0% { background-position: 200% 0; }
        100% { background-position: -200% 0; }
    }
    .sk-shimmer,
    div[data-testid="stSkeleton"] {
        background: linear-gradient(90deg, #E2E8F0 25%, #F8FAFC 50%, #E2E8F0 75%) !important;
        background-size: 200% 100% !important;
        animation: skShimmer 1.35s ease-in-out infinite !important;
        border-radius: 8px;
    }
    .sk-hero {
        max-width: 1000px;
        margin: 6px auto 18px auto;
        display: flex;
        flex-direction: column;
        align-items: center;
        gap: 10px;
    }
    .sk-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 24px 22px;
        box-shadow: 0 4px 14px rgba(27, 35, 64, 0.04);
    }
    .sk-grid-3 {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 24px;
    }
    .sk-grid-4 {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 14px;
        margin-bottom: 16px;
    }
    .sk-grid-2 {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 16px;
        margin-bottom: 16px;
    }
    .sk-ws-split {
        display: grid;
        grid-template-columns: 270px minmax(0, 1fr);
        gap: 24px;
        align-items: start;
    }
    @media (max-width: 960px) {
        .sk-ws-split {
            grid-template-columns: 1fr;
        }
        .sk-grid-3, .sk-grid-4 {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
        .sk-grid-2 {
            grid-template-columns: 1fr;
        }
    }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# Session State
# ---------------------------------------------------------
if "user" not in st.session_state:
    st.session_state.user = None
if "selected_role" not in st.session_state:
    st.session_state.selected_role = None
if "auth_mode" not in st.session_state:
    st.session_state.auth_mode = "login"
if "active_tab" not in st.session_state:
    st.session_state.active_tab = "Executive Dashboard"
if "sidebar_collapsed" not in st.session_state:
    st.session_state.sidebar_collapsed = False


# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------
def render_html(html_str: str):
    cleaned = "\n".join(line.lstrip() for line in html_str.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def render_skeleton_html(kind: str = "home") -> str:
    """Return clean responsive shimmer skeleton HTML matching Home or Dashboard layout."""
    if kind == "home":
        card_block = """
        <div class="sk-card" style="min-height:310px; display:flex; flex-direction:column; justify-content:space-between;">
            <div>
                <div class="sk-shimmer" style="width:54px; height:54px; border-radius:14px; margin-bottom:16px;"></div>
                <div class="sk-shimmer" style="width:42%; height:13px; margin-bottom:10px;"></div>
                <div class="sk-shimmer" style="width:74%; height:22px; margin-bottom:14px;"></div>
                <div class="sk-shimmer" style="width:100%; height:13px; margin-bottom:8px;"></div>
                <div class="sk-shimmer" style="width:82%; height:13px; margin-bottom:22px;"></div>
            </div>
            <div class="sk-shimmer" style="width:100%; height:46px; border-radius:10px;"></div>
        </div>
        """
        raw = f"""
        <div class="sk-hero">
            <div class="sk-shimmer" style="width:210px; height:24px; border-radius:999px;"></div>
            <div class="sk-shimmer" style="width:62%; max-width:640px; height:28px;"></div>
            <div class="sk-shimmer" style="width:76%; max-width:740px; height:15px;"></div>
            <div style="display:flex; gap:8px; flex-wrap:wrap; justify-content:center; margin-top:2px;">
                <div class="sk-shimmer" style="width:140px; height:26px;"></div>
                <div class="sk-shimmer" style="width:130px; height:26px;"></div>
                <div class="sk-shimmer" style="width:135px; height:26px;"></div>
            </div>
        </div>
        <div class="sk-grid-3">
            {card_block}
            {card_block}
            {card_block}
        </div>
        """
    else:
        kpi_block = """
        <div class="sk-card" style="padding:16px 18px; min-height:104px;">
            <div class="sk-shimmer" style="width:58%; height:12px; margin-bottom:16px;"></div>
            <div class="sk-shimmer" style="width:40%; height:26px; margin-bottom:10px;"></div>
            <div class="sk-shimmer" style="width:72%; height:11px;"></div>
        </div>
        """
        nav_lines = "".join(
            '<div class="sk-shimmer" style="width:100%; height:36px; border-radius:10px; margin-bottom:8px;"></div>'
            for _ in range(7)
        )
        raw = f"""
        <div class="sk-ws-split">
            <div class="sk-card" style="padding:16px 14px;">
                <div class="sk-shimmer" style="width:55%; height:11px; margin-bottom:8px;"></div>
                <div class="sk-shimmer" style="width:75%; height:18px; margin-bottom:16px;"></div>
                {nav_lines}
            </div>
            <div>
                <div class="sk-shimmer" style="width:320px; max-width:70%; height:28px; margin-bottom:8px;"></div>
                <div class="sk-shimmer" style="width:480px; max-width:90%; height:14px; margin-bottom:18px;"></div>
                <div class="sk-grid-4">
                    {kpi_block}{kpi_block}{kpi_block}{kpi_block}
                </div>
                <div class="sk-grid-2">
                    <div class="sk-card" style="min-height:240px;">
                        <div class="sk-shimmer" style="width:46%; height:16px; margin-bottom:16px;"></div>
                        <div class="sk-shimmer" style="width:100%; height:165px; border-radius:10px;"></div>
                    </div>
                    <div class="sk-card" style="min-height:240px;">
                        <div class="sk-shimmer" style="width:48%; height:16px; margin-bottom:16px;"></div>
                        <div class="sk-shimmer" style="width:100%; height:165px; border-radius:10px;"></div>
                    </div>
                </div>
            </div>
        </div>
        """
    return "\n".join(line.lstrip() for line in raw.splitlines() if line.strip())


def render_top_navbar(show_user=False, show_title=True):
    logo_html = (
        f'<img src="data:image/png;base64,{LOGO_B64}" alt="SISTec Logo" class="nav-logo" />'
        if LOGO_B64
        else '<span style="font-weight:700;">SISTec-R</span>'
    )
    title_html = '<span class="nav-sep">|</span><span>Student Performance Predictor</span>' if show_title else ""
    right_html = ""
    if show_user and st.session_state.user:
        u = st.session_state.user
        u_role = u.get("db_role") or u.get("role")
        c_name = str(u.get("college_name") or "SISTec-R")
        full_nm = str(u.get("full_name") or u.get("name") or u.get("username") or "").strip()
        cur_page = str(st.session_state.get("active_tab") or "").strip()

        role_lbl = (
            "Principal"
            if u_role in ("college_admin", "admin", "principal")
            else ("HOD" if u_role == "hod" else "Faculty")
        )

        # Query actual active academic session & live DB alert count (never fabricated)
        sess_badge = ""
        alert_badge = ""
        try:
            ctx = database.auth_context_from_user(u)
            if ctx is not None:
                sess_df = repo.list_academic_sessions_df(ctx)
                if not sess_df.empty:
                    if "is_current" in sess_df.columns and bool(sess_df["is_current"].any()):
                        act_s = sess_df[sess_df["is_current"] == True]
                    else:
                        act_s = sess_df[sess_df["status"] == "active"]
                    if not act_s.empty:
                        sess_name = html.escape(str(act_s.iloc[0]["session_name"]))
                        sess_badge = f'<span class="role-badge-nav" style="background:#1E3A5F; color:#E2E8F0; margin-right:6px;">Session: {sess_name}</span>'

                if u_role == "hod":
                    ov = repo.get_hod_portal_overview_data(ctx)
                    alert_n = int(ov.get("risk_count", 0))
                elif u_role in ("college_admin", "admin", "principal"):
                    recs_df = database.get_students(auth_ctx=ctx)
                    alert_n = int((recs_df["category"] == "At Risk").sum()) if not recs_df.empty else 0
                else:
                    dash_d = repo.get_faculty_dashboard_data(ctx)
                    alert_n = int(dash_d.get("risk_count", 0)) if isinstance(dash_d, dict) else 0

                if alert_n > 0:
                    alert_badge = f'<span class="role-badge-nav" style="background:#7F1D1D; color:#FEE2E2; margin-right:6px;">{alert_n} At-Risk Alert{"s" if alert_n != 1 else ""}</span>'
                else:
                    alert_badge = '<span class="role-badge-nav" style="background:#0F5132; color:#D1FAE5; margin-right:6px;">0 Active Alerts</span>'
        except Exception:
            pass

        page_pill = f'<span class="role-badge-nav" style="background:#203057; color:#2DD4A0; margin-right:6px;">{html.escape(cur_page)}</span>' if cur_page else ""
        prof_lbl = f"{html.escape(full_nm)} &middot; {html.escape(c_name)} &middot; {role_lbl}" if full_nm else f"{html.escape(c_name)} &middot; {role_lbl}"
        right_html = f'{page_pill}{sess_badge}{alert_badge}<span class="role-badge-nav">{prof_lbl}</span>'

    render_html(
        f"""
        <div class="top-nav-strip">
            <div class="nav-bar-inner">
                <div class="nav-brand">{logo_html}{title_html}</div>
                <div class="nav-badges-wrap">{right_html}</div>
            </div>
        </div>
        """
    )


def chip_html(category: str, small: bool = False) -> str:
    cls = "chip-good" if category == "Good" else ("chip-risk" if category == "At Risk" else "chip-average")
    size_cls = "chip-sm" if small else "chip"
    return f'<span class="{size_cls} {cls}">{category}</span>'


def get_allowed_tabs(role: str):
    if role == "hod":
        return list(hod_views.HOD_SECTIONS)
    if role in ("admin", "college_admin", "principal"):
        return list(principal_views.PRINCIPAL_SECTIONS)
    return list(faculty_dashboard_views.FACULTY_SECTIONS)


def render_class_prediction_view(ds_students: pd.DataFrame, ds_meta, thresholds: dict, key_prefix: str):
    """Render saved class-wise prediction KPIs, charts, classified student table, and CSV export."""
    class_lbl = ds_meta["class_name"] if ds_meta is not None and "class_name" in ds_meta else "Class"
    subj_lbl = ds_meta["subject"] if ds_meta is not None and "subject" in ds_meta else ""
    sem_lbl = ds_meta["semester"] if ds_meta is not None and "semester" in ds_meta else ""
    uploaded_at = ds_meta["uploaded_at"] if ds_meta is not None and "uploaded_at" in ds_meta else ""

    render_html(
        f"""
        <div class="info-strip">
            Class: <strong>{class_lbl}</strong> &bull;
            Subject: <strong>{subj_lbl}</strong> &bull;
            Semester: <strong>{sem_lbl}</strong> &bull;
            Saved: <strong>{uploaded_at}</strong>
        </div>
        """
    )

    g_n = int((ds_students["category"] == "Good").sum())
    a_n = int((ds_students["category"] == "Average").sum())
    r_n = int((ds_students["category"] == "At Risk").sum())

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_html(f'<div class="kpi-card"><div class="kpi-title">Students in class</div><div class="kpi-number">{len(ds_students)}</div></div>')
    with k2:
        render_html(f'<div class="kpi-card"><div>{chip_html("Good", small=True)}</div><div class="kpi-number">{g_n}</div></div>')
    with k3:
        render_html(f'<div class="kpi-card"><div>{chip_html("Average", small=True)}</div><div class="kpi-number">{a_n}</div></div>')
    with k4:
        render_html(f'<div class="kpi-card"><div>{chip_html("At Risk", small=True)}</div><div class="kpi-number">{r_n}</div></div>')

    st.markdown('<div style="height: 14px;"></div>', unsafe_allow_html=True)
    ch1, ch2 = st.columns(2, gap="large")
    with ch1:
        with st.container(border=True):
            render_html('<div class="card-heading">Class Performance Distribution</div>')
            cat_counts = pd.DataFrame(
                {
                    "Category": ["Good", "Average", "At Risk"],
                    "Students": [g_n, a_n, r_n],
                }
            )
            fig_bar = px.bar(
                cat_counts,
                x="Category",
                y="Students",
                color="Category",
                color_discrete_map={"Good": "#2DD4A0", "Average": "#F5B731", "At Risk": "#B91C1C"},
                height=230,
            )
            fig_bar.update_layout(
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
                margin=dict(l=8, r=8, t=8, b=8),
                showlegend=False,
                xaxis_title="",
                yaxis_title="Students",
            )
            st.plotly_chart(fig_bar, use_container_width=True, config={"displayModeBar": False}, key=f"{key_prefix}_bar")

    with ch2:
        with st.container(border=True):
            render_html('<div class="card-heading">Attendance vs Overall Score</div>')
            fig_scat = px.scatter(
                ds_students,
                x="attendance",
                y="overall_score",
                color="category",
                color_discrete_map={"Good": "#2DD4A0", "Average": "#F5B731", "At Risk": "#B91C1C"},
                hover_data=["student_id", "overall_score", "main_reason"],
                labels={"attendance": "Attendance (%)", "overall_score": "Overall (%)"},
                height=230,
            )
            fig_scat.add_vline(x=thresholds["risk_att"], line_dash="dash", line_color="#B91C1C")
            fig_scat.add_hline(y=thresholds["risk_score"], line_dash="dash", line_color="#B91C1C")
            fig_scat.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", margin=dict(l=8, r=8, t=8, b=8), legend_title="")
            st.plotly_chart(fig_scat, use_container_width=True, config={"displayModeBar": False}, key=f"{key_prefix}_scat")

    with st.container(border=True):
        cat_f = st.selectbox(
            "Filter classification results",
            ["All", "At Risk", "Average", "Good"],
            key=f"{key_prefix}_cat_filter",
        )
        view_s = ds_students if cat_f == "All" else ds_students[ds_students["category"] == cat_f]

        rows_html = ""
        for _, sr in view_s.iterrows():
            conf_val = float(sr.get("confidence", 0.0) or 0.0)
            conf_str = f"{conf_val:.1f}%" if conf_val > 0 else "Policy Baseline"
            mod_str = str(sr.get("model_version", "Policy Baseline") or "Policy Baseline")
            prev_p = sr.get("previous_performance")
            prev_bk = int(sr.get("previous_backlogs", 0) or 0)
            prev_txt = f"{prev_p:.0f}% / {prev_bk} bk" if pd.notna(prev_p) else f"— / {prev_bk} bk"
            rows_html += f"""
            <tr>
                <td style="font-weight:600;">{sr['student_id']}</td>
                <td>{sr['attendance']}%</td>
                <td>{int(sr['internal_1'] + sr['internal_2'])} / 70</td>
                <td>{sr['assignment']} / 10</td>
                <td>{sr['practical']} / 50</td>
                <td>{prev_txt}</td>
                <td>{sr['overall_score']}%</td>
                <td>{chip_html(sr['category'], small=True)}</td>
                <td>{conf_str}</td>
                <td style="font-size:12px; color:#64748B;">{mod_str}</td>
                <td style="color:#1B2340; font-size:12.5px;">{sr['recovery_plan']}</td>
            </tr>
            """
        render_html(
            f"""
            <div style="overflow-x:auto;">
            <table class="custom-table">
                <thead>
                    <tr><th>Student ID</th><th>Att %</th><th>Internals</th><th>Assn</th><th>Practical</th><th>Prev / Backlogs</th><th>Est. Score</th><th>Category</th><th>Confidence</th><th>Engine</th><th>Suggested Academic Support Action</th></tr>
                </thead>
                <tbody>{rows_html}</tbody>
            </table>
            </div>
            """
        )

        st.markdown('<div style="height: 12px;"></div>', unsafe_allow_html=True)
        safe_slug = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in f"{class_lbl}_{subj_lbl}")
        from ui.shared import dataframe_to_excel_bytes, sanitize_df_for_spreadsheet
        dl1, dl2, _ = st.columns([1.2, 1.2, 2.4])
        with dl1:
            st.download_button(
                "Export Class Report (CSV)",
                data=sanitize_df_for_spreadsheet(view_s).to_csv(index=False).encode("utf-8"),
                file_name=f"{safe_slug}_predictions.csv",
                mime="text/csv",
                use_container_width=True,
                key=f"{key_prefix}_dl",
            )
        with dl2:
            st.download_button(
                "Export Class Report (Excel)",
                data=dataframe_to_excel_bytes(view_s, "Class_Predictions"),
                file_name=f"{safe_slug}_predictions.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
                key=f"{key_prefix}_dl_xlsx",
            )


def parse_number(raw_val: str, min_v: float, max_v: float, label: str, required: bool = True):
    s = str(raw_val or "").strip()
    if not s:
        if not required:
            return None, None
        return None, f"{label} cannot be empty."
    try:
        num = float(s)
    except ValueError:
        return None, f"{label} must be a valid number."
    if num < min_v or num > max_v:
        return None, f"{label} must be between {min_v:g} and {max_v:g}."
    return num, None


# ---------------------------------------------------------
# Restore Signed Session Across Browser Refreshes (F5)
# ---------------------------------------------------------
if st.session_state.user is None:
    _qp_auth = st.query_params.get("auth")
    if _qp_auth:
        _restored_user = repo.verify_signed_session_token(_qp_auth)
        if _restored_user is not None:
            st.session_state.user = _restored_user
            st.session_state._home_skeleton_done = True
            _allowed_restored = get_allowed_tabs(_restored_user["role"])
            _qp_tab = st.query_params.get("tab")
            if _qp_tab in _allowed_restored:
                st.session_state.active_tab = _qp_tab
            else:
                st.session_state.active_tab = _allowed_restored[0]
            st.session_state._last_rendered_tab = st.session_state.active_tab
        else:
            clear_auth_query_params()
    elif st.session_state.selected_role is None:
        _qp_portal = st.query_params.get("portal")
        if _qp_portal in ("admin", "hod", "faculty"):
            st.session_state.selected_role = _qp_portal
            st.session_state._home_skeleton_done = True

# ---------------------------------------------------------
# VIEW 1: FRONT PAGE (Principal, HOD & Faculty Portals)
# ---------------------------------------------------------
if st.session_state.user is None:
    st.session_state._last_rendered_tab = None

if st.session_state.user is None and st.session_state.selected_role is None:
    render_top_navbar(show_user=False, show_title=True)
    _portal_trans = st.session_state.pop("portal_transition", None)
    if _portal_trans == "back":
        render_html(
            """
            <style>
                @keyframes cardFlipBack {
                    0% {
                        opacity: 0.25;
                        transform: perspective(1200px) rotateY(-88deg) scale(0.96);
                    }
                    100% {
                        opacity: 1;
                        transform: perspective(1200px) rotateY(0deg) scale(1);
                    }
                }
                div[class*="st-key-portal_box_"] {
                    transform-style: preserve-3d;
                    backface-visibility: hidden;
                    animation: cardFlipBack 0.52s cubic-bezier(0.22, 1, 0.36, 1) both;
                }
                @media (prefers-reduced-motion: reduce) {
                    div[class*="st-key-portal_box_"] {
                        animation: none !important;
                    }
                }
            </style>
            """
        )
    render_html(
        """
        <style>
            .block-container {
                padding-bottom: 1rem !important;
            }
            .top-nav-strip {
                margin-bottom: 12px !important;
            }
            .nav-bar-inner {
                min-height: 54px !important;
                padding: 6px 0 !important;
            }
        </style>
        """
    )
    if not st.session_state.get("_home_skeleton_done"):
        _home_sk = st.empty()
        _home_sk.markdown(render_skeleton_html("home"), unsafe_allow_html=True)
        time.sleep(0.45)
        st.session_state._home_skeleton_done = True
        _home_sk.empty()
    with st.container(key="portal_selection_view"):
        render_html(
            """
            <style>
                div[class*="st-key-portal_selection_view"] iframe {
                    display: block !important;
                    margin: -4px auto 0 auto !important;
                    background: transparent !important;
                }
            </style>
            <div class="hero-banner" style="margin-bottom: 4px;">
                <div class="hero-eyebrow" style="margin-bottom: 4px;">SISTec-R &bull; Academic Intelligence</div>
            </div>
            """
        )
        components.html(
            """
            <!DOCTYPE html>
            <html>
            <head>
                <meta charset="utf-8" />
                <style>
                    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@700&display=swap');
                    html, body {
                        margin: 0;
                        padding: 0;
                        width: 100%;
                        height: 100%;
                        background: transparent !important;
                        overflow: hidden;
                        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
                    }
                    .tw-wrap {
                        width: 100%;
                        height: 40px;
                        display: flex;
                        align-items: center;
                        justify-content: center;
                        text-align: center;
                    }
                    .tw-text {
                        font-size: clamp(16px, 2.1vw, 26px);
                        font-weight: 700;
                        color: #1B2340;
                        letter-spacing: -0.02em;
                        line-height: 1.22;
                        white-space: nowrap;
                    }
                    .tw-cursor {
                        display: inline-block;
                        margin-left: 2px;
                        color: #0D9488;
                        font-weight: 700;
                        animation: twPulse 1s cubic-bezier(0.4, 0, 0.6, 1) infinite;
                    }
                    @keyframes twPulse {
                        0%, 100% { opacity: 1; }
                        50% { opacity: 0.15; }
                    }
                    @media (prefers-reduced-motion: reduce) {
                        .tw-cursor { animation: none; }
                    }
                </style>
            </head>
            <body>
                <div class="tw-wrap" role="heading" aria-level="1">
                    <span class="tw-text"><span id="tw-out"></span><span class="tw-cursor">|</span></span>
                </div>
                <script>
                    (function () {
                        const texts = [
                            "Student Performance Prediction & Early-Warning System",
                            "Pre-Exam Academic Risk & Explainable AI Analytics",
                            "Closed-Loop Mentoring for Principal, HOD & Faculty"
                        ];
                        const speed = 70;
                        const deleteSpeed = 40;
                        const delay = 1800;
                        const loop = true;

                        let textArrayIndex = 0;
                        let currentIndex = 0;
                        let isDeleting = false;
                        let displayText = "";
                        const out = document.getElementById("tw-out");

                        function tick() {
                            const currentText = texts[textArrayIndex] || "";
                            if (!currentText) return;

                            if (!isDeleting) {
                                if (currentIndex < currentText.length) {
                                    displayText += currentText[currentIndex];
                                    currentIndex += 1;
                                    out.textContent = displayText;
                                    setTimeout(tick, speed);
                                } else if (loop) {
                                    setTimeout(function () {
                                        isDeleting = true;
                                        setTimeout(tick, deleteSpeed);
                                    }, delay);
                                }
                            } else {
                                if (displayText.length > 0) {
                                    displayText = displayText.slice(0, -1);
                                    out.textContent = displayText;
                                    setTimeout(tick, deleteSpeed);
                                } else {
                                    isDeleting = false;
                                    currentIndex = 0;
                                    textArrayIndex = (textArrayIndex + 1) % texts.length;
                                    setTimeout(tick, speed);
                                }
                            }
                        }
                        tick();
                    })();
                </script>
            </body>
            </html>
            """,
            height=42,
            scrolling=False,
        )
        render_html(
            """
            <div class="hero-banner" style="margin-top: 0;">
                <p class="hero-desc">
                    Pre-examination risk forecasting, explainable AI diagnostics, and closed-loop mentoring across Principal, HOD, and Faculty portals.
                </p>
                <div class="hero-pills">
                    <span class="hero-pill" data-tip="10 ML models trained on pre-exam academic indicators">Pre-Exam ML Forecasting</span>
                    <span class="hero-pill" data-tip="Transparent factor-level risk attribution &amp; What-If simulator">Explainable AI (SHAP)</span>
                    <span class="hero-pill" data-tip="Isolated Principal, HOD &amp; Faculty institutional access">Role-Scoped Analytics</span>
                </div>
            </div>
            """
        )

        roles_info = [
            (
                "admin",
                "Principal Portal",
                "College Administration",
                "Institution-wide KPIs, department &amp; HOD governance, reports, and AI oversight.",
                "#312E81",
                "#EEF2FF",
                '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#312E81" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="3" y1="22" x2="21" y2="22"/><line x1="6" y1="18" x2="6" y2="11"/><line x1="10" y1="18" x2="10" y2="11"/><line x1="14" y1="18" x2="14" y2="11"/><line x1="18" y1="18" x2="18" y2="11"/><polygon points="12 2 20 7 4 7 12 2"/></svg>',
            ),
            (
                "hod",
                "HOD Portal",
                "Department Administration",
                "Department faculty &amp; student rosters, class/subject setup, at-risk tracking, and reports.",
                "#1B2340",
                "#EEF1FB",
                '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#1B2340" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 10v6M2 10l10-5 10 5-10 5z"/><path d="M6 12v5c3 3 9 3 12 0v-5"/></svg>',
            ),
            (
                "faculty",
                "Faculty Portal",
                "Academic Management",
                "Cohort uploads, ML model training, individual &amp; batch predictions, SHAP, and mentoring.",
                "#0D9488",
                "#E6FBF3",
                '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#0D9488" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z"/><path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z"/></svg>',
            ),
        ]

        col_principal, col_hod, col_faculty = st.columns(3, gap="large")
        for col_widget, (role_key, role_title, role_tag, role_desc, accent, icon_bg, icon_svg) in zip([col_principal, col_hod, col_faculty], roles_info):
            with col_widget:
                with st.container(border=True, key=f"portal_box_{role_key}"):
                    render_html(
                        f"""
                        <div class="portal-icon-box" style="background-color: {icon_bg};">{icon_svg}</div>
                        <div class="portal-role-name">{role_title}</div>
                        <div class="portal-tag">{role_tag}</div>
                        <div class="portal-desc">{role_desc}</div>
                        """
                    )

                    st.button(
                        "Login",
                        key=f"select_role_{role_key}",
                        type="primary",
                        use_container_width=True,
                        on_click=select_portal,
                        args=(role_key,)
                    )
# ---------------------------------------------------------
# VIEW 2: ROLE-SPECIFIC LOGIN (Principal, HOD & Faculty)
# ---------------------------------------------------------
elif st.session_state.user is None and st.session_state.selected_role is not None:
    render_top_navbar(show_user=False, show_title=True)
    _login_trans = st.session_state.pop("portal_transition", None)
    _login_anim_rule = (
        "animation: cardFlipForward 0.52s cubic-bezier(0.22, 1, 0.36, 1) both;"
        if _login_trans == "forward"
        else ""
    )
    role_key = st.session_state.selected_role
    portal_titles = {
        "admin": ("Principal Portal", "College Administration", "#312E81"),
        "hod": ("HOD Portal", "Department Administration", "#1B2340"),
        "faculty": ("Faculty Portal", "Academic Management", "#0D9488"),
    }
    role_title, role_sub, role_accent = portal_titles.get(role_key, (f"{role_key.capitalize()} Portal", "", "#1B2340"))

    render_html(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,500;6..72,600&display=swap');

            @keyframes cardFlipForward {
                0% {
                    opacity: 0.25;
                    transform: perspective(1200px) rotateY(88deg) scale(0.96);
                }
                100% {
                    opacity: 1;
                    transform: perspective(1200px) rotateY(0deg) scale(1);
                }
            }

            .block-container {
                position: relative;
                z-index: 1;
            }

            div[class*="st-key-login_card_box"] {
                position: relative;
                z-index: 2;
                max-width: 440px !important;
                margin: 22px auto 18px auto !important;
                border-radius: 4px !important;
                border: 1px solid #CBD5E1 !important;
                background-color: #FFFFFF !important;
                box-shadow: 8px 8px 0 0 #CBD5E1 !important;
                padding: 28px 30px 24px 30px !important;
                transform-style: preserve-3d;
                backface-visibility: hidden;
                transition: transform 0.22s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.22s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.22s ease !important;
                __LOGIN_ANIM_RULE__
            }
            div[class*="st-key-login_card_box"]:hover,
            div[class*="st-key-login_card_box"]:active {
                transform: translate(-2px, -5px) !important;
                box-shadow: 12px 13px 0 0 #CBD5E1 !important;
                border-color: #94A3B8 !important;
            }
            @media (prefers-reduced-motion: reduce) {
                div[class*="st-key-login_card_box"] {
                    animation: none !important;
                    transition: none !important;
                }
            }

            .login01-header {
                display: flex;
                flex-direction: column;
                align-items: center;
                gap: 10px;
                text-align: center;
                padding-bottom: 18px;
                margin-bottom: 18px;
                border-bottom: 1px solid #E2E8F0;
            }
            .login01-mark {
                width: 28px;
                height: 28px;
                color: #1B2340;
            }
            .login01-title {
                margin: 0 !important;
                font-family: 'Newsreader', Georgia, 'Times New Roman', serif !important;
                font-size: 30px !important;
                font-weight: 500 !important;
                letter-spacing: -0.02em !important;
                line-height: 1.15 !important;
                color: #1B2340 !important;
            }
            .login01-sub {
                margin: 2px 0 0 0 !important;
                font-size: 13px !important;
                font-weight: 500 !important;
                color: #475569 !important;
                line-height: 1.4 !important;
            }

            div[class*="st-key-login_card_box"] .stTextInput label {
                font-size: 11.5px !important;
                font-weight: 600 !important;
                text-transform: uppercase !important;
                letter-spacing: 0.06em !important;
                color: #64748B !important;
                margin-bottom: 4px !important;
            }
            div[class*="st-key-login_card_box"] .stTextInput div[data-baseweb="input"] {
                border: 1px solid #CBD5E1 !important;
                border-radius: 6px !important;
                background-color: #FFFFFF !important;
                box-shadow: 0 1px 2px rgba(27, 35, 64, 0.04) !important;
                transition: border-color 0.15s ease, box-shadow 0.15s ease !important;
            }
            div[class*="st-key-login_card_box"] .stTextInput div[data-baseweb="input"]:focus-within {
                border-color: #1B2340 !important;
                box-shadow: 0 0 0 3px rgba(27, 35, 64, 0.12) !important;
            }
            div[class*="st-key-login_card_box"] .stTextInput div[data-baseweb="base-input"] {
                border: none !important;
                background-color: transparent !important;
            }
            div[class*="st-key-login_card_box"] .stTextInput input {
                border: none !important;
                box-shadow: none !important;
                background-color: transparent !important;
                font-size: 14px !important;
                padding: 9px 12px !important;
                min-height: 40px !important;
                color: #1B2340 !important;
            }
            div[class*="st-key-login_card_box"] .stTextInput input:focus {
                border: none !important;
                box-shadow: none !important;
            }
            div[class*="st-key-login_card_box"] .stTextInput button {
                border: none !important;
                background: transparent !important;
                color: #64748B !important;
                box-shadow: none !important;
            }
            div[class*="st-key-login_card_box"] .stTextInput button:hover {
                color: #1B2340 !important;
                background: #F1F5F9 !important;
            }

            div[class*="st-key-login_card_box"] .stButton > button[kind="primary"] {
                border-radius: 6px !important;
                background-color: #1B2340 !important;
                color: #FFFFFF !important;
                min-height: 44px !important;
                font-size: 14px !important;
                font-weight: 600 !important;
                letter-spacing: 0.01em !important;
                box-shadow: none !important;
            }
            div[class*="st-key-login_card_box"] .stButton > button[kind="primary"]:hover {
                background-color: #0F172A !important;
            }
            div[class*="st-key-login_card_box"] .stButton > button[kind="secondary"] {
                border-radius: 6px !important;
                border: 1px solid #CBD5E1 !important;
                background-color: #FFFFFF !important;
                color: #1B2340 !important;
                min-height: 40px !important;
                font-size: 13.5px !important;
                font-weight: 500 !important;
            }
            div[class*="st-key-login_card_box"] .stButton > button[kind="secondary"]:hover {
                background-color: #F8FAFC !important;
                border-color: #94A3B8 !important;
            }

            @media (max-width: 640px) {
                div[class*="st-key-login_card_box"] {
                    margin: 10px auto 14px auto !important;
                    padding: 22px 18px 20px 18px !important;
                    box-shadow: 5px 5px 0 0 #CBD5E1 !important;
                }
                .login01-title {
                    font-size: 26px !important;
                }
            }
        </style>
        """.replace("__LOGIN_ANIM_RULE__", _login_anim_rule)
    )

    with st.container(key="role_login_view"):
        _, mid_col, _ = st.columns([1, 1.35, 1])
        with mid_col:
            with st.container(border=True, key="login_card_box"):
                can_bootstrap_principal = (role_key == "admin") and (not repo.has_college_admin())
                is_admin_register = can_bootstrap_principal and st.session_state.get("auth_mode") == "register"
                sub_line = f'<p class="login01-sub">{role_title}{f" &bull; {role_sub}" if role_sub else ""}</p>'
                if is_admin_register:
                    render_html(
                        f"""
                        <div class="login01-header">
                            <svg class="login01-mark" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
                                <path d="M2.3 12h2.4v10.95h6.2V14.6h4.6v8.35h6.2V12h-2.4V1.05h-6.2V9.4H8.5V1.05H2.3Z" />
                            </svg>
                            <div class="login01-title">Initial Principal Setup</div>
                            {sub_line}
                        </div>
                        """
                    )
                    reg_name = st.text_input("Full Name", key="adm_reg_name", placeholder="e.g., Dr. Principal Name")
                    reg_uname = st.text_input("Username", key="adm_reg_uname", placeholder="Minimum 3 characters, no spaces")
                    reg_email = st.text_input("Email (optional)", key="adm_reg_email", placeholder="principal@sistecr.ac.in")
                    reg_pwd = st.text_input("Password", type="password", key="adm_reg_pwd", placeholder="Minimum 6 characters")
                    reg_pwd2 = st.text_input("Confirm Password", type="password", key="adm_reg_pwd2", placeholder="Re-enter password")

                    st.markdown('<div style="height: 8px;"></div>', unsafe_allow_html=True)
                    if st.button("Create Account", key="btn_submit_adm_register", type="primary", use_container_width=True):
                        if reg_pwd != reg_pwd2:
                            st.error("Passwords do not match.")
                        else:
                            new_u, reg_err = repo.register_principal_account(
                                reg_uname, reg_pwd, reg_name, email=reg_email
                            )
                            if reg_err:
                                st.error(reg_err)
                            else:
                                st.session_state.user = new_u
                                st.session_state.auth_mode = "login"
                                st.session_state.active_tab = get_allowed_tabs(new_u["role"])[0]
                                st.session_state._dash_skeleton = True
                                st.query_params.pop("portal", None)
                                st.query_params["auth"] = repo.create_signed_session_token(new_u)
                                st.query_params["tab"] = st.session_state.active_tab
                                st.rerun()

                    st.button(
                        "Back to Login",
                        key="btn_adm_back_login",
                        type="secondary",
                        use_container_width=True,
                        on_click=set_auth_mode,
                        args=("login",),
                    )
                else:
                    render_html(
                        f"""
                        <div class="login01-header">
                            <svg class="login01-mark" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
                                <path d="M2.3 12h2.4v10.95h6.2V14.6h4.6v8.35h6.2V12h-2.4V1.05h-6.2V9.4H8.5V1.05H2.3Z" />
                            </svg>
                            <div class="login01-title">Login</div>
                            {sub_line}
                        </div>
                        """
                    )

                    if st.session_state.get("session_notice"):
                        st.warning(st.session_state.pop("session_notice"))

                    uname = st.text_input("Username or Email", key="login_uname", placeholder="")
                    pwd = st.text_input("Password", type="password", key="login_pwd", placeholder="")

                    st.markdown('<div style="height: 8px;"></div>', unsafe_allow_html=True)
                    if st.button("Login", key="btn_submit_login", type="primary", use_container_width=True):
                        if not uname.strip() or not pwd:
                            st.error("Username/email and password are required.")
                        else:
                            auth_user, auth_err = database.authenticate_user(uname, pwd, expected_role=role_key)
                            if auth_err:
                                st.error(auth_err)
                            else:
                                st.session_state.user = auth_user
                                st.session_state.active_tab = get_allowed_tabs(auth_user["role"])[0]
                                st.session_state._dash_skeleton = True
                                st.query_params.pop("portal", None)
                                st.query_params["auth"] = repo.create_signed_session_token(auth_user)
                                st.query_params["tab"] = st.session_state.active_tab
                                st.rerun()

                    if can_bootstrap_principal:
                        st.button(
                            "Initial Setup (Create Principal)",
                            key="btn_adm_open_register",
                            type="secondary",
                            use_container_width=True,
                            on_click=set_auth_mode,
                            args=("register",),
                        )

                st.button(
                    "Back to portal selection",
                    key="btn_back_portals",
                    type="secondary",
                    use_container_width=True,
                    on_click=back_to_portals,
                )

# ---------------------------------------------------------
# VIEW 3: LOGGED-IN ADMIN & FACULTY PORTALS
# ---------------------------------------------------------
else:
    user = st.session_state.user
    _chk_ctx = database.auth_context_from_user(user)
    _sess_ok, _sess_err = repo.is_session_still_valid(_chk_ctx)
    if not _sess_ok:
        st.session_state.user = None
        st.session_state.session_notice = _sess_err or "Your session expired or was invalidated. Please sign in again."
        clear_auth_query_params()
        st.rerun()

    if user.get("must_change_password"):
        render_top_navbar(show_user=True, show_title=True)
        _, _mc_col, _ = st.columns([1.0, 1.5, 1.0])
        with _mc_col:
            with st.container(border=True):
                st.markdown('<div class="card-heading">Password Update Required</div>', unsafe_allow_html=True)
                st.warning("Your account is using a temporary or reset password. Choose a new personal password (min 8 characters) before accessing the portal.")
                _mc_cur = st.text_input("Current / Temporary Password", type="password", key="mc_cur_pwd")
                _mc_new1 = st.text_input("New Password (min 8 chars)", type="password", key="mc_new_pwd1")
                _mc_new2 = st.text_input("Confirm New Password", type="password", key="mc_new_pwd2")
                _mc_b1, _mc_b2 = st.columns(2)
                if _mc_b1.button("Update Password & Continue", key="btn_mc_submit", type="primary", use_container_width=True):
                    ok_pw, msg_pw = repo.change_own_password(_chk_ctx, _mc_cur, _mc_new1, _mc_new2)
                    if ok_pw:
                        refreshed_u, ref_err = database.authenticate_user(user["username"], _mc_new1)
                        if refreshed_u and not ref_err:
                            st.session_state.user = refreshed_u
                            st.session_state.active_tab = get_allowed_tabs(refreshed_u["role"])[0]
                        else:
                            st.session_state.user["must_change_password"] = False
                            st.session_state.user["session_version"] = int(user.get("session_version", 1)) + 1
                        st.query_params["auth"] = repo.create_signed_session_token(st.session_state.user)
                        st.query_params["tab"] = st.session_state.active_tab
                        st.success("Password updated cleanly.")
                        st.rerun()
                    else:
                        st.error(msg_pw)
                if _mc_b2.button("Sign Out", key="btn_mc_signout", type="secondary", use_container_width=True):
                    repo.record_logout_event(_chk_ctx)
                    st.session_state.user = None
                    st.session_state.selected_role = None
                    st.session_state.auth_mode = "login"
                    clear_auth_query_params()
                    st.rerun()
        st.stop()

    role = user["role"]
    allowed_tabs = get_allowed_tabs(role)
    if st.session_state.active_tab not in allowed_tabs:
        st.session_state.active_tab = allowed_tabs[0]
    if st.query_params.get("tab") != st.session_state.active_tab:
        st.query_params["tab"] = st.session_state.active_tab
    if not st.query_params.get("auth"):
        st.query_params["auth"] = repo.create_signed_session_token(user)

    render_top_navbar(show_user=True, show_title=True)

    _dash_sk_slot = None
    _sk_t0 = 0.0
    if st.session_state.pop("_dash_skeleton", False) or st.session_state.get("_last_rendered_tab") != st.session_state.active_tab:
        _dash_sk_slot = st.empty()
        _dash_sk_slot.markdown(render_skeleton_html("dashboard"), unsafe_allow_html=True)
        _sk_t0 = time.perf_counter()

    _ws_stack = ExitStack()
    if role in ("faculty", "admin", "college_admin", "principal", "hod"):
        tog_lbl = "Show Navigation" if st.session_state.get("sidebar_collapsed") else "Collapse Sidebar"
        if st.button(tog_lbl, key="btn_toggle_sidebar", type="secondary"):
            st.session_state.sidebar_collapsed = not st.session_state.get("sidebar_collapsed", False)
            st.rerun()

    if role == "faculty":
        if not st.session_state.get("sidebar_collapsed", False):
            _fac_nav_col, _fac_main_col = st.columns([1.32, 3.88], gap="large")
            with _fac_nav_col:
                faculty_dashboard_views.render_faculty_sidebar_nav(user, st.session_state.active_tab)
            _ws_stack.enter_context(_fac_main_col)
    elif role in ("admin", "college_admin", "principal"):
        if not st.session_state.get("sidebar_collapsed", False):
            _pri_nav_col, _pri_main_col = st.columns([1.32, 3.88], gap="large")
            with _pri_nav_col:
                principal_views.render_principal_sidebar_nav(user, st.session_state.active_tab)
            _ws_stack.enter_context(_pri_main_col)
    elif role == "hod":
        if not st.session_state.get("sidebar_collapsed", False):
            _hod_nav_col, _hod_main_col = st.columns([1.32, 3.88], gap="large")
            with _hod_nav_col:
                hod_views.render_hod_sidebar_nav(user, st.session_state.active_tab)
            _ws_stack.enter_context(_hod_main_col)
    else:
        # Fallback Horizontal Navigation Row
        col_weights = [max(1.0, len(t) * 0.085) for t in allowed_tabs] + [0.35, 0.95]
        nav_cols = st.columns(col_weights)
        for idx, tab_name in enumerate(allowed_tabs):
            with nav_cols[idx]:
                is_act = st.session_state.active_tab == tab_name
                st.markdown(f'<div class="nav-tab-btn {"active" if is_act else ""}">', unsafe_allow_html=True)
                if st.button(tab_name, key=f"nav_{tab_name}", use_container_width=True):
                    st.session_state.active_tab = tab_name
                    st.rerun()
                st.markdown("</div>", unsafe_allow_html=True)

        with nav_cols[-1]:
            if st.button("Sign out", key="btn_signout", type="secondary", use_container_width=True):
                repo.record_logout_event(database.auth_context_from_user(user))
                st.session_state.user = None
                st.session_state.selected_role = None
                st.session_state.auth_mode = "login"
                st.session_state.pop("selected_class_ds_id", None)
                clear_auth_query_params()
                st.rerun()

        st.markdown("<hr style='margin: 0 0 18px 0; border-color: #CBD5E1;'/>", unsafe_allow_html=True)

    current_tab = st.session_state.active_tab
    auth_ctx = database.auth_context_from_user(user)
    college_id = user.get("college_id")
    thresholds = database.get_thresholds(college_id=college_id)

    # -----------------------------------------------------
    # HOD PORTAL & DISABLED SUPER ADMIN GUARD
    # -----------------------------------------------------
    if role == "super_admin":
        st.error("Super Admin portal is disabled in single-college SISTec-R mode.")
        st.session_state.user = None
        clear_auth_query_params()
        st.rerun()
    elif role in ("admin", "college_admin", "principal"):
        principal_views.render_principal_portal(
            user=user,
            auth_ctx=auth_ctx,
            college_id=college_id,
            current_tab=current_tab,
            thresholds=thresholds,
            database=database,
            ml_engine=ml_engine,
        )
    elif role == "hod":
        hod_views.render_hod_portal(user, auth_ctx, current_tab, thresholds, database)

    # -----------------------------------------------------
    # FACULTY DASHBOARD (Phase 2)
    # -----------------------------------------------------
    elif current_tab == "Dashboard" and role == "faculty":
        faculty_dashboard_views.render_faculty_dashboard(user, auth_ctx, college_id, thresholds)

    # -----------------------------------------------------
    # ACADEMIC ANALYTICS (Phase 6 Interactive Plotly Suite)
    # -----------------------------------------------------
    elif current_tab == "Academic Analytics" and role == "faculty":
        analytics_views.render_faculty_academic_analytics(user, auth_ctx, thresholds)

    # -----------------------------------------------------
    # MY PROFILE & SETTINGS (Phase 8 Full Settings)
    # -----------------------------------------------------
    elif current_tab == "My Profile & Settings" and role == "faculty":
        profile_views.render_faculty_profile_settings(user, auth_ctx)

    # -----------------------------------------------------
    # MODEL TRAINING (Faculty Phase G2+ Dataset & Preprocessing Hub)
    # -----------------------------------------------------
    elif current_tab == "Model Training" and role == "faculty":
        ml_training_views.render_faculty_model_training_view(
            user=user,
            auth_ctx=auth_ctx,
            college_id=college_id,
            thresholds=thresholds,
        )

    # -----------------------------------------------------
    # TAB 1: ADMIN DEPARTMENT HUB (College Analytics Dashboard)
    # -----------------------------------------------------
    elif current_tab == "Department Hub":
        college_admin_views.render_college_analytics_hub(user, auth_ctx, college_id, thresholds, database)

    # -----------------------------------------------------
    # TAB: ACADEMIC SETUP & FACULTY ASSIGNMENTS (College Admin)
    # -----------------------------------------------------
    elif current_tab == "Academic Setup" and role == "admin":
        college_admin_views.render_academic_setup_tab(user, auth_ctx, database)

    # -----------------------------------------------------
    # TAB: MY CLASSES (Assigned Class Cards, Roster & Student Profiles)
    # -----------------------------------------------------
    elif current_tab == "My Classes":
        my_classes_views.render_my_classes_portal(
            user=user,
            auth_ctx=auth_ctx,
            thresholds=thresholds,
            database=database,
            render_class_prediction_fn=render_class_prediction_view,
        )

    # -----------------------------------------------------
    # TAB 2: DATA MANAGEMENT (Faculty 5-Tab Hub) / UPLOAD CLASS DATA (Admin)
    # -----------------------------------------------------
    elif current_tab in ("Upload Class Data", "Data Management"):
        if role == "faculty":
            upload_views.render_data_management_hub(
                user=user,
                role=role,
                auth_ctx=auth_ctx,
                college_id=college_id,
                thresholds=thresholds,
                database=database,
                ml_engine=ml_engine,
                render_class_prediction_fn=render_class_prediction_view,
            )
        else:
            upload_views.render_upload_tab(
                user=user,
                role=role,
                auth_ctx=auth_ctx,
                college_id=college_id,
                thresholds=thresholds,
                database=database,
                ml_engine=ml_engine,
                render_class_prediction_fn=render_class_prediction_view,
            )

    # -----------------------------------------------------
    # FACULTY PERFORMANCE PREDICTION & WHAT-IF SIMULATOR (Phase 5)
    # -----------------------------------------------------
    elif current_tab == "Performance Prediction" and role == "faculty":
        prediction_views.render_performance_prediction_view(
            user=user,
            role=role,
            auth_ctx=auth_ctx,
            college_id=college_id,
            thresholds=thresholds,
            database=database,
            ml_engine=ml_engine,
        )

    # -----------------------------------------------------
    # TAB 3: PREDICT & WHAT-IF SIMULATOR (College Admin)
    # -----------------------------------------------------
    elif current_tab == "Predict & What-If":
        st.markdown('<div class="page-title">Predict & what-if simulator</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="page-subtitle">Simulate pre-exam interventions and inspect real-time SHAP attribution and recovery targets. Estimates only; the teacher makes the final decision.</div>',
            unsafe_allow_html=True,
        )

        scope_user = None if role == "admin" else user["username"]
        students_df = database.get_students(uploaded_by=scope_user, auth_ctx=auth_ctx)

        if "sim_vals" not in st.session_state:
            st.session_state.sim_vals = {
                "sid": "S-0142",
                "att": 58.0,
                "i1": 10.0,
                "i2": 18.0,
                "asn": 6.0,
                "prac": 28.0,
                "prev_perf": 52.0,
                "prev_bk": 1,
            }

        col_l, col_r = st.columns([1, 1], gap="large")
        with col_l:
            with st.container(border=True):
                render_html('<div class="card-heading">Pre-exam parameters & live what-if sliders</div>')

                if not students_df.empty:
                    stu_map = {
                        f"{r['student_id']} ({r['class_name']} - {r['subject']})": r
                        for _, r in students_df.iterrows()
                    }
                    opts = ["-- Custom entry --"] + list(stu_map.keys())
                    chosen = st.selectbox("Load student from uploaded dataset", opts)
                    if chosen != "-- Custom entry --" and chosen != st.session_state.get("last_sim_pick"):
                        row = stu_map[chosen]
                        p_perf = float(row["previous_performance"]) if pd.notna(row.get("previous_performance")) else float(row.get("exam_marks", 60.0))
                        p_bk = int(row["previous_backlogs"]) if pd.notna(row.get("previous_backlogs")) else 0
                        st.session_state.sim_vals = {
                            "sid": str(row["student_id"]),
                            "att": float(row["attendance"]),
                            "i1": float(row["internal_1"]),
                            "i2": float(row["internal_2"]),
                            "asn": float(row["assignment"]),
                            "prac": float(row["practical"]),
                            "prev_perf": max(0.0, min(100.0, p_perf)),
                            "prev_bk": max(0, min(20, p_bk)),
                        }
                        st.session_state.last_sim_pick = chosen
                        st.rerun()

                s_sid = st.text_input("Student ID (anonymised)", value=st.session_state.sim_vals["sid"])
                s_att = st.slider("Attendance (%)", 0.0, 100.0, float(st.session_state.sim_vals["att"]), 0.5)
                s_c1, s_c2 = st.columns(2)
                with s_c1:
                    s_i1 = st.slider("Internal Test 1 (out of 28)", 0.0, 28.0, float(st.session_state.sim_vals["i1"]), 0.5)
                    s_asn = st.slider("Assignment Score (out of 10)", 0.0, 10.0, float(st.session_state.sim_vals["asn"]), 0.5)
                    s_prev = st.slider("Previous Semester Performance (%)", 0.0, 100.0, float(st.session_state.sim_vals.get("prev_perf", 52.0)), 0.5)
                with s_c2:
                    s_i2 = st.slider("Internal Test 2 (out of 42)", 0.0, 42.0, float(st.session_state.sim_vals["i2"]), 0.5)
                    s_prac = st.slider("Practical Marks (out of 50)", 0.0, 50.0, float(st.session_state.sim_vals["prac"]), 0.5)
                    s_bk = st.number_input("Previous Backlogs", 0, 20, int(st.session_state.sim_vals.get("prev_bk", 0)), 1)

                render_html(
                    f'<div class="info-strip">Pre-Exam Mode (Current Final Exam Excluded) &bull; Active Policy: At Risk (&lt;{thresholds["risk_att"]:g}% Att OR &lt;{thresholds["risk_score"]:g}% Score) &bull; Good (&ge;{thresholds["good_att"]:g}% Att AND &ge;{thresholds["good_score"]:g}% Score)</div>'
                )

                if st.button("Save prediction to history", type="primary", use_container_width=True):
                    if not s_sid.strip():
                        st.error("Student ID (anonymised) is required.")
                    else:
                        anon_id = database.anonymize_id(s_sid)
                        res = ml_engine.predict_single(
                            s_att, s_i1, s_i2, s_asn, s_prac,
                            exam_marks=None, college_id=college_id,
                            previous_performance=s_prev, previous_backlogs=s_bk,
                        )
                        database.insert_prediction(
                            anon_id,
                            s_att,
                            s_i1,
                            s_i2,
                            s_asn,
                            s_prac,
                            s_prev,
                            res["overall_score"],
                            res["predicted_final_marks"],
                            res["category"],
                            res["ml_category"],
                            res["confidence"],
                            res["main_reason"],
                            user["username"],
                            auth_ctx=auth_ctx,
                            model_id=res.get("model_id"),
                            probabilities=res.get("probabilities"),
                        )
                        st.success(f"Saved prediction for {anon_id} ({res['category']}).")

        res_live = ml_engine.predict_single(
            s_att, s_i1, s_i2, s_asn, s_prac,
            exam_marks=None, college_id=college_id,
            previous_performance=s_prev, previous_backlogs=s_bk,
        )
        with col_r:
            conf_text = (
                f"Calibrated Confidence: {res_live['confidence']}% &bull; "
                if res_live["has_trained_model"] and res_live.get("probabilities_calibrated")
                else ("ML Active (uncalibrated) &bull; " if res_live["has_trained_model"] else "")
            )
            probs = res_live.get("probabilities") or {}
            prob_strip = (
                " | ".join(f"{k}: {v}%" for k, v in probs.items())
                if probs
                else "No trained historical probabilities yet (using Policy Baseline)"
            )
            render_html(
                f"""
                <div class="white-card">
                    <div class="card-heading">Predicted category &bull; <span style="font-size:12px; color:#64748B; font-weight:500;">{res_live.get('model_version', '')}</span></div>
                    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-bottom:12px;">
                        {chip_html(res_live["category"])}
                        <span style="font-size:13px; color:#64748B; font-weight:500;">{conf_text}Est. Outcome: {res_live["predicted_final_marks"]}%</span>
                    </div>
                    <div style="font-size:12.5px; color:#475569; margin-bottom:6px;">
                        <strong>Class Probabilities:</strong> {prob_strip}
                    </div>
                    <div style="font-size:13px; color:#475569; margin-bottom:6px;">
                        Reason: {res_live["main_reason"]}
                    </div>
                    <div class="card-subtext">Estimates only; not guaranteed final exam outcomes. Predictions support academic guidance, not punishment.</div>
                </div>
                """
            )

            factors_html = ""
            for f in res_live["factors"]:
                shap_txt = f" (SHAP {'+' if f['shap_value'] >= 0 else ''}{f['shap_value']})" if res_live["has_trained_model"] else ""
                factors_html += f"""
                <div class="factor-row">
                    <div class="factor-header">
                        <span>{f['label']}</span>
                        <span class="factor-val">{f['value_display']}{shap_txt}</span>
                    </div>
                    <div class="factor-track">
                        <div class="factor-fill" style="width:{f['score_pct']}%; background-color:{f['color']};"></div>
                    </div>
                </div>
                """

            render_html(
                f"""
                <div class="white-card">
                    <div class="card-heading">Why this flag?</div>
                    {factors_html}
                    <div class="card-subtext">{"TreeExplainer SHAP contributions from Random Forest." if res_live["has_trained_model"] else "Factor levels shown; upload a dataset to activate trained SHAP attribution."}</div>
                </div>
                """
            )

            render_html(
                f"""
                <div class="white-card">
                    <div class="card-heading">Counterfactual recovery path</div>
                    <div style="font-size:14px; color:#1B2340; line-height:1.55;">{res_live["recovery_plan"]}</div>
                </div>
                """
            )

        render_html('<div class="footer-note">Student IDs are anonymised. Estimates only; the teacher makes the final decision.</div>')

    # -----------------------------------------------------
    # FACULTY MENTORING & INTERVENTIONS (Phase 7)
    # -----------------------------------------------------
    elif current_tab == "Mentoring & Interventions" and role == "faculty":
        mentoring_views.render_faculty_mentoring_portal(user, auth_ctx, thresholds)

    # -----------------------------------------------------
    # TAB 4: MENTORING & MARKS (College Admin Closed-Loop Tracker + Bulk Attendance + Marks Entry)
    # -----------------------------------------------------
    elif current_tab == "Mentoring & Marks":
        st.markdown(
            '<div class="page-title">Mentoring & Interventions</div>' if role == "faculty" else '<div class="page-title">Mentoring & class updates</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="page-subtitle">Track closed-loop mentoring plans, faculty support actions, and student progress outcomes.</div>'
            if role == "faculty"
            else '<div class="page-subtitle">Track closed-loop interventions, mark bulk attendance, and update assessment marks.</div>',
            unsafe_allow_html=True,
        )

        scope_user = None if role == "admin" else user["username"]
        my_ds = database.get_datasets(uploaded_by=scope_user, auth_ctx=auth_ctx)

        if my_ds.empty:
            st.info(
                "No datasets available yet. Upload an academic dataset under 'Data Management' first."
                if role == "faculty"
                else "No datasets available yet. Upload a class dataset under 'Upload Class Data' first."
            )
        else:
            ds_opts = {f"#{r['id']} — {r['class_name']} | {r['subject']} ({r['semester']})": int(r["id"]) for _, r in my_ds.iterrows()}
            sel_ds_label = st.selectbox("Active Class Dataset", list(ds_opts.keys()))
            active_ds_id = ds_opts[sel_ds_label]
            ds_students = database.get_students(dataset_id=active_ds_id, auth_ctx=auth_ctx).sort_values("student_id")

            if role == "faculty":
                b_c1, b_c2 = st.columns([3.2, 1.0])
                b_c1.info("Bulk Attendance and Assessment Marks updates are consolidated under Data Management -> Attendance Import / Enter Marks.")
                if b_c2.button("Go to Data Management", key="ment_go_dm", use_container_width=True):
                    st.session_state.active_tab = "Data Management"
                    st.rerun()
                mt1 = st.container()
                mt2 = None
                mt3 = None
            else:
                mt1, mt2, mt3 = st.tabs(["Closed-Loop Mentoring Tracker", "Bulk Attendance", "Marks Entry"])

            with mt1:
                m_l, m_r = st.columns(2, gap="large")
                with m_l:
                    with st.container(border=True):
                        render_html('<div class="card-heading">Log mentoring intervention</div>')
                        sid_int = st.selectbox("Select Student ID (anonymised)", ds_students["student_id"].tolist(), key="int_sid")
                        st_info = ds_students[ds_students["student_id"] == sid_int].iloc[0]
                        st.markdown(
                            f'<div class="info-strip">Current Standing: <strong>{st_info["category"]}</strong> ({st_info["overall_score"]}%) &bull; Suggested Target: {st_info["recovery_plan"]}</div>',
                            unsafe_allow_html=True,
                        )
                        action_txt = st.text_area("Mentor Action Plan", placeholder="e.g., Scheduled remedial session and attendance follow-up...")
                        if st.button("Create Intervention Plan", type="primary", use_container_width=True):
                            if not action_txt.strip():
                                st.error("Action plan cannot be empty.")
                            else:
                                database.add_intervention(
                                    active_ds_id,
                                    sid_int,
                                    st_info["subject"],
                                    user["full_name"],
                                    action_txt,
                                    float(st_info["overall_score"]),
                                    auth_ctx=auth_ctx,
                                )
                                st.success(f"Logged mentoring intervention for {sid_int}.")
                                st.rerun()

                with m_r:
                    with st.container(border=True):
                        render_html('<div class="card-heading">Intervention outcomes</div>')
                        int_df = database.get_interventions(faculty_name=None if role == "admin" else user["full_name"], auth_ctx=auth_ctx)
                        if int_df.empty:
                            st.markdown('<p class="card-subtext">No interventions logged yet.</p>', unsafe_allow_html=True)
                        else:
                            for _, ir in int_df.iterrows():
                                ic1, ic2 = st.columns([2.5, 1.3])
                                delta = round(float(ir["latest_overall"]) - float(ir["baseline_overall"]), 1)
                                ic1.markdown(
                                    f"**{ir['student_id']}** ({ir['subject']})<br/>"
                                    f"<span style='font-size:12.5px; color:#475569;'>{ir['action_plan']}</span><br/>"
                                    f"<span style='font-size:11.5px; color:#64748B;'>Baseline: {ir['baseline_overall']}% &rarr; Latest: {ir['latest_overall']}% ({'+' if delta > 0 else ''}{delta}%)</span>",
                                    unsafe_allow_html=True,
                                )
                                new_stat = ic2.selectbox(
                                    "Status",
                                    ["Pending", "In Progress", "Improved", "Escalated"],
                                    index=["Pending", "In Progress", "Improved", "Escalated"].index(ir["status"]) if ir["status"] in ["Pending", "In Progress", "Improved", "Escalated"] else 0,
                                    key=f"int_stat_{ir['id']}",
                                )
                                if new_stat != ir["status"]:
                                    database.update_intervention_status(int(ir["id"]), new_stat, auth_ctx=auth_ctx)
                                    st.rerun()
                                st.markdown("<hr style='margin: 8px 0; border-color: #F1F5F9;'/>", unsafe_allow_html=True)

            if mt2 is not None:
                with mt2:
                    with st.container(border=True):
                        att_c1, att_c2, att_c3 = st.columns([1.2, 1.2, 1.4])
                        att_date = att_c1.date_input("Session Date", value=date.today())
                        mark_all = att_c2.checkbox("Set all to Present", value=True)
                        att_search = att_c3.text_input("Filter Student ID (optional)", placeholder="Search e.g. S-4A", key="att_stu_search")

                        att_view = ds_students
                        if att_search.strip():
                            att_view = ds_students[ds_students["student_id"].str.contains(att_search.strip(), case=False, na=False)]

                        st.caption(f"Showing {len(att_view)} of {len(ds_students)} students in class.")
                        att_records = []
                        for _, row in att_view.iterrows():
                            ca, cb, cc, cd = st.columns([1.2, 1.1, 1.1, 1.4])
                            ca.markdown(f"**{row['student_id']}**")
                            cb.write(f"Att: {row['attendance']}%")
                            cc.markdown(chip_html(row["category"], small=True), unsafe_allow_html=True)
                            st_choice = cd.selectbox(
                                "Status",
                                ["Present", "Absent"],
                                index=0 if mark_all else 1,
                                key=f"att_{active_ds_id}_{row['student_id']}",
                                label_visibility="collapsed",
                            )
                            att_records.append((row["student_id"], st_choice))
                        if st.button("Submit Bulk Attendance", type="primary"):
                            cnt = database.record_bulk_attendance(
                                active_ds_id, str(att_date), att_records, user["full_name"], ml_engine.classify_student_record, auth_ctx=auth_ctx
                            )
                            st.success(f"Updated attendance for {cnt} students and recalculated risk categories.")
                            st.rerun()

            if mt3 is not None:
                with mt3:
                    with st.container(border=True):
                        sid_m = st.selectbox("Select Student ID", ds_students["student_id"].tolist(), key="m_sid")
                        crow = ds_students[ds_students["student_id"] == sid_m].iloc[0]
                        mc1, mc2 = st.columns(2)
                        with mc1:
                            u_i1 = st.number_input("Internal Test 1 (out of 28)", 0.0, 28.0, float(crow["internal_1"]), 0.5)
                            u_asn = st.number_input("Assignment Score (out of 10)", 0.0, 10.0, float(crow["assignment"]), 0.5)
                            u_exm = st.number_input("Exam Benchmark (out of 100)", 0.0, 100.0, float(crow["exam_marks"]), 0.5)
                        with mc2:
                            u_i2 = st.number_input("Internal Test 2 (out of 42)", 0.0, 42.0, float(crow["internal_2"]), 0.5)
                            u_prac = st.number_input("Practical Marks (out of 50)", 0.0, 50.0, float(crow["practical"]), 0.5)
                        if st.button("Save Marks & Recalculate", type="primary"):
                            upd = database.update_student_marks(
                                active_ds_id, sid_m, u_i1, u_i2, u_asn, u_prac, u_exm, user["full_name"], ml_engine.classify_student_record, auth_ctx=auth_ctx
                            )
                            if upd:
                                st.success(f"Updated {upd['student_id']}: {upd['category']} ({upd['overall_score']}%)")
                                st.rerun()

    # -----------------------------------------------------
    # TAB 5: ADMIN ML & THRESHOLDS CONFIGURATOR
    # -----------------------------------------------------
    elif current_tab == "ML & Thresholds":
        ml_training_views.render_ml_and_thresholds_tab(
            user=user,
            auth_ctx=auth_ctx,
            college_id=college_id,
            thresholds=thresholds,
            database=database,
            ml_engine=ml_engine,
        )

    # -----------------------------------------------------
    # TAB: COLLEGE & FACULTY (College Admin) & HISTORY (Faculty)
    # -----------------------------------------------------
    elif current_tab == "College & Faculty" and role == "admin":
        college_admin_views.render_college_and_faculty_tab(user, auth_ctx, database)

    # -----------------------------------------------------
    # FACULTY REPORTS & HISTORY (Phase 8 Combined Export Hub)
    # -----------------------------------------------------
    elif current_tab == "Reports & History" and role == "faculty":
        reports_views.render_faculty_reports_and_history(user, auth_ctx)

    elif current_tab == "History":
        st.markdown(
            '<div class="page-title">Reports & prediction history</div>'
            if role == "faculty"
            else '<div class="page-title">Prediction history</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="page-subtitle">SQLite audit log of evaluated predictions and authorized class exports. Estimates only; the teacher makes the final decision.</div>',
            unsafe_allow_html=True,
        )

        if role == "faculty":
            faculty_dashboard_views.render_reports_export_banner(auth_ctx, user)

        with st.container(border=True):
            render_html('<div class="card-heading">Prediction Audit Log</div>')
            cat_filter = st.selectbox("Filter by category", ["All", "Good", "Average", "At Risk"])
            created_filter = None if role == "admin" else user["username"]
            hist_df = database.get_predictions(category=cat_filter, created_by=created_filter, auth_ctx=auth_ctx)

            if hist_df.empty:
                st.markdown('<p class="card-subtext">No predictions recorded in SQLite yet.</p>', unsafe_allow_html=True)
            else:
                rows_html = ""
                for _, r in hist_df.iterrows():
                    rows_html += f"""
                    <tr>
                        <td style="font-size:12px; color:#64748B;">{r['created_at']}</td>
                        <td style="font-weight:600;">{r['student_id']}</td>
                        <td>{r['attendance']}%</td>
                        <td>{int(r['internal_1'] + r['internal_2'])} / 70</td>
                        <td>{r['assignment']} / 10</td>
                        <td>{r['practical']} / 50</td>
                        <td>{r['overall_score']}%</td>
                        <td>{chip_html(r['category'], small=True)}</td>
                        <td style="color:#475569;">{r['main_reason']}</td>
                    </tr>
                    """
                render_html(
                    f"""
                    <div style="overflow-x:auto;">
                    <table class="custom-table">
                        <thead>
                            <tr><th>Timestamp</th><th>Student ID</th><th>Attendance</th><th>Internals</th><th>Assn</th><th>Practical</th><th>Overall</th><th>Category</th><th>Main reason</th></tr>
                        </thead>
                        <tbody>{rows_html}</tbody>
                    </table>
                    </div>
                    """
                )
                st.markdown('<div style="height: 12px;"></div>', unsafe_allow_html=True)
                st.download_button(
                    "Export CSV",
                    data=hist_df.to_csv(index=False).encode("utf-8"),
                    file_name="prediction_history.csv",
                    mime="text/csv",
                )

        render_html('<div class="footer-note">Student IDs are anonymised. Estimates only; the teacher makes the final decision.</div>')

    _ws_stack.close()
    st.session_state._last_rendered_tab = current_tab
    if _dash_sk_slot is not None:
        _rem_sk = 0.25 - (time.perf_counter() - _sk_t0)
        if _rem_sk > 0:
            time.sleep(_rem_sk)
        _dash_sk_slot.empty()
