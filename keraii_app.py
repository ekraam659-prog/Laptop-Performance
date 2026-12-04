from pathlib import Path
import html
import importlib.machinery
import importlib.util
import sys

import pandas as pd
import streamlit as st

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier


APP_DIRECTORY = Path(__file__).resolve().parent
DATA_FILE = APP_DIRECTORY / "laptop_performance(1).csv"


def load_agent_class():
    """Load agent.py, with py.agent retained only for backward compatibility."""
    agent_path = APP_DIRECTORY / "agent_fixed.py"
    if not agent_path.exists():
        agent_path = APP_DIRECTORY / "agent.py"
    if not agent_path.exists():
        raise FileNotFoundError("لم أجد agent.py أو py.agent بجانب التطبيق.")
    loader = importlib.machinery.SourceFileLoader("laptop_performance_agent", str(agent_path))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    sys.modules[loader.name] = module
    loader.exec_module(module)
    return module.LaptopPerformanceAgent


try:
    LaptopPerformanceAgent = load_agent_class()
except Exception as error:
    st.error(f"Unable to load the project agent: {error}")
    st.stop()

FEATURES = [
    "CPU_Usage_Percentage",
    "RAM_Usage_Percentage",
    "Open_Browser_Tabs",
    "Running_Background_Apps",
    "Heavy_Software_Active",
    "Continuous_Operating_Hours",
    "Battery_Charging_Status",
    "Cooling_Pad_Used",
    "Room_Temperature_C",
]


@st.cache_resource
def train_models():
    """Load the project data and train the two classification models used by Diagnose."""
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            "Put laptop_performance(1).csv in the same folder as this app."
        )

    df = pd.read_csv(DATA_FILE).drop_duplicates().dropna().copy()

    X = df[FEATURES]
    y = df["System_Lag_Status"]

    decision_tree = ImbPipeline([
        ("smote", SMOTE(random_state=42)),
        ("model", DecisionTreeClassifier(max_depth=5, random_state=42)),
    ])

    naive_bayes = ImbPipeline([
        ("smote", SMOTE(random_state=42)),
        ("model", GaussianNB()),
    ])

    decision_tree.fit(X, y)
    naive_bayes.fit(X, y)

    return decision_tree, naive_bayes


def make_input_row(
    cpu_usage,
    ram_usage,
    browser_tabs,
    background_apps,
    heavy_software,
    operating_hours,
    battery_charging,
    cooling_pad,
    room_temperature,
):
    """Create one row whose columns match the trained model features."""
    return pd.DataFrame([{
        "CPU_Usage_Percentage": cpu_usage,
        "RAM_Usage_Percentage": ram_usage,
        "Open_Browser_Tabs": browser_tabs,
        "Running_Background_Apps": background_apps,
        "Heavy_Software_Active": heavy_software,
        "Continuous_Operating_Hours": operating_hours,
        "Battery_Charging_Status": battery_charging,
        "Cooling_Pad_Used": cooling_pad,
        "Room_Temperature_C": room_temperature,
    }])


# ==================================================================
# KERAII — IRIDESCENT ORACLE
# Palette:
#   Alice Blue      #E5EBF8   — canvas, soft surfaces
#   Icy Aqua        #BEFFEA   — success, highlights, dropdowns
#   Plum            #F4A4F5   — accent, tags
#   Soft Periwinkle #9881FF   — interactive accents, charts
#   Amethyst        #A94ACE   — primary, alert, deep accents
# ==================================================================
st.set_page_config(
    page_title="Keraii — Laptop Performance Oracle",
    page_icon="",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:ital,opsz,wght@0,9..144,300..900;1,9..144,300..900&family=Manrope:wght@300;400;500;600;700;800&display=swap');

    :root{
        --alice:#E5EBF8;
        --aqua:#BEFFEA;
        --plum:#F4A4F5;
        --peri:#9881FF;
        --amethyst:#A94ACE;
    }

    /* ---------- CANVAS ---------- */
    .stApp, [data-testid="stAppViewContainer"]{
        background:
            radial-gradient(900px 480px at 92% -6%, rgba(244,164,245,0.55) 0%, rgba(229,235,248,0) 60%),
            radial-gradient(760px 420px at -6% 28%, rgba(190,255,234,0.6) 0%, rgba(229,235,248,0) 55%),
            radial-gradient(720px 520px at 45% 108%, rgba(152,129,255,0.35) 0%, rgba(229,235,248,0) 60%),
            #E5EBF8;
        color: #A94ACE;
    }
    [data-testid="stHeader"]{ background: transparent; }
    [data-testid="stSidebar"]{ display:none; }
    .block-container{ max-width: 1200px; padding-top: 1rem; padding-bottom: 3rem; }

    html, body, [class*="css"], p, div, span, label, input, button{
        font-family:'Manrope', sans-serif;
    }

    /* ---------- HERO ---------- */
    .hero{
        text-align:center; padding: 2.4rem 1rem 1.2rem 1rem;
    }
    .hero h1{
        font-family:'Fraunces', serif; font-weight:600;
        font-size: clamp(2.5rem, 6vw, 4rem);
        line-height: .95; letter-spacing:-0.04em;
        margin:.4rem 0 0 0;
        background: linear-gradient(100deg, #A94ACE 10%, #9881FF 55%, #F4A4F5 95%);
        -webkit-background-clip:text; background-clip:text; color:transparent;
    }
    .hero .sub{
        margin: 0.6rem auto 0 auto; max-width: 46ch;
        color:#A94ACE; font-size:.85rem; font-weight:500; line-height:1.6;
        opacity:.8;
    }

    /* ---------- STAT CHIPS ---------- */
    .chips{ display:flex; flex-wrap:wrap; gap:.5rem; justify-content:center; margin: 1rem 0 1.6rem 0; }
    .chip{
        border:1.5px solid rgba(169,74,206,.28); border-radius:999px;
        padding:.35rem 1rem; font-size:.68rem; font-weight:700;
        letter-spacing:.08em; color:#A94ACE; background:rgba(255,255,255,.35);
    }
    .chip b{ font-family:'Fraunces',serif; font-weight:700; color:#9881FF; }
    .chip.aqua{ background:rgba(190,255,234,.65); border-color:rgba(190,255,234,.9); }
    .chip.plum{ background:rgba(244,164,245,.4); border-color:rgba(244,164,245,.7); }

    /* ---------- NAV ---------- */
    div[role="radiogroup"]{
        display:flex; justify-content:center; gap:.7rem !important;
        background:rgba(255,255,255,.55);
        border:1.5px solid rgba(169,74,206,.22);
        border-radius:999px; padding:.35rem;
        max-width:460px; margin:0 auto;
        box-shadow:0 8px 30px -14px rgba(169,74,206,.35);
    }
    div[role="radiogroup"] label{
        flex:1; display:flex; align-items:center; justify-content:center;
        padding:.6rem 1.6rem !important; margin:0 !important;
        border-radius:999px !important;
        background:transparent;
        cursor:pointer;
        transition: all .18s ease;
        border:none !important;
    }
    div[role="radiogroup"] label > div:first-child{ display:none !important; }
    div[role="radiogroup"] label p,
    div[role="radiogroup"] label span{
        display:block !important; visibility:visible !important;
        color:#A94ACE !important;
        font-size:.75rem !important; font-weight:800 !important;
        letter-spacing:.12em !important; text-transform:uppercase !important;
    }
    div[role="radiogroup"] label:hover{ background:rgba(152,129,255,.15); }
    div[role="radiogroup"] label:has(input:checked){
        background:#A94ACE !important;
        box-shadow:0 6px 18px -8px rgba(169,74,206,.7);
    }
    div[role="radiogroup"] label:has(input:checked) p,
    div[role="radiogroup"] label:has(input:checked) span{
        color:#E5EBF8 !important;
    }
    div[role="radiogroup"] input{ display:none !important; }

    /* ---------- SECTION HEADINGS ---------- */
    .sec{ text-align:center; margin: 2rem 0 1rem 0; }
    .sec .num{
        display:inline-block;
        font-size:.6rem; font-weight:800; letter-spacing:.3em; text-transform:uppercase;
        color:#E5EBF8; background:#9881FF; border-radius:999px;
        padding:.25rem .9rem;
    }
    .sec .title{
        font-family:'Fraunces', serif; font-size:1.8rem; font-weight:600;
        color:#A94ACE; letter-spacing:-.03em; line-height:1.1; margin-top:.6rem;
    }
    .sec .lede{ color:#A94ACE; opacity:.7; font-size:.85rem; margin:.4rem auto 0 auto; max-width:56ch; }

    /* ---------- CARDS ---------- */
    .card{
        background:rgba(255,255,255,.55);
        border:1.5px solid rgba(169,74,206,.2);
        border-radius:24px;
        padding:1.5rem 1.8rem;
        box-shadow:0 18px 45px -22px rgba(152,129,255,.45);
    }
    .card.alert{ border-color: rgba(244,164,245,.8); background:rgba(244,164,245,.16); }

    /* ---------- FORM CONTROLS ---------- */
    label, .stNumberInput label, .stSelectbox label{
        color:#A94ACE !important;
        font-size:.62rem !important; font-weight:800 !important;
        letter-spacing:.18em !important; text-transform:uppercase !important;
    }
    .stNumberInput input, .stTextInput input{
        background: rgba(255,255,255,.75) !important;
        color: #A94ACE !important; font-weight:700 !important;
        border:1.5px solid rgba(169,74,206,.3) !important;
        border-radius:12px !important;
    }
    .stNumberInput input:focus, .stTextInput input:focus{
        border-color:#9881FF !important;
        box-shadow:0 0 0 3px rgba(152,129,255,.25) !important;
    }
    [data-testid="stNumberInputContainer"]{ border:none !important; background:transparent !important; }
    [data-testid="stNumberInput"] button{
        background:rgba(190,255,234,.7) !important; color:#A94ACE !important;
        border:1.5px solid rgba(169,74,206,.25) !important; border-radius:10px !important;
    }

    /* ---------- DROPDOWNS ---------- */
    div[data-baseweb="select"] > div{
        background:#BEFFEA !important;
        border:1.5px solid rgba(169,74,206,.3) !important;
        border-radius:12px !important;
    }
    div[data-baseweb="select"] > div:hover{ border-color:#9881FF !important; }
    div[data-baseweb="select"] > div *{
        background:transparent !important;
        color:#A94ACE !important; font-weight:700 !important;
    }
    div[data-baseweb="select"] svg, div[data-baseweb="select"] svg *{
        color:#9881FF !important; fill:#9881FF !important;
    }
    ul[role="listbox"]{ background:#E5EBF8 !important; border-radius:12px !important; }
    ul[role="listbox"] li{ color:#A94ACE !important; background:#E5EBF8 !important; }
    li[role="option"]:hover, li[role="option"][aria-selected="true"]{
        background:#BEFFEA !important; color:#A94ACE !important;
    }

    /* ---------- BUTTONS ---------- */
    .stFormSubmitButton button, .stButton button{
        width:100%; border-radius:999px !important;
        background: linear-gradient(100deg, #A94ACE, #9881FF) !important;
        color:#E5EBF8 !important; border:none !important;
        font-weight:800; font-size:.72rem; letter-spacing:.14em; text-transform:uppercase;
        padding:.8rem 1.2rem;
        box-shadow:0 10px 24px -10px rgba(169,74,206,.6);
        transition: all .18s ease;
    }
    .stFormSubmitButton button:hover, .stButton button:hover{
        transform:translateY(-2px);
        box-shadow:0 14px 30px -10px rgba(152,129,255,.7);
    }

    /* ---------- VERDICT ---------- */
    .verdict{ text-align:center; padding:.2rem 0 .1rem 0; }
    .verdict .big{
        font-family:'Fraunces', serif;
        font-size:clamp(2rem,5vw,3.2rem);
        font-weight:700; line-height:1.1; letter-spacing:-.03em; color:#9881FF;
    }
    .verdict.alert .big{ color:#A94ACE; }
    .verdict .side{
        color:#A94ACE; opacity:.8; font-size:.85rem; line-height:1.7;
        max-width:52ch; margin:0.8rem auto 0 auto;
    }
    .tagline{ display:flex; gap:.5rem; flex-wrap:wrap; justify-content:center; margin-top:1rem; }
    .tag{
        border-radius:999px; padding:.35rem 1rem;
        font-size:.6rem; font-weight:800; letter-spacing:.12em; text-transform:uppercase;
        background:rgba(255,255,255,.65); border:1.5px solid rgba(169,74,206,.3); color:#A94ACE;
    }
    .tag.aqua{ background:#BEFFEA; border-color:#BEFFEA; }
    .tag.plum{ background:rgba(244,164,245,.5); border-color:rgba(244,164,245,.8); }

    /* ---------- METER ---------- */
    .meter{
        height:10px; border-radius:999px;
        background:rgba(169,74,206,.14);
        margin:1.2rem auto .2rem auto; max-width:420px; overflow:hidden;
    }
    .meter > div{
        height:10px; border-radius:999px;
        background: linear-gradient(90deg, #9881FF, #BEFFEA);
    }
    .meter.alert > div{ background: linear-gradient(90deg, #A94ACE, #F4A4F5); }

    /* ---------- METRICS ---------- */
    [data-testid="stMetric"]{
        background:rgba(255,255,255,.55);
        border:1.5px solid rgba(169,74,206,.2);
        border-radius:18px; padding:0.8rem 1rem;
    }
    [data-testid="stMetricLabel"]{
        color:#9881FF !important; font-size:.58rem !important; font-weight:800 !important;
        letter-spacing:.2em; text-transform:uppercase;
    }
    [data-testid="stMetricValue"]{
        color:#A94ACE !important;
        font-family:'Fraunces', serif !important; font-weight:700 !important;
    }

    /* ================================================================
       CHATBOT - SMART CHAT STYLE (like reference image)
       ================================================================ */
    
    /* Main chat container - clean, minimal */
    .chat-wrapper {
        max-width: 800px;
        margin: 0 auto;
        background: rgba(255,255,255,0.6);
        border-radius: 28px;
        border: 1.5px solid rgba(169,74,206,0.15);
        overflow: hidden;
        box-shadow: 0 20px 60px -20px rgba(152,129,255,0.3);
    }
    
    # /* Chat header - "Smart Chat" style */
    # .chat-header {
    #     padding: 1.2rem 1.8rem;
    #     background: rgba(255,255,255,0.5);
    #     border-bottom: 1.5px solid rgba(169,74,206,0.12);
    #     display: flex;
    #     align-items: center;
    #     gap: 0.8rem;
    # }
    # .chat-header .icon {
    #     width: 36px;
    #     height: 36px;
    #     border-radius: 50%;
    #     background: linear-gradient(135deg, #A94ACE, #9881FF);
    #     display: flex;
    #     align-items: center;
    #     justify-content: center;
    #     color: white;
    #     font-weight: 700;
    #     font-size: 16px;
    # }
    # .chat-header .title {
    #     font-family: 'Fraunces', serif;
    #     font-size: 1.2rem;
    #     font-weight: 600;
    #     color: #A94ACE;
    #     letter-spacing: -0.02em;
    # }
    # .chat-header .status {
    #     margin-left: auto;
    #     font-size: 0.65rem;
    #     font-weight: 700;
    #     color: #BEFFEA;
    #     background: #9881FF;
    #     padding: 0.25rem 0.8rem;
    #     border-radius: 999px;
    #     letter-spacing: 0.05em;
    # }
    
    /* Chat messages container */
    .chat-messages {
        padding: 1.2rem 1.8rem;
        max-height: 500px;
        overflow-y: auto;
        background: transparent;
    }
    
    /* Individual message rows - clean like reference */
    .msg-row {
        display: flex;
        gap: 0.8rem;
        margin-bottom: 1.2rem;
        animation: fadeIn 0.3s ease;
    }
    
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(8px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    .msg-row.user {
        flex-direction: row-reverse;
    }
    
    .msg-avatar {
        width: 32px;
        height: 32px;
        border-radius: 50%;
        flex-shrink: 0;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 14px;
        font-weight: 700;
    }
    
    .msg-avatar.assistant {
        background: linear-gradient(135deg, #9881FF, #A94ACE);
        color: white;
    }
    
    .msg-avatar.user {
        background: rgba(244,164,245,0.3);
        color: #A94ACE;
        border: 1.5px solid rgba(169,74,206,0.2);
    }
    
    .msg-content {
        max-width: 75%;
        padding: 0.6rem 1rem;
        border-radius: 16px;
        font-size: 0.9rem;
        line-height: 1.7;
        color: #A94ACE;
        background: rgba(255,255,255,0.6);
        border: 1px solid rgba(169,74,206,0.08);
    }
    
    .msg-row.user .msg-content {
        background: rgba(244,164,245,0.12);
        border-color: rgba(244,164,245,0.2);
        border-radius: 16px 16px 4px 16px;
    }
    
    .msg-row.assistant .msg-content {
        border-radius: 16px 16px 16px 4px;
        border-left: 3px solid #9881FF;
    }
    
    .msg-content .timestamp {
        font-size: 0.6rem;
        opacity: 0.5;
        margin-top: 0.3rem;
        display: block;
        letter-spacing: 0.05em;
    }
    
    /* Chat input - like reference image */
    .chat-input-area {
        padding: 0.8rem 1.8rem 1.2rem 1.8rem;
        border-top: 1.5px solid rgba(169,74,206,0.08);
        background: rgba(255,255,255,0.3);
    }
    
    .chat-input-wrapper {
        display: flex;
        gap: 0.6rem;
        align-items: center;
        background: rgba(255,255,255,0.7);
        border-radius: 16px;
        border: 1.5px solid rgba(169,74,206,0.15);
        padding: 0.2rem 0.2rem 0.2rem 1rem;
        transition: all 0.2s ease;
    }
    
    .chat-input-wrapper:focus-within {
        border-color: #9881FF;
        box-shadow: 0 0 0 3px rgba(152,129,255,0.15);
    }
    
    .chat-input-wrapper input {
        flex: 1;
        border: none;
        background: transparent;
        padding: 0.7rem 0;
        font-size: 0.9rem;
        color: #A94ACE;
        outline: none;
        font-family: 'Manrope', sans-serif;
        font-weight: 500;
    }
    
    .chat-input-wrapper input::placeholder {
        color: rgba(169,74,206,0.4);
        font-weight: 400;
    }
    
    .chat-input-wrapper button {
        background: linear-gradient(135deg, #A94ACE, #9881FF);
        border: none;
        color: white;
        padding: 0.6rem 1.4rem;
        border-radius: 12px;
        font-weight: 700;
        font-size: 0.75rem;
        letter-spacing: 0.05em;
        cursor: pointer;
        transition: all 0.2s ease;
        font-family: 'Manrope', sans-serif;
        white-space: nowrap;
    }
    
    .chat-input-wrapper button:hover {
        transform: scale(1.02);
        box-shadow: 0 4px 16px rgba(169,74,206,0.3);
    }
    
    /* Quick action buttons - like reference image chips */
    .quick-actions {
        display: flex;
        gap: 0.5rem;
        flex-wrap: wrap;
        margin-top: 0.8rem;
    }
    
    .quick-action-btn {
        background: rgba(255,255,255,0.5);
        border: 1.5px solid rgba(169,74,206,0.15);
        border-radius: 999px;
        padding: 0.35rem 1rem;
        font-size: 0.7rem;
        font-weight: 600;
        color: #A94ACE;
        cursor: pointer;
        transition: all 0.2s ease;
        font-family: 'Manrope', sans-serif;
    }
    
    .quick-action-btn:hover {
        background: rgba(152,129,255,0.12);
        border-color: #9881FF;
        transform: translateY(-1px);
    }

    /* ---------- MISC ---------- */
    [data-testid="stExpander"]{
        border:1.5px solid rgba(169,74,206,.22); border-radius:18px;
        background:rgba(255,255,255,.45);
    }
    [data-testid="stExpander"] summary, [data-testid="stExpander"] p{ color:#A94ACE !important; }
    .stAlert{
        border-radius:18px; background:rgba(190,255,234,.5);
        color:#A94ACE; border:1.5px solid rgba(190,255,234,.9);
    }
    .stAlert p{ color:#A94ACE !important; }
    [data-testid="stCaptionContainer"]{ color:#9881FF; font-size:.68rem; font-weight:600; }
    [data-testid="stDataFrame"]{ border:1.5px solid rgba(169,74,206,.2); border-radius:16px; }
    hr{ border-color: rgba(169,74,206,.18); }

    /* Scrollbar styling */
    .chat-messages::-webkit-scrollbar {
        width: 4px;
    }
    .chat-messages::-webkit-scrollbar-track {
        background: transparent;
    }
    .chat-messages::-webkit-scrollbar-thumb {
        background: rgba(152,129,255,0.3);
        border-radius: 999px;
    }
    .chat-messages::-webkit-scrollbar-thumb:hover {
        background: rgba(152,129,255,0.5);
    }

    .footer{
        margin-top:3rem; padding:1.2rem 0 0 0;
        border-top:1.5px dashed rgba(169,74,206,.25);
        display:flex; justify-content:space-between; flex-wrap:wrap; gap:1rem;
        font-size:.62rem; font-weight:700; letter-spacing:.18em;
        text-transform:uppercase; color:#9881FF;
    }
    .footer .brand{ font-family:'Fraunces',serif; font-size:.85rem; letter-spacing:.02em; text-transform:none; color:#A94ACE; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# MODELS
# ------------------------------------------------------------------
try:
    decision_tree, naive_bayes = train_models()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

try:
    dataset = pd.read_csv(DATA_FILE)
    record_count = f"{len(dataset):,}"
except Exception:
    record_count = "—"

# ------------------------------------------------------------------
# HERO
# ------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>Keraii</h1>
        <div class="sub">A gentle oracle for laptop performance — describe your session
        and Keraii reads the signals to tell you whether lag is on its way.</div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="chips">
        <span class="chip"><b>{record_count}</b> records</span>
        <span class="chip aqua"><b>{len(FEATURES)}</b> signals</span>
        <span class="chip"><b>5</b> algorithms</span>
        <span class="chip plum"><b>SMOTE</b> balanced</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# NAV
# ------------------------------------------------------------------
section = st.radio(
    "Navigation",
    ["Diagnose", "Chat"],
    horizontal=True,
    label_visibility="collapsed",
)

# ==================================================================
# SECTION — DIAGNOSE
# ==================================================================
if section == "Diagnose":
    st.markdown(
        """
        <div class="sec">
            <span class="num">Step one</span>
            <div class="title">Describe your session</div>
            <div class="lede">Nine signals, one reading. The defaults describe an average
            working session — adjust what feels true for your machine.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.form("diagnosis"):
        c1, c2, c3 = st.columns(3)
        with c1:
            cpu_full = st.number_input("CPU load %", 0.0, 100.0, 50.0, 0.5)
            ram_full = st.number_input("Memory load %", 0.0, 100.0, 50.0, 0.5)
            temp_full = st.number_input("Room temperature °C", 0.0, 50.0, 24.0, 0.5)
        with c2:
            tabs_full = st.number_input("Browser tabs", 0, 100, 10, 1)
            apps_full = st.number_input("Background apps", 0, 50, 5, 1)
            hours_full = st.number_input("Hours running", 0.0, 24.0, 4.0, 0.5)
        with c3:
            software_full = st.selectbox(
                "Heavy software", [0, 1],
                format_func=lambda v: "Active" if v else "Idle",
            )
            charging_full = st.selectbox(
                "Power", [0, 1],
                format_func=lambda v: "Charging" if v else "On battery",
            )
            cooling_full = st.selectbox(
                "Cooling pad", [0, 1],
                format_func=lambda v: "In use" if v else "None",
            )
        st.markdown("<div style='height:.9rem'></div>", unsafe_allow_html=True)
        b1, b2 = st.columns([2, 1])
        with b1:
            model_full = st.selectbox("Choose a model", ["Decision Tree", "Naive Bayes"])
        with b2:
            st.markdown("<div style='height:1.6rem'></div>", unsafe_allow_html=True)
            submitted = st.form_submit_button("Read my machine")

    st.markdown(
        """
        <div class="sec">
            <span class="num">Step two</span>
            <div class="title">The reading</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if submitted:
        row = make_input_row(
            cpu_full, ram_full, tabs_full, apps_full,
            software_full, hours_full, charging_full,
            cooling_full, temp_full,
        )
        estimator = decision_tree if model_full == "Decision Tree" else naive_bayes
        prediction = estimator.predict(row)[0]
        proba = estimator.predict_proba(row)[0]
        lag_probability = proba[list(estimator.classes_).index(1)]

        is_alert = prediction == 1
        headline = "Lag is on its way" if is_alert else "Running beautifully"
        note = (
            "This pattern matches sessions that slowed down. Close the heavy software, "
            "trim your tabs, and give the chassis a moment to breathe."
            if is_alert else
            "Nothing here resembles a struggling session. Your load, thermals and "
            "runtime all sit comfortably — carry on."
        )

        st.markdown(
            f"""
            <div class="card {'alert' if is_alert else ''}">
              <div class="verdict {'alert' if is_alert else ''}">
                <div class="big">{headline}</div>
                <div class="side">{note}
                  <div class="tagline">
                    <span class="tag plum">{model_full}</span>
                    <span class="tag aqua">Lag probability {lag_probability * 100:.1f}%</span>
                    <span class="tag">{'Needs care' if is_alert else 'All clear'}</span>
                  </div>
                </div>
              </div>
              <div class="meter {'alert' if is_alert else ''}">
                <div style="width:{lag_probability * 100:.1f}%"></div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("<div style='height:1.2rem'></div>", unsafe_allow_html=True)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Lag probability", f"{lag_probability * 100:.1f}%")
        m2.metric("Status", "Needs care" if is_alert else "All clear")
        m3.metric("Model", model_full)
        m4.metric("Signals read", len(FEATURES))

        with st.expander("The exact row Keraii read"):
            st.dataframe(row, use_container_width=True)
    else:
        st.markdown(
            """
            <div class="card">
              <div class="verdict">
                <div class="big">Waiting for you</div>
                <div class="side">Set the nine signals above and press <em>read my machine</em>.
                Your verdict, confidence and the exact feature row will bloom here.</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ==================================================================
# SECTION — CHAT (Smart Chat style)
# ==================================================================
else:
    # Initialize chat state
    if "project_agent" not in st.session_state:
        st.session_state.project_agent = LaptopPerformanceAgent(DATA_FILE)
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = [
            {"role": "assistant", "content": "Hi! I can analyze all five required algorithms: Apriori, Decision Tree, Naive Bayes, K-Means, and Simple Linear Regression. Try: Analyze the complete dataset."}
        ]
    if "last_agent_result" not in st.session_state:
        st.session_state.last_agent_result = None

    # Custom chat UI
    # st.markdown("""
    # <div class="chat-wrapper">
    #     <div class="chat-header">
    #         <div class="icon">K</div>
    #         <span class="title">Keraii Chat</span>
    #         <span class="status">Active</span>
    #     </div>
    #     <div class="chat-messages" id="chat-messages">
    # """, unsafe_allow_html=True)

    # Display messages
    for msg in st.session_state.chat_messages:
        role_class = "user" if msg["role"] == "user" else "assistant"
        avatar_text = "K" if msg["role"] == "assistant" else "U"
        
        # Format the content - handle markdown-like formatting
        content = html.escape(msg["content"])
        # Replace **text** with bold
        import re
        content = re.sub(r'\*\*(.*?)\*\*', r'<strong>\1</strong>', content)
        # Replace line breaks
        content = content.replace('\n', '<br>')
        
        st.markdown(f"""
        <div class="msg-row {role_class}">
            <div class="msg-avatar {role_class}">{avatar_text}</div>
            <div class="msg-content">
                {content}
                <span class="timestamp">Just now</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
        </div>
        <div class="chat-input-area">
    """, unsafe_allow_html=True)

    # Quick action buttons
    col_q1, col_q2, col_q3 = st.columns(3)
    quick_cmd = None
    with col_q1:
        if st.button("Analyze data", key="chat_analyze", use_container_width=True):
            quick_cmd = "Analyze the complete dataset"
    with col_q2:
        if st.button("Compare all 5 algorithms", key="chat_compare", use_container_width=True):
            quick_cmd = "Compare the models"
    with col_q3:
        if st.button("Write full report", key="chat_report", use_container_width=True):
            quick_cmd = "Generate a summary report"

    # Chat input - using a form to handle submission
    with st.form(key="chat_form", clear_on_submit=True):
        col_input, col_button = st.columns([5, 1])
        with col_input:
            user_input = st.text_input(
                "Message",
                placeholder="Type a message...",
                label_visibility="collapsed",
                key="chat_input"
            )
        with col_button:
            submit_button = st.form_submit_button("Send", use_container_width=True)
        
        # Handle submission
        if submit_button and user_input:
            command = user_input
        elif quick_cmd:
            command = quick_cmd
        else:
            command = None

    st.markdown("</div></div>", unsafe_allow_html=True)

    # Display the structured output saved by the previous agent response.
    # It remains available after st.rerun(), unlike local variables.
    saved_result = st.session_state.last_agent_result
    if saved_result and saved_result.get("ok"):
        if saved_result.get("metrics") is not None:
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            st.markdown("#### Model performance")
            metrics_df = saved_result["metrics"]
            # Format only percentage metrics that are actually numeric.
            pct_cols = [
                c for c in ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
                if c in metrics_df.columns and pd.api.types.is_numeric_dtype(metrics_df[c])
            ]
            formatters = {c: "{:.2%}" for c in pct_cols}
            styled_metrics = metrics_df.style.format(formatters, na_rep="—") if formatters else metrics_df.style
            st.dataframe(styled_metrics, use_container_width=True)
            if "Accuracy" in saved_result["metrics"].columns:
                st.bar_chart(saved_result["metrics"]["Accuracy"])
            st.markdown("</div>", unsafe_allow_html=True)
        if saved_result.get("class_distribution") is not None:
            with st.expander("Dataset class distribution"):
                st.dataframe(saved_result["class_distribution"], use_container_width=True)
        if saved_result.get("missing_values") is not None:
            with st.expander("Missing values"):
                st.dataframe(saved_result["missing_values"], use_container_width=True)
        for model_name, matrix in (saved_result.get("confusion_matrices") or {}).items():
            with st.expander(f"Confusion matrix - {model_name}"):
                st.dataframe(matrix, use_container_width=True)

        if saved_result.get("apriori_rules") is not None:
            with st.expander("Apriori — Association Rules"):
                st.dataframe(saved_result["apriori_rules"].style.format({
                    "Support": "{:.2%}", "Confidence": "{:.2%}", "Lift": "{:.3f}"
                }), use_container_width=True)

        if saved_result.get("kmeans") is not None:
            with st.expander("K-Means — Clustering Results"):
                km = saved_result["kmeans"]
                st.metric("Silhouette Score", f"{km['silhouette']:.3f}")
                st.write("Cluster counts")
                st.dataframe(km["cluster_counts"], use_container_width=True)
                st.write("Cluster centers")
                st.dataframe(km["cluster_centers"], use_container_width=True)

        if saved_result.get("linear_regression") is not None:
            with st.expander("Simple Linear Regression — Detailed Results"):
                lr = saved_result["linear_regression"]
                a, b, c, d = st.columns(4)
                a.metric("MAE", f"{lr['MAE']:.3f}")
                b.metric("MSE", f"{lr['MSE']:.3f}")
                c.metric("RMSE", f"{lr['RMSE']:.3f}")
                d.metric("R²", f"{lr['R2']:.3f}")
                st.dataframe(lr["coefficients"], use_container_width=True)

    # Process the command.
    if command:
        # Add user message
        st.session_state.chat_messages.append({"role": "user", "content": command})
        
        # Get response
        with st.spinner("Keraii is thinking..."):
            result = st.session_state.project_agent.run(command)
        
        # Format a concise response; keep full tables in last_agent_result.
        response = result.get("message", "Unable to complete the task.")
        
        # Add additional info to response
        if result.get("preprocess"):
            details = result["preprocess"]
            response += f"\n\nRecords: {details['before']} before · {details['after']} after · {details['removed']} removed"
        
        if result.get("metrics") is not None:
            metrics_df = result["metrics"]
            response += "\n\n**Five-Algorithm Analysis:**"
            for model_name, values in metrics_df.iterrows():
                if values.get("Type") == "Classification":
                    response += f"\n- {model_name}: Accuracy {values['Accuracy']:.2%}, Precision {values['Precision']:.2%}, Recall {values['Recall']:.2%}, F1 {values['F1-score']:.2%}"
                elif model_name == "Apriori":
                    response += f"\n- Apriori: {int(values.get('Rules', 0))} rules, max Lift {values.get('Primary Score', float('nan')):.3f}"
                elif model_name == "K-Means":
                    response += f"\n- K-Means: Silhouette {values.get('Silhouette', float('nan')):.3f}"
                elif model_name == "Simple Linear Regression":
                    response += f"\n- Simple Linear Regression: MAE {values.get('MAE', float('nan')):.3f}, RMSE {values.get('RMSE', float('nan')):.3f}, R² {values.get('R2', float('nan')):.3f}"
        
        if result.get("best"):
            response += f"\n\n**Best model:** {result['best']}"
        
        # Add assistant response
        st.session_state.chat_messages.append({"role": "assistant", "content": response})
        st.session_state.last_agent_result = result
        
        # Rerun to update the UI
        st.rerun()
