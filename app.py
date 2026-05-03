"""
=============================================================================
 IoT Gas Sensor – Real-Time Danger Detection Dashboard
=============================================================================
 Features:
   Tab 1 – Firebase Live Monitor : fetch live ESP32 readings → ML prediction
   Tab 2 – Manual Prediction     : type any values → instant prediction
   Tab 3 – Dual Sample Test      : compare two preset scenarios side-by-side
=============================================================================
"""

import os, sys, time, json
import numpy as np
import pandas as pd
import joblib
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

# ── page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Gas Sensor Danger Detection",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.main { background: #0d1117; }

/* metric cards */
.metric-card {
    background: linear-gradient(135deg, #161b22 0%, #1c2333 100%);
    border: 1px solid #30363d;
    border-radius: 16px;
    padding: 20px 24px;
    margin-bottom: 12px;
    text-align: center;
    box-shadow: 0 4px 24px rgba(0,0,0,0.4);
}
.metric-label { color: #8b949e; font-size: 13px; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase; margin-bottom: 6px; }
.metric-value { color: #e6edf3; font-size: 2rem; font-weight: 800; }
.metric-unit  { color: #8b949e; font-size: 12px; }

/* alert banners */
.alert-danger {
    background: linear-gradient(135deg, #3d1a1a 0%, #2d1515 100%);
    border: 2px solid #ff4f6d;
    border-radius: 16px;
    padding: 28px;
    text-align: center;
    animation: pulse-red 1.5s infinite;
    box-shadow: 0 0 30px rgba(255,79,109,0.3);
}
.alert-safe {
    background: linear-gradient(135deg, #0d2e23 0%, #0a1f1a 100%);
    border: 2px solid #00c8a0;
    border-radius: 16px;
    padding: 28px;
    text-align: center;
    box-shadow: 0 0 20px rgba(0,200,160,0.2);
}
.alert-title { font-size: 2.2rem; font-weight: 800; margin-bottom: 8px; }
.alert-sub   { font-size: 1rem; font-weight: 400; opacity: 0.8; }

@keyframes pulse-red {
    0%,100% { box-shadow: 0 0 30px rgba(255,79,109,0.3); }
    50%      { box-shadow: 0 0 50px rgba(255,79,109,0.6); }
}

/* section headers */
.section-header {
    background: linear-gradient(90deg, #7c6fff22, transparent);
    border-left: 4px solid #7c6fff;
    border-radius: 0 8px 8px 0;
    padding: 10px 16px;
    margin: 20px 0 16px 0;
    color: #e6edf3;
    font-size: 1.1rem;
    font-weight: 700;
}

/* sidebar */
section[data-testid="stSidebar"] {
    background: #161b22 !important;
    border-right: 1px solid #30363d;
}

/* tabs */
.stTabs [data-baseweb="tab-list"] {
    background: #161b22;
    border-radius: 12px;
    padding: 4px;
    gap: 4px;
}
.stTabs [data-baseweb="tab"] {
    background: transparent;
    border-radius: 8px;
    color: #8b949e;
    font-weight: 600;
    padding: 10px 20px;
}
.stTabs [aria-selected="true"] {
    background: #7c6fff !important;
    color: white !important;
}

/* status pill */
.pill-safe   { display:inline-block; background:#00c8a022; color:#00c8a0; border:1px solid #00c8a0; border-radius:999px; padding:3px 14px; font-size:12px; font-weight:700; }
.pill-danger { display:inline-block; background:#ff4f6d22; color:#ff4f6d; border:1px solid #ff4f6d; border-radius:999px; padding:3px 14px; font-size:12px; font-weight:700; }

/* prediction sample boxes */
.sample-box {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 12px;
    padding: 18px;
    margin-bottom: 10px;
}

/* gauge label */
.gauge-label { text-align:center; color:#8b949e; font-size:13px; margin-top:-10px; }
</style>
""", unsafe_allow_html=True)

# ===========================================================================
# HELPERS
# ===========================================================================

MODEL_PATH  = os.path.join(os.path.dirname(__file__), "output", "best_model.pkl")
SCALER_PATH = os.path.join(os.path.dirname(__file__), "output", "scaler.pkl")

MQ1_T = 350
MQ2_T = 400
MQ3_T = 300

FEATURE_COLS = [
    "mq1_adc", "mq2_adc", "mq3_adc",
    "pulse", "flame", "max_sensor", "mean_sensor", "sensors_over_thresh"
]


@st.cache_resource(show_spinner="Loading ML model …")
def load_model():
    model  = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler


def derive_features(mq1, mq2, mq3, pulse, flame):
    max_s   = max(mq1, mq2, mq3)
    mean_s  = int((mq1 + mq2 + mq3) / 3)
    over_t  = int(mq1 > MQ1_T) + int(mq2 > MQ2_T) + int(mq3 > MQ3_T)
    return max_s, mean_s, over_t


def predict(model, scaler, mq1, mq2, mq3, pulse, flame):
    max_s, mean_s, over_t = derive_features(mq1, mq2, mq3, pulse, flame)
    X = np.array([[mq1, mq2, mq3, pulse, flame, max_s, mean_s, over_t]])
    X_sc = scaler.transform(X)
    label = int(model.predict(X_sc)[0])
    prob  = float(model.predict_proba(X_sc)[0][1])
    return label, prob


def result_banner(label, prob):
    if label == 1:
        st.markdown(f"""
        <div class="alert-danger">
            <div class="alert-title" style="color:#ff4f6d;">⚠️ DANGER DETECTED</div>
            <div class="alert-sub" style="color:#ffb3c0;">
                Abnormal gas / smoke / heat levels identified<br>
                Confidence: <b>{prob:.1%}</b> — Buzzer should be <b>ACTIVE</b>
            </div>
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="alert-safe">
            <div class="alert-title" style="color:#00c8a0;">✅ ENVIRONMENT SAFE</div>
            <div class="alert-sub" style="color:#99f0de;">
                All sensor readings within normal thresholds<br>
                Confidence: <b>{1-prob:.1%}</b> — No alert necessary
            </div>
        </div>""", unsafe_allow_html=True)


def sensor_gauge(title, value, threshold, max_val=4095):
    pct = min(value / max_val, 1.0)
    color = "#ff4f6d" if value > threshold else "#00c8a0"
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        title={"text": title, "font": {"color": "#e6edf3", "size": 14}},
        number={"font": {"color": "#e6edf3", "size": 22}},
        gauge={
            "axis": {"range": [0, max_val], "tickcolor": "#8b949e",
                     "tickfont": {"color": "#8b949e", "size": 10}},
            "bar":  {"color": color},
            "bgcolor": "#161b22",
            "bordercolor": "#30363d",
            "steps": [
                {"range": [0, threshold],    "color": "#0d2e23"},
                {"range": [threshold, max_val], "color": "#3d1a1a"},
            ],
            "threshold": {
                "line": {"color": "#ffd700", "width": 3},
                "thickness": 0.8,
                "value": threshold,
            },
        },
    ))
    fig.update_layout(
        height=200, margin=dict(l=10, r=10, t=40, b=10),
        paper_bgcolor="#0d1117", font={"color": "#e6edf3"}
    )
    return fig


def prob_bar(prob):
    fig = go.Figure(go.Bar(
        x=[prob, 1 - prob],
        y=["Danger", "Safe"],
        orientation="h",
        marker_color=["#ff4f6d", "#00c8a0"],
        text=[f"{prob:.1%}", f"{1-prob:.1%}"],
        textposition="inside",
        insidetextanchor="middle",
        textfont={"color": "white", "size": 13, "family": "Inter"},
    ))
    fig.update_layout(
        height=90, margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis={"range": [0, 1], "showgrid": False, "visible": False},
        yaxis={"showgrid": False, "tickfont": {"color": "#e6edf3", "size": 12}},
        showlegend=False, bargap=0.3,
    )
    return fig


# ===========================================================================
# SIDEBAR – Firebase credentials
# ===========================================================================

# ── Hardcoded Firebase credentials ─────────────────────────────────────────
API_KEY      = "AIzaSyBJNfaVqc6gzc8WpC4nKZOg9g9IGz3aG5Q"
DATABASE_URL = "https://fire-ctrl-default-rtdb.asia-southeast1.firebasedatabase.app/"
DB_PATH      = "/sensors"

with st.sidebar:
    st.markdown("## 🔥 Firebase Config")
    st.markdown("---")

    api_key      = API_KEY
    db_url       = DATABASE_URL
    db_path      = DB_PATH

    st.markdown(f"""
    <div style='background:#161b22;border:1px solid #30363d;border-radius:10px;padding:12px;font-size:12px;color:#8b949e;'>
        <b style='color:#e6edf3;'>🔗 Connected Database</b><br><br>
        <span style='color:#00c8a0;'>●</span> <b>Path:</b> {db_path}<br>
        <span style='color:#7c6fff;'>●</span> <b>Region:</b> asia-southeast1
    </div>
    """, unsafe_allow_html=True)
    st.markdown("")

    refresh_rate = st.slider("Auto-refresh (seconds)", 2, 30, 5)

    st.markdown("---")
    st.markdown("### 📊 Thresholds")
    t1 = st.number_input("MQ1 Threshold (ADC)", value=MQ1_T, min_value=1, max_value=4095)
    t2 = st.number_input("MQ2 Threshold (ADC)", value=MQ2_T, min_value=1, max_value=4095)
    t3 = st.number_input("MQ3 Threshold (ADC)", value=MQ3_T, min_value=1, max_value=4095)
    MQ1_T = t1; MQ2_T = t2; MQ3_T = t3

    st.markdown("---")
    st.markdown("""
    <div style='color:#8b949e; font-size:12px;'>
    <b>Sensor Map</b><br>
    MQ1 (pin 34) → LPG / Gas<br>
    MQ2 (pin 35) → Smoke<br>
    MQ3 (pin 32) → Alcohol / Heat<br>
    </div>
    """, unsafe_allow_html=True)

# ===========================================================================
# HEADER
# ===========================================================================

st.markdown("""
<div style='text-align:center; padding: 20px 0 10px 0;'>
    <span style='font-size:3rem;'>🔥</span>
    <h1 style='color:#e6edf3; font-size:2.2rem; font-weight:800; margin:6px 0 4px 0;'>
        Gas Sensor Danger Detection
    </h1>
    <p style='color:#8b949e; font-size:1rem; margin:0;'>
        Real-time IoT monitoring · MQ1 / MQ2 / MQ3 · ESP32 + Firebase + ML
    </p>
</div>
""", unsafe_allow_html=True)

# Load model
try:
    model, scaler = load_model()
    st.markdown("<p style='text-align:center;'><span class='pill-safe'>✓ Model Loaded</span></p>",
                unsafe_allow_html=True)
except Exception as e:
    st.error(f"❌ Could not load model: {e}\n\nMake sure `output/best_model.pkl` exists.")
    st.stop()

st.markdown("<br>", unsafe_allow_html=True)

# ===========================================================================
# TABS
# ===========================================================================

tab1, tab2, tab3 = st.tabs([
    "🔴  Firebase Live Monitor",
    "✏️  Manual Prediction",
    "🧪  Dual Sample Test",
])

# ───────────────────────────────────────────────────────────────────────────
# TAB 1 – Firebase Live Monitor
# ───────────────────────────────────────────────────────────────────────────
with tab1:
    st.markdown('<div class="section-header">🔴 Live Firebase Sensor Feed</div>',
                unsafe_allow_html=True)

    # Try to import pyrebase
    try:
        import pyrebase
        firebase_available = True
    except ImportError:
        firebase_available = False

    if not firebase_available:
        st.warning("⚠️ `pyrebase4` not installed. Install it with: `pip install pyrebase4`")
        st.markdown("**Showing simulated live data instead:**")
        use_sim = True
    else:
        use_sim = False

    # Connection status row
    col_status, col_refresh = st.columns([3, 1])
    with col_status:
        if use_sim:
            st.markdown("<span class='pill-danger'>⚡ SIMULATION MODE</span>",
                        unsafe_allow_html=True)
        else:
            st.markdown("<span class='pill-safe'>🔗 Firebase Connected</span>",
                        unsafe_allow_html=True)
    with col_refresh:
        auto_refresh = st.toggle("Auto-refresh", value=False)

    st.markdown("---")

    # Placeholder containers
    ph_banner  = st.empty()
    ph_gauges  = st.empty()
    ph_metrics = st.empty()
    ph_hist    = st.empty()
    ph_time    = st.empty()

    # History buffer stored in session state
    if "history" not in st.session_state:
        st.session_state.history = []

    def fetch_firebase():
        """Fetch one reading from Firebase RTDB."""
        if use_sim:
            # simulate a realistic reading
            danger_sim = np.random.random() > 0.55
            if danger_sim:
                mq1 = int(np.random.uniform(360, 900))
                mq2 = int(np.random.uniform(420, 1000))
                mq3 = int(np.random.uniform(310, 700))
                pulse_v = np.random.randint(1, 50)
                flame_v = int(np.random.random() > 0.4)
            else:
                mq1 = int(np.random.normal(220, 40))
                mq2 = int(np.random.normal(260, 50))
                mq3 = int(np.random.normal(190, 35))
                pulse_v = 0
                flame_v = 0
            return {
                "mq1": max(0, mq1), "mq2": max(0, mq2), "mq3": max(0, mq3),
                "pulse": pulse_v, "flame": flame_v,
                "danger": danger_sim,
                "timestamp": int(time.time() * 1000),
                "randomNoise": np.random.randint(0, 9999),
            }
        else:
            try:
                cfg = {
                    "apiKey": api_key,
                    "authDomain": "fire-ctrl-default-rtdb.firebaseapp.com",
                    "databaseURL": db_url,
                    "storageBucket": "",
                }
                fb   = pyrebase.initialize_app(cfg)
                db   = fb.database()
                data = db.child(db_path.strip("/")).get().val()
                if data is None:
                    st.warning("No data at path: " + db_path)
                    return None
                # Map Firebase /sensors fields:
                # mq2_lpg → mq1 (LPG proxy)
                # mq3_alcohol → mq2 (Alcohol proxy)
                # mq7_co → mq3 (CO proxy)
                mq2_lpg     = int(data.get("mq2_lpg",    0))
                mq3_alcohol = int(data.get("mq3_alcohol",0))
                mq7_co      = int(data.get("mq7_co",     0))
                flame_v     = int(data.get("flame",      0))
                buzzer_v    = int(data.get("buzzer",     0))
                return {
                    "mq1":         mq2_lpg,
                    "mq2":         mq3_alcohol,
                    "mq3":         mq7_co,
                    "pulse":       buzzer_v,
                    "flame":       flame_v,
                    "danger":      bool(buzzer_v or flame_v),
                    "timestamp":   0,
                    "randomNoise": 0,
                    # raw labels for display
                    "mq2_lpg":     mq2_lpg,
                    "mq3_alcohol": mq3_alcohol,
                    "mq7_co":      mq7_co,
                    "buzzer":      buzzer_v,
                }
            except Exception as ex:
                st.error(f"Firebase error: {ex}")
                return None

    def render_live(data):
        mq1 = data["mq1"]; mq2 = data["mq2"]; mq3 = data["mq3"]
        pulse_v = data["pulse"]; flame_v = data.get("flame", 0)

        label, prob = predict(model, scaler, mq1, mq2, mq3, pulse_v, flame_v)
        ts_str = datetime.now().strftime("%H:%M:%S")

        # Banner
        with ph_banner.container():
            result_banner(label, prob)

        # Gauges
        with ph_gauges.container():
            g1, g2, g3 = st.columns(3)
            with g1:
                st.plotly_chart(sensor_gauge("MQ1 — LPG / Gas", mq1, MQ1_T),
                                use_container_width=True, key="g1")
                st.markdown(f"<p class='gauge-label'>Threshold: {MQ1_T} ADC</p>",
                            unsafe_allow_html=True)
            with g2:
                st.plotly_chart(sensor_gauge("MQ2 — Smoke", mq2, MQ2_T),
                                use_container_width=True, key="g2")
                st.markdown(f"<p class='gauge-label'>Threshold: {MQ2_T} ADC</p>",
                            unsafe_allow_html=True)
            with g3:
                st.plotly_chart(sensor_gauge("MQ3 — Alcohol / Heat", mq3, MQ3_T),
                                use_container_width=True, key="g3")
                st.markdown(f"<p class='gauge-label'>Threshold: {MQ3_T} ADC</p>",
                            unsafe_allow_html=True)

        # Metrics row
        with ph_metrics.container():
            m1, m2, m3, m4, m5 = st.columns(5)
            for col, val, lbl, unit in [
                (m1, mq1,   "MQ1 ADC",   "counts"),
                (m2, mq2,   "MQ2 ADC",   "counts"),
                (m3, mq3,   "MQ3 ADC",   "counts"),
                (m4, pulse_v,"Pulse",    "triggers"),
                (m5, f"{prob:.1%}", "P(Danger)", ""),
            ]:
                col.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">{lbl}</div>
                    <div class="metric-value">{val}</div>
                    <div class="metric-unit">{unit}</div>
                </div>""", unsafe_allow_html=True)

        # Probability bar
        with ph_time.container():
            pb1, pb2 = st.columns([2, 1])
            with pb1:
                st.markdown("**Prediction Confidence**")
                st.plotly_chart(prob_bar(prob), use_container_width=True, key="pbar")
            with pb2:
                st.markdown("**Raw Firebase Values**")
                st.json({
                    "mq2_lpg":      data.get("mq2_lpg",     mq1),
                    "mq3_alcohol":  data.get("mq3_alcohol",  mq2),
                    "mq7_co":       data.get("mq7_co",       mq3),
                    "flame":        pulse_v,
                    "buzzer":       data.get("buzzer",       0),
                    "firebase_danger": data.get("danger"),
                    "ml_prediction": "DANGER" if label else "SAFE",
                    "ml_confidence": f"{prob:.2%}",
                    "fetched_at": ts_str,
                })

        # Rolling history chart
        st.session_state.history.append({
            "time": ts_str, "mq1": mq1, "mq2": mq2, "mq3": mq3,
            "prob": prob, "label": label
        })
        if len(st.session_state.history) > 40:
            st.session_state.history = st.session_state.history[-40:]

        if len(st.session_state.history) > 1:
            hist_df = pd.DataFrame(st.session_state.history)
            with ph_hist.container():
                st.markdown("**📈 Sensor History (last 40 readings)**")
                fig = go.Figure()
                for col, color, label_name, fill_color in [
                    ("mq1", "#7c6fff", "MQ1 LPG",     "rgba(124,111,255,0.05)"),
                    ("mq2", "#00c8a0", "MQ2 Smoke",   "rgba(0,200,160,0.05)"),
                    ("mq3", "#ff4f6d", "MQ3 Alcohol", "rgba(255,79,109,0.05)"),
                ]:
                    fig.add_trace(go.Scatter(
                        x=hist_df["time"], y=hist_df[col],
                        name=label_name, line=dict(color=color, width=2),
                        fill="tozeroy", fillcolor=fill_color,
                    ))
                # danger regions
                for i, row in hist_df.iterrows():
                    if row["label"] == 1:
                        fig.add_vrect(
                            x0=row["time"], x1=row["time"],
                            fillcolor="#ff4f6d", opacity=0.1, line_width=0
                        )
                fig.add_hline(y=MQ1_T, line_dash="dot", line_color="#ffd700",
                              annotation_text="MQ1 Thresh", annotation_font_color="#ffd700")
                fig.add_hline(y=MQ2_T, line_dash="dot", line_color="#ffd700",
                              annotation_text="MQ2 Thresh", annotation_font_color="#ffd700")
                fig.update_layout(
                    height=280, paper_bgcolor="#0d1117", plot_bgcolor="#161b22",
                    font={"color": "#e6edf3"}, legend={"font": {"color": "#e6edf3"}},
                    xaxis={"showgrid": False, "tickfont": {"color": "#8b949e"}},
                    yaxis={"gridcolor": "#30363d", "tickfont": {"color": "#8b949e"}},
                    margin=dict(l=0, r=0, t=10, b=0),
                )
                st.plotly_chart(fig, use_container_width=True, key="hist")

    # Fetch once on load
    fetch_btn = st.button("🔄 Fetch Now", type="primary", use_container_width=False)

    if fetch_btn or auto_refresh:
        data = fetch_firebase()
        if data:
            render_live(data)
        if auto_refresh:
            time.sleep(refresh_rate)
            st.rerun()
    else:
        # Show placeholder state
        st.info("👆 Click **Fetch Now** to pull the latest readings from Firebase, or enable **Auto-refresh**.")
        st.markdown("""
        <div style='opacity:0.5; text-align:center; padding:40px;'>
            <span style='font-size:3rem;'>📡</span>
            <p style='color:#8b949e;'>Waiting for Firebase data…</p>
        </div>
        """, unsafe_allow_html=True)


# ───────────────────────────────────────────────────────────────────────────
# TAB 2 – Manual Prediction
# ───────────────────────────────────────────────────────────────────────────
with tab2:
    st.markdown('<div class="section-header">✏️ Manual Sensor Value Prediction</div>',
                unsafe_allow_html=True)
    st.markdown("Enter raw ADC values (0–4095) from your ESP32 sensors and get an instant ML prediction.")

    # Quick-fill buttons
    st.markdown("**⚡ Quick Fill:**")
    qc1, qc2, qc3 = st.columns(3)
    fill_safe    = qc1.button("✅ Fill Safe Values",   use_container_width=True)
    fill_danger  = qc2.button("⚠️ Fill Danger Values", use_container_width=True)
    fill_borderline = qc3.button("🟡 Fill Borderline",  use_container_width=True)

    # Defaults
    defaults = {"mq1": 220, "mq2": 260, "mq3": 185, "pulse": 0, "flame": 0}

    if fill_safe:
        defaults = {"mq1": 215, "mq2": 255, "mq3": 182, "pulse": 0, "flame": 0}
    elif fill_danger:
        defaults = {"mq1": 750, "mq2": 920, "mq3": 480, "pulse": 12, "flame": 1}
    elif fill_borderline:
        defaults = {"mq1": 355, "mq2": 398, "mq3": 295, "pulse": 1, "flame": 0}

    st.markdown("---")

    # Form
    with st.form("manual_form"):
        fc1, fc2 = st.columns(2)
        with fc1:
            st.markdown("**📡 Sensor Readings (ADC Counts)**")
            mq1_man = st.number_input(
                "MQ1 — LPG / Combustible Gas (Pin 34)",
                min_value=0, max_value=4095,
                value=defaults["mq1"],
                help=f"Danger threshold: {MQ1_T} ADC"
            )
            mq2_man = st.number_input(
                "MQ2 — Smoke / Mixed Gas (Pin 35)",
                min_value=0, max_value=4095,
                value=defaults["mq2"],
                help=f"Danger threshold: {MQ2_T} ADC"
            )
            mq3_man = st.number_input(
                "MQ3 — Alcohol / Heat / VOC (Pin 32)",
                min_value=0, max_value=4095,
                value=defaults["mq3"],
                help=f"Danger threshold: {MQ3_T} ADC"
            )
        with fc2:
            st.markdown("**⚙️ Additional Channels**")
            pulse_man = st.number_input("Pulse Count (cumulative alarm triggers)",
                                         min_value=0, max_value=10000,
                                         value=defaults["pulse"])
            flame_man = st.selectbox("Flame Detected?",
                                      options=[0, 1],
                                      format_func=lambda x: "No Flame (0)" if x == 0 else "Flame Detected (1)",
                                      index=defaults["flame"])

            st.markdown("<br>", unsafe_allow_html=True)
            # Show live threshold status
            st.markdown("**🟡 Threshold Status**")
            for sensor, value, thresh, name in [
                (mq1_man, mq1_man, MQ1_T, "MQ1"),
                (mq2_man, mq2_man, MQ2_T, "MQ2"),
                (mq3_man, mq3_man, MQ3_T, "MQ3"),
            ]:
                badge = f"<span class='pill-danger'>OVER</span>" if value > thresh else f"<span class='pill-safe'>OK</span>"
                st.markdown(
                    f"<div style='display:flex;justify-content:space-between;align-items:center;"
                    f"padding:4px 0;color:#e6edf3;'>"
                    f"<span>{name}: <b>{value}</b> / {thresh}</span> {badge}</div>",
                    unsafe_allow_html=True
                )

        st.markdown("<br>", unsafe_allow_html=True)
        submit = st.form_submit_button("🔍 Predict Now", type="primary", use_container_width=True)

    if submit:
        label_man, prob_man = predict(model, scaler,
                                       mq1_man, mq2_man, mq3_man,
                                       pulse_man, flame_man)
        st.markdown("<br>", unsafe_allow_html=True)

        # Main result
        result_banner(label_man, prob_man)
        st.markdown("<br>", unsafe_allow_html=True)

        # Detail columns
        d1, d2, d3 = st.columns(3)
        with d1:
            st.markdown("**Prediction Label**")
            if label_man == 1:
                st.markdown("""
                <div style='background:#3d1a1a;border:2px solid #ff4f6d;border-radius:12px;
                     padding:16px;text-align:center;'>
                    <div style='font-size:2rem;'>⚠️</div>
                    <div style='color:#ff4f6d;font-size:1.4rem;font-weight:800;'>DANGER</div>
                    <div style='color:#8b949e;font-size:12px;margin-top:4px;'>Class 1</div>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown("""
                <div style='background:#0d2e23;border:2px solid #00c8a0;border-radius:12px;
                     padding:16px;text-align:center;'>
                    <div style='font-size:2rem;'>✅</div>
                    <div style='color:#00c8a0;font-size:1.4rem;font-weight:800;'>SAFE</div>
                    <div style='color:#8b949e;font-size:12px;margin-top:4px;'>Class 0</div>
                </div>""", unsafe_allow_html=True)
        with d2:
            st.markdown("**Danger Probability**")
            st.plotly_chart(prob_bar(prob_man), use_container_width=True, key="man_pbar")
            st.markdown(f"<p style='text-align:center;color:#e6edf3;font-size:1.1rem;font-weight:700;'>{prob_man:.2%}</p>",
                        unsafe_allow_html=True)
        with d3:
            st.markdown("**Derived Features (sent to model)**")
            max_s, mean_s, over_t = derive_features(mq1_man, mq2_man, mq3_man, pulse_man, flame_man)
            st.json({
                "max_sensor":          max_s,
                "mean_sensor":         mean_s,
                "sensors_over_thresh": over_t,
                "flame":               flame_man,
                "pulse":               pulse_man,
            })

        # Gauges
        st.markdown("---")
        st.markdown("**Sensor Gauges**")
        gg1, gg2, gg3 = st.columns(3)
        with gg1: st.plotly_chart(sensor_gauge("MQ1 LPG", mq1_man, MQ1_T),
                                   use_container_width=True, key="mg1")
        with gg2: st.plotly_chart(sensor_gauge("MQ2 Smoke", mq2_man, MQ2_T),
                                   use_container_width=True, key="mg2")
        with gg3: st.plotly_chart(sensor_gauge("MQ3 Alcohol", mq3_man, MQ3_T),
                                   use_container_width=True, key="mg3")


# ───────────────────────────────────────────────────────────────────────────
# TAB 3 – Dual Sample Test
# ───────────────────────────────────────────────────────────────────────────
with tab3:
    st.markdown('<div class="section-header">🧪 Dual Sample Comparison</div>',
                unsafe_allow_html=True)
    st.markdown("Compare two independent sensor readings side-by-side with instant ML predictions.")

    # ── Sample A ─────────────────────────────────────────
    PRESETS = {
        "Custom": None,
        "✅  Normal Idle":           {"mq1": 218, "mq2": 258, "mq3": 183, "pulse": 0, "flame": 0},
        "🟡  Borderline MQ1":        {"mq1": 365, "mq2": 310, "mq3": 210, "pulse": 0, "flame": 0},
        "🟡  Borderline MQ3":        {"mq1": 240, "mq2": 290, "mq3": 312, "pulse": 1, "flame": 0},
        "⚠️  LPG Leak":              {"mq1": 780, "mq2": 310, "mq3": 200, "pulse": 5, "flame": 0},
        "⚠️  Smoke Detected":        {"mq1": 290, "mq2": 870, "mq3": 220, "pulse": 8, "flame": 1},
        "⚠️  Alcohol/VOC Spike":     {"mq1": 245, "mq2": 275, "mq3": 640, "pulse": 3, "flame": 0},
        "🔴  Combined Leak+Smoke":   {"mq1": 680, "mq2": 750, "mq3": 250, "pulse": 14, "flame": 1},
        "🔴  Severe Fire (All Max)":  {"mq1": 3500, "mq2": 3800, "mq3": 2900, "pulse": 80, "flame": 1},
    }

    preset_names = list(PRESETS.keys())

    left_col, right_col = st.columns(2, gap="large")

    def sample_panel(col, key_prefix, default_preset_idx, panel_title):
        with col:
            st.markdown(f"### {panel_title}")
            preset_sel = st.selectbox("Preset Scenario", preset_names,
                                       index=default_preset_idx, key=f"{key_prefix}_preset")
            preset_vals = PRESETS[preset_sel]

            if preset_vals:
                sv_mq1 = preset_vals["mq1"]
                sv_mq2 = preset_vals["mq2"]
                sv_mq3 = preset_vals["mq3"]
                sv_pulse = preset_vals["pulse"]
                sv_flame = preset_vals["flame"]
            else:
                sv_mq1, sv_mq2, sv_mq3, sv_pulse, sv_flame = 220, 260, 185, 0, 0

            sv_mq1  = st.slider("MQ1 ADC (LPG)",     0, 4095, sv_mq1,  key=f"{key_prefix}_mq1")
            sv_mq2  = st.slider("MQ2 ADC (Smoke)",   0, 4095, sv_mq2,  key=f"{key_prefix}_mq2")
            sv_mq3  = st.slider("MQ3 ADC (Alcohol)", 0, 4095, sv_mq3,  key=f"{key_prefix}_mq3")
            sv_pulse = st.slider("Pulse Count",       0, 500,  sv_pulse, key=f"{key_prefix}_pulse")
            sv_flame = st.selectbox("Flame",
                                     [0, 1],
                                     format_func=lambda x: "No Flame" if x == 0 else "Flame Detected",
                                     index=sv_flame,
                                     key=f"{key_prefix}_flame")

            label, prob = predict(model, scaler, sv_mq1, sv_mq2, sv_mq3, sv_pulse, sv_flame)

            st.markdown("---")

            # Result card
            if label == 1:
                bg, border, tc, icon, name = "#3d1a1a", "#ff4f6d", "#ff4f6d", "⚠️", "DANGER"
            else:
                bg, border, tc, icon, name = "#0d2e23", "#00c8a0", "#00c8a0", "✅", "SAFE"

            st.markdown(f"""
            <div style='background:{bg};border:2px solid {border};border-radius:14px;
                        padding:20px;text-align:center;margin-bottom:12px;'>
                <div style='font-size:2.5rem;'>{icon}</div>
                <div style='color:{tc};font-size:1.8rem;font-weight:800;'>{name}</div>
                <div style='color:#8b949e;font-size:0.85rem;margin-top:4px;'>
                    Class {label} &nbsp;|&nbsp; Danger prob: <b>{prob:.1%}</b>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Mini gauge row
            gc1, gc2, gc3 = st.columns(3)
            with gc1: st.plotly_chart(sensor_gauge("MQ1", sv_mq1, MQ1_T),
                                       use_container_width=True, key=f"{key_prefix}_g1")
            with gc2: st.plotly_chart(sensor_gauge("MQ2", sv_mq2, MQ2_T),
                                       use_container_width=True, key=f"{key_prefix}_g2")
            with gc3: st.plotly_chart(sensor_gauge("MQ3", sv_mq3, MQ3_T),
                                       use_container_width=True, key=f"{key_prefix}_g3")

            # Probability bar
            st.plotly_chart(prob_bar(prob), use_container_width=True, key=f"{key_prefix}_pbar")

            # Feature detail
            max_s, mean_s, over_t = derive_features(sv_mq1, sv_mq2, sv_mq3, sv_pulse, sv_flame)
            with st.expander("🔬 Feature Detail"):
                st.json({
                    "mq1_adc": sv_mq1, "mq2_adc": sv_mq2, "mq3_adc": sv_mq3,
                    "pulse": sv_pulse, "flame": sv_flame,
                    "max_sensor": max_s, "mean_sensor": mean_s,
                    "sensors_over_thresh": over_t,
                    "⟶ prediction": name,
                    "⟶ confidence": f"{prob:.2%}",
                })
            return label, prob

    labelA, probA = sample_panel(left_col,  "A", 1, "🅰  Sample A")
    labelB, probB = sample_panel(right_col, "B", 7, "🅱  Sample B")

    # ── Comparison summary ─────────────────────────────────────────────────
    st.markdown("---")
    st.markdown('<div class="section-header">📊 Side-by-Side Comparison</div>',
                unsafe_allow_html=True)

    fig_cmp = go.Figure(data=[
        go.Bar(name="Sample A", x=["Danger Prob", "Safe Prob"],
               y=[probA, 1-probA], marker_color=["#ff4f6d", "#00c8a0"]),
        go.Bar(name="Sample B", x=["Danger Prob", "Safe Prob"],
               y=[probB, 1-probB], marker_color=["#ff9f43", "#7c6fff"]),
    ])
    fig_cmp.update_layout(
        barmode="group",
        paper_bgcolor="#0d1117", plot_bgcolor="#161b22",
        font={"color": "#e6edf3"}, height=260,
        legend={"font": {"color": "#e6edf3"}},
        yaxis={"gridcolor": "#30363d", "range": [0, 1],
               "tickformat": ".0%", "tickfont": {"color": "#8b949e"}},
        xaxis={"tickfont": {"color": "#e6edf3"}},
        margin=dict(l=0, r=0, t=10, b=0),
    )
    st.plotly_chart(fig_cmp, use_container_width=True)

    cs1, cs2 = st.columns(2)
    for c, lbl, prob, tag in [
        (cs1, labelA, probA, "Sample A"),
        (cs2, labelB, probB, "Sample B"),
    ]:
        with c:
            result_name = "⚠️ DANGER" if lbl == 1 else "✅ SAFE"
            color = "#ff4f6d" if lbl == 1 else "#00c8a0"
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">{tag} Result</div>
                <div class="metric-value" style="color:{color};">{result_name}</div>
                <div class="metric-unit">Danger confidence: {prob:.1%}</div>
            </div>""", unsafe_allow_html=True)

# ── Footer ───────────────────────────────────────────────────────────────────
st.markdown("""
<hr style='border:1px solid #30363d; margin-top:40px;'>
<p style='text-align:center; color:#8b949e; font-size:12px; padding-bottom:20px;'>
    IoT Gas Sensor Danger Detection · ESP32 + Firebase + Random Forest ML ·
    MQ1/MQ2/MQ3 · Built with Streamlit + Plotly
</p>
""", unsafe_allow_html=True)
