import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import requests
import json
from io import BytesIO

# ── Page Config ───────────────────────────────────────────────────
st.set_page_config(
    page_title="🌱 Fertilizer Prediction System",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #2e7d32;
        text-align: center;
        padding: 1rem 0;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #555;
        text-align: center;
        margin-bottom: 2rem;
    }
    .result-box {
        background: linear-gradient(135deg, #e8f5e9, #c8e6c9);
        border-left: 6px solid #2e7d32;
        border-radius: 10px;
        padding: 1.5rem;
        margin-top: 1rem;
    }
    .result-title { font-size: 1.3rem; font-weight: 600; color: #1b5e20; }
    .result-value { font-size: 2rem; font-weight: 700; color: #2e7d32; }
    .info-box { background: #f1f8e9; border-radius: 8px; padding: 1rem; margin-top: 0.5rem; }
    .stButton > button {
        background-color: #2e7d32;
        color: white;
        font-size: 1.1rem;
        font-weight: 600;
        border-radius: 8px;
        padding: 0.6rem 2rem;
        border: none;
        width: 100%;
    }
    .stButton > button:hover { background-color: #1b5e20; }
    .chat-msg-user {
        background: #e3f2fd;
        border-radius: 12px 12px 2px 12px;
        padding: 10px 15px;
        margin: 5px 0;
        margin-left: 20%;
        color: #0d47a1;
    }
    .chat-msg-bot {
        background: #e8f5e9;
        border-radius: 12px 12px 12px 2px;
        padding: 10px 15px;
        margin: 5px 0;
        margin-right: 20%;
        color: #1b5e20;
    }
    .health-good { color: #2e7d32; font-weight: bold; }
    .health-warn { color: #f57f17; font-weight: bold; }
    .health-bad  { color: #c62828; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

# ── Load Model & Encoders ─────────────────────────────────────────
@st.cache_resource
def load_model():
    model   = joblib.load('fertilizer_model.pkl')
    le_soil = joblib.load('le_soil.pkl')
    le_crop = joblib.load('le_crop.pkl')
    le_fert = joblib.load('le_fert.pkl')
    return model, le_soil, le_crop, le_fert

model, le_soil, le_crop, le_fert = load_model()

# ── Fertilizer Info ───────────────────────────────────────────────
fert_info = {
    'Urea':               {'desc': 'High nitrogen fertilizer (46% N). Best for leafy crops and cereals.',
                           'npk': 'N:46%  P:0%   K:0%',  'icon': '🟡',
                           'apply': 'Apply 2-3 times during crop growth. Avoid during heavy rain.',
                           'dose': '100-150 kg/ha', 'crops': 'Wheat, Rice, Maize, Sugarcane'},
    'DAP':                {'desc': 'Di-Ammonium Phosphate. Rich in phosphorus for root development.',
                           'npk': 'N:18%  P:46%  K:0%',  'icon': '🟤',
                           'apply': 'Apply at sowing time as basal dose.',
                           'dose': '100-125 kg/ha', 'crops': 'All crops especially at planting'},
    'MOP':                {'desc': 'Muriate of Potash. Primary potassium source.',
                           'npk': 'N:0%   P:0%   K:60%', 'icon': '🔴',
                           'apply': 'Mix with soil before planting or as top dressing.',
                           'dose': '50-100 kg/ha', 'crops': 'Potato, Cotton, Sugarcane'},
    'NPK':                {'desc': 'Balanced fertilizer for all three major nutrients.',
                           'npk': 'N:17%  P:17%  K:17%', 'icon': '🟢',
                           'apply': 'Apply as basal dose and top dressing.',
                           'dose': '150-200 kg/ha', 'crops': 'All crops universally'},
    'Ammonium Sulphate':  {'desc': 'Good nitrogen + sulphur source for acidic soils.',
                           'npk': 'N:21%  P:0%   K:0%  S:24%', 'icon': '🔵',
                           'apply': 'Apply in split doses during crop growth.',
                           'dose': '150-200 kg/ha', 'crops': 'Tea, Coffee, acidic soil crops'},
    'SSP':                {'desc': 'Single Super Phosphate. Good for oilseeds and pulses.',
                           'npk': 'N:0%   P:16%  K:0%  S:11%', 'icon': '🟠',
                           'apply': 'Apply as basal dose at sowing.',
                           'dose': '250-375 kg/ha', 'crops': 'Groundnut, Soybean, Sunflower'},
    'Compost':            {'desc': 'Organic fertilizer improving soil structure.',
                           'npk': 'N:1-3% P:0.5% K:1-2%', 'icon': '🟫',
                           'apply': 'Mix thoroughly into soil 2-3 weeks before planting.',
                           'dose': '5-10 tons/ha', 'crops': 'All crops, especially vegetables'},
    '14-35-14':           {'desc': 'High-phosphorus specialty fertilizer for fruiting crops.',
                           'npk': 'N:14%  P:35%  K:14%', 'icon': '🟣',
                           'apply': 'Apply during flowering and fruiting stages.',
                           'dose': '100-150 kg/ha', 'crops': 'Cotton, Soybean, Groundnut'},
}

# ── Sidebar ───────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/color/96/plant-under-sun.png", width=80)
    st.markdown("## 🌱 Fertilizer AI System")
    st.info("Smart fertilizer recommendation powered by Machine Learning + AI Chatbot")
    st.markdown("### 🧪 Model Info")
    st.success("✅ Model: Random Forest\n\n✅ Dataset: 3,000 samples\n\n✅ Features: 10\n\n✅ Classes: 8 Fertilizers")
    st.divider()
    st.markdown("### 📊 Charts")
    chart_choice = st.selectbox("View Analysis Chart",
                                ["None", "Confusion Matrix", "Feature Importance"])

# ── Header ────────────────────────────────────────────────────────
st.markdown('<div class="main-header">🌱 Fertilizer Prediction System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Machine Learning + AI Chatbot for Smart Fertilizer Recommendation</div>', unsafe_allow_html=True)
st.divider()

# ── Tabs ──────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "🌾 Fertilizer Predictor",
    "🤖 Farming Chatbot",
    "🌱 Crop Recommendation",
    "🧪 Soil Health Analysis",
    "📊 Fertilizer Analysis",
    "📖 Fertilizer Usage Guide"
])

# ════════════════════════════════════════════════════════════════
# TAB 1 — FERTILIZER PREDICTOR
# ════════════════════════════════════════════════════════════════
with tab1:
    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.markdown("### 🌍 Soil & Crop Information")
        soil_type = st.selectbox("🪨 Soil Type", options=list(le_soil.classes_))
        crop_type = st.selectbox("🌾 Crop Type", options=list(le_crop.classes_))
        st.markdown("### 🌡️ Environmental Conditions")
        col_a, col_b = st.columns(2)
        with col_a:
            temperature = st.slider("🌡️ Temperature (°C)", 15.0, 45.0, 28.0, 0.5)
            humidity    = st.slider("💧 Humidity (%)",      20.0, 100.0, 60.0, 0.5)
        with col_b:
            moisture    = st.slider("🌊 Moisture (%)",      10.0, 60.0,  35.0, 0.5)
            rainfall    = st.slider("🌧️ Rainfall (mm)",    50.0, 300.0, 150.0, 1.0)

    with col2:
        st.markdown("### 🧪 Soil Nutrient Levels (kg/ha)")
        nitrogen   = st.number_input("🟡 Nitrogen (N)",   0, 140, 50)
        phosphorus = st.number_input("🟠 Phosphorus (P)", 0, 140, 40)
        potassium  = st.number_input("🔴 Potassium (K)",  0, 200, 60)
        ph         = st.slider("⚗️ Soil pH", 4.5, 8.5, 6.5, 0.1)
        if ph < 5.5:
            st.warning("⚠️ Acidic soil — consider lime treatment")
        elif ph > 7.5:
            st.warning("⚠️ Alkaline soil — consider sulphur amendment")
        else:
            st.success("✅ Optimal pH range for most crops")
        st.markdown("###")
        predict_btn = st.button("🔍 Predict Fertilizer", use_container_width=True)

    st.divider()

    if predict_btn:
        soil_enc      = le_soil.transform([soil_type])[0]
        crop_enc      = le_crop.transform([crop_type])[0]
        input_data    = np.array([[soil_enc, crop_enc, temperature, humidity,
                                    moisture, nitrogen, phosphorus, potassium,
                                    ph, rainfall]])
        pred_enc      = model.predict(input_data)[0]
        prediction    = le_fert.inverse_transform([pred_enc])[0]
        probabilities = model.predict_proba(input_data)[0]
        confidence    = probabilities.max() * 100
        info          = fert_info.get(prediction, {})

        r1, r2, r3 = st.columns([2, 1, 1])
        with r1:
            st.markdown(f"""
            <div class="result-box">
                <div class="result-title">🎯 Recommended Fertilizer</div>
                <div class="result-value">{info.get('icon','🌿')} {prediction}</div>
                <div class="info-box">
                    <b>📌 Description:</b> {info.get('desc','')}<br><br>
                    <b>📊 NPK:</b> {info.get('npk','')}<br><br>
                    <b>🌾 Best for:</b> {info.get('crops','')}<br><br>
                    <b>💊 Recommended Dose:</b> {info.get('dose','')}
                </div>
            </div>""", unsafe_allow_html=True)
        with r2:
            st.metric("🎯 Confidence", f"{confidence:.1f}%")
            st.metric("🪨 Soil Type",  soil_type)
            st.metric("🌾 Crop Type",  crop_type)
        with r3:
            st.metric("🟡 Nitrogen",   f"{nitrogen} kg/ha")
            st.metric("🟠 Phosphorus", f"{phosphorus} kg/ha")
            st.metric("🔴 Potassium",  f"{potassium} kg/ha")

        st.markdown("### 📊 Prediction Confidence for All Fertilizers")
        prob_df = pd.DataFrame({
            'Fertilizer': le_fert.classes_,
            'Probability': probabilities * 100
        }).sort_values('Probability', ascending=False)

        fig, ax = plt.subplots(figsize=(10, 4))
        colors = ['#2e7d32' if f == prediction else '#a5d6a7' for f in prob_df['Fertilizer']]
        ax.barh(prob_df['Fertilizer'], prob_df['Probability'], color=colors)
        ax.set_xlabel('Probability (%)')
        ax.set_title('Fertilizer Recommendation Confidence')
        ax.invert_yaxis()
        for i, v in enumerate(prob_df['Probability']):
            ax.text(v + 0.3, i, f"{v:.1f}%", va='center', fontsize=9)
        plt.tight_layout()
        st.pyplot(fig)

        # Store for report download
        st.session_state['last_prediction'] = {
            'fertilizer': prediction,
            'confidence': confidence,
            'soil_type': soil_type,
            'crop_type': crop_type,
            'nitrogen': nitrogen,
            'phosphorus': phosphorus,
            'potassium': potassium,
            'ph': ph,
            'temperature': temperature,
            'humidity': humidity,
            'moisture': moisture,
            'rainfall': rainfall,
            'info': info
        }

        # Download Report
        st.divider()
        st.markdown("### 📥 Download Report")
        if 'last_prediction' in st.session_state:
            d = st.session_state['last_prediction']
            report = f"""
FERTILIZER PREDICTION REPORT
==============================
Generated by: Fertilizer Prediction System (ML)

INPUT CONDITIONS
-----------------
Soil Type     : {d['soil_type']}
Crop Type     : {d['crop_type']}
Temperature   : {d['temperature']} °C
Humidity      : {d['humidity']} %
Moisture      : {d['moisture']} %
Rainfall      : {d['rainfall']} mm
Nitrogen (N)  : {d['nitrogen']} kg/ha
Phosphorus (P): {d['phosphorus']} kg/ha
Potassium (K) : {d['potassium']} kg/ha
Soil pH       : {d['ph']}

RECOMMENDATION
-----------------
Recommended Fertilizer : {d['fertilizer']}
Confidence Score       : {d['confidence']:.1f}%
NPK Composition        : {d['info'].get('npk', 'N/A')}
Recommended Dose       : {d['info'].get('dose', 'N/A')}
Best Suited Crops      : {d['info'].get('crops', 'N/A')}

APPLICATION GUIDE
-----------------
{d['info'].get('apply', 'N/A')}

Description:
{d['info'].get('desc', 'N/A')}

==============================
CSE Capstone Project — Fertilizer Prediction System
Built with Machine Learning (Random Forest) + Streamlit
"""
            st.download_button(
                label="📄 Download Report as TXT",
                data=report,
                file_name="fertilizer_report.txt",
                mime="text/plain",
                use_container_width=True
            )

    if chart_choice != "None":
        st.divider()
        if chart_choice == "Confusion Matrix":
            st.markdown("### 🔢 Confusion Matrix")
            st.image("confusion_matrix.png")
        elif chart_choice == "Feature Importance":
            st.markdown("### 📈 Feature Importance")
            st.image("feature_importance.png")

# ════════════════════════════════════════════════════════════════
# TAB 2 — CHATBOT
# ════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("### 🤖 Farming Assistant Chatbot")
    st.markdown("Ask me anything about **fertilizers, crops, soil health, or sustainable farming!**")
    st.divider()

    if "messages" not in st.session_state:
        st.session_state.messages = []
        st.session_state.messages.append({
            "role": "assistant",
            "content": "👋 Hello! I'm your Farming Assistant powered by AI.\n\nI can help you with:\n- 🌱 Fertilizer recommendations & usage\n- 🌾 Crop-specific advice\n- 🧪 Soil health & nutrient management\n- 💧 Irrigation tips\n- 🌿 Sustainable farming practices\n\nWhat would you like to know today?"
        })

    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.markdown(f'<div class="chat-msg-user">👤 <b>You:</b> {msg["content"]}</div>',
                        unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="chat-msg-bot">🤖 <b>Assistant:</b> {msg["content"]}</div>',
                        unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("**💡 Quick Questions:**")
    q_col1, q_col2, q_col3 = st.columns(3)
    with q_col1:
        if st.button("What is Urea fertilizer?", key="q1"):
            st.session_state.quick_q = "What is Urea fertilizer and when should I use it?"
    with q_col2:
        if st.button("Best fertilizer for Rice?", key="q2"):
            st.session_state.quick_q = "What is the best fertilizer for Rice crops?"
    with q_col3:
        if st.button("How to improve soil pH?", key="q3"):
            st.session_state.quick_q = "How can I improve my soil pH for better crop yield?"

    user_input = st.chat_input("Ask your farming question here...")

    if "quick_q" in st.session_state and st.session_state.quick_q:
        user_input = st.session_state.quick_q
        st.session_state.quick_q = ""

    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.spinner("🌱 Thinking..."):
            try:
                api_messages = [{"role": m["role"], "content": m["content"]}
                                 for m in st.session_state.messages
                                 if m["role"] in ["user", "assistant"]]
                system_prompt = """You are an expert Farming Assistant specializing in:
- Fertilizer types, NPK ratios, and application methods
- Soil health, pH management, and nutrient deficiencies
- Crop-specific fertilizer recommendations
- Sustainable and organic farming practices
- Irrigation and water management
Keep responses concise but informative. Use emojis to make responses friendly."""

                response = requests.post(
                    "https://api.anthropic.com/v1/messages",
                    headers={"Content-Type": "application/json"},
                    json={"model": "claude-sonnet-4-6", "max_tokens": 1000,
                          "system": system_prompt, "messages": api_messages}
                )
                if response.status_code == 200:
                    reply = response.json()["content"][0]["text"]
                else:
                    reply = f"⚠️ API error {response.status_code}. Please try again."
            except Exception as e:
                reply = f"⚠️ Connection error: {str(e)}"

        st.session_state.messages.append({"role": "assistant", "content": reply})
        st.rerun()

    st.markdown("###")
    if st.button("🗑️ Clear Chat History", key="clear_chat"):
        st.session_state.messages = []
        st.rerun()

# ════════════════════════════════════════════════════════════════
# TAB 3 — CROP RECOMMENDATION
# ════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("### 🌱 Crop Recommendation System")
    st.markdown("Enter your **soil and environment conditions** to get the best crop suggestion!")
    st.divider()

    def recommend_crop(n, p, k, temp, humidity, ph, rainfall):
        crops = []
        if 60<=n<=120 and 30<=p<=60 and 30<=k<=60 and 20<=temp<=35 and humidity>=60 and 5.5<=ph<=7.0 and rainfall>=150:
            crops.append(("Rice", "🌾", "High water crop. Needs flooded fields and warm climate.", 95))
        if 40<=n<=120 and 30<=p<=60 and 30<=k<=60 and 10<=temp<=25 and 40<=humidity<=70 and 6.0<=ph<=7.5 and 50<=rainfall<=150:
            crops.append(("Wheat", "🌾", "Cool season crop. Best in well-drained loamy soil.", 90))
        if 40<=n<=100 and 20<=p<=60 and 20<=k<=60 and 18<=temp<=35 and 50<=humidity<=80 and 5.5<=ph<=7.5 and 50<=rainfall<=150:
            crops.append(("Maize", "🌽", "Warm season crop. Grows well in fertile well-drained soil.", 88))
        if 60<=n<=120 and 30<=p<=60 and 40<=k<=80 and 20<=temp<=40 and humidity>=60 and 6.0<=ph<=8.0 and rainfall>=100:
            crops.append(("Sugarcane", "🎋", "Tropical crop needing high water and nutrients.", 85))
        if 40<=n<=100 and 20<=p<=60 and 20<=k<=60 and 20<=temp<=40 and 50<=humidity<=80 and 6.0<=ph<=8.0 and 50<=rainfall<=150:
            crops.append(("Cotton", "🌿", "Warm climate crop. Grows in black or loamy soil.", 82))
        if 20<=n<=80 and 40<=p<=80 and 20<=k<=60 and 20<=temp<=35 and 50<=humidity<=80 and 6.0<=ph<=7.5 and 50<=rainfall<=150:
            crops.append(("Soybean", "🌱", "Legume crop that fixes nitrogen naturally.", 80))
        if 20<=n<=80 and 30<=p<=60 and 20<=k<=60 and 20<=temp<=35 and 50<=humidity<=75 and 6.0<=ph<=7.5 and 50<=rainfall<=125:
            crops.append(("Groundnut", "🥜", "Grows in sandy loam soil with good drainage.", 78))
        if 20<=n<=80 and 20<=p<=50 and 20<=k<=50 and 10<=temp<=25 and 40<=humidity<=70 and 6.0<=ph<=8.0 and 30<=rainfall<=100:
            crops.append(("Barley", "🌾", "Drought-tolerant cereal. Good for dry regions.", 75))
        if not crops:
            crops.append(("Maize", "🌽", "Default recommendation for your conditions.", 60))
        crops.sort(key=lambda x: x[3], reverse=True)
        return crops

    cr_col1, cr_col2 = st.columns(2)
    with cr_col1:
        st.markdown("#### 🧪 Soil Nutrients")
        cr_n  = st.slider("🟡 Nitrogen (N) kg/ha",   0, 140, 60, key="cr_n")
        cr_p  = st.slider("🟠 Phosphorus (P) kg/ha", 0, 140, 40, key="cr_p")
        cr_k  = st.slider("🔴 Potassium (K) kg/ha",  0, 200, 40, key="cr_k")
        cr_ph = st.slider("⚗️ Soil pH",              4.5, 8.5, 6.5, 0.1, key="cr_ph")
    with cr_col2:
        st.markdown("#### 🌡️ Environment")
        cr_temp     = st.slider("🌡️ Temperature (°C)", 10.0, 45.0, 25.0, 0.5, key="cr_temp")
        cr_humidity = st.slider("💧 Humidity (%)",      20.0, 100.0, 65.0, 0.5, key="cr_hum")
        cr_rainfall = st.slider("🌧️ Rainfall (mm)",    30.0, 300.0, 100.0, 1.0, key="cr_rain")

    st.markdown("###")
    crop_btn = st.button("🌱 Recommend Crops", use_container_width=True, key="crop_btn")

    if crop_btn:
        results = recommend_crop(cr_n, cr_p, cr_k, cr_temp, cr_humidity, cr_ph, cr_rainfall)
        st.divider()
        st.markdown("### 🏆 Recommended Crops for Your Conditions")
        for i, (crop, icon, desc, score) in enumerate(results[:3]):
            medal = ["🥇", "🥈", "🥉"][i] if i < 3 else "✅"
            c1, c2, c3 = st.columns([1, 4, 2])
            with c1:
                st.markdown(f"<h1 style='text-align:center'>{medal}</h1>", unsafe_allow_html=True)
            with c2:
                st.markdown(f"### {icon} {crop}")
                st.markdown(f"📌 {desc}")
            with c3:
                st.metric("Match Score", f"{score}%")
            st.divider()

        st.markdown("### 💡 General Growing Tips")
        t1, t2, t3 = st.columns(3)
        with t1:
            st.info("🌱 **Soil Prep**\nTest soil before planting. Add organic matter to improve fertility.")
        with t2:
            st.info("💧 **Irrigation**\nWater consistently. Avoid waterlogging in non-paddy crops.")
        with t3:
            st.info("🌿 **Crop Rotation**\nRotate crops every season to maintain soil health.")

# ════════════════════════════════════════════════════════════════
# TAB 4 — SOIL HEALTH ANALYSIS
# ════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("### 🧪 Soil Health Analysis")
    st.markdown("Enter your **soil parameters** to get a complete health report!")
    st.divider()

    sh_col1, sh_col2 = st.columns(2)
    with sh_col1:
        st.markdown("#### 🧪 Nutrient Levels")
        sh_n  = st.slider("🟡 Nitrogen (N) kg/ha",   0, 140, 50, key="sh_n")
        sh_p  = st.slider("🟠 Phosphorus (P) kg/ha", 0, 140, 40, key="sh_p")
        sh_k  = st.slider("🔴 Potassium (K) kg/ha",  0, 200, 60, key="sh_k")
        sh_ph = st.slider("⚗️ Soil pH",              4.5, 8.5, 6.5, 0.1, key="sh_ph")
    with sh_col2:
        st.markdown("#### 🌡️ Physical Properties")
        sh_moisture  = st.slider("🌊 Moisture (%)",     10.0, 60.0,  35.0, 0.5, key="sh_moist")
        sh_temp      = st.slider("🌡️ Temperature (°C)", 15.0, 45.0,  28.0, 0.5, key="sh_temp")
        sh_humidity  = st.slider("💧 Humidity (%)",     20.0, 100.0, 60.0, 0.5, key="sh_hum")
        sh_soil_type = st.selectbox("🪨 Soil Type",
                                     ["Sandy", "Loamy", "Clay", "Silt", "Peaty"],
                                     key="sh_soil")

    st.markdown("###")
    soil_btn = st.button("🔬 Analyse Soil Health", use_container_width=True, key="soil_btn")

    if soil_btn:
        st.divider()
        st.markdown("### 📋 Soil Health Report")

        # Scoring
        def score_param(val, low, high):
            if low <= val <= high: return "🟢 Good", "good"
            elif val < low:        return "🟡 Low",  "warn"
            else:                  return "🔴 High", "bad"

        n_status,    _ = score_param(sh_n,  40, 100)
        p_status,    _ = score_param(sh_p,  25,  80)
        k_status,    _ = score_param(sh_k,  40, 120)
        ph_status,   _ = score_param(sh_ph, 5.5, 7.5)
        moist_status,_ = score_param(sh_moisture, 20, 50)

        # Overall score
        good_count = sum(1 for s in [n_status, p_status, k_status, ph_status, moist_status]
                         if "Good" in s)
        overall = int((good_count / 5) * 100)

        ov_col1, ov_col2, ov_col3 = st.columns(3)
        with ov_col1:
            st.metric("🏆 Overall Health Score", f"{overall}%")
        with ov_col2:
            st.metric("🪨 Soil Type", sh_soil_type)
        with ov_col3:
            if overall >= 80:
                st.success("✅ Excellent soil condition!")
            elif overall >= 60:
                st.warning("⚠️ Moderate — needs improvement")
            else:
                st.error("❌ Poor — immediate attention needed")

        st.markdown("### 📊 Parameter Analysis")
        params = [
            ("🟡 Nitrogen (N)",   sh_n,       40,  100, "kg/ha", "Add Urea or DAP to increase nitrogen"),
            ("🟠 Phosphorus (P)", sh_p,       25,   80, "kg/ha", "Add DAP or SSP to increase phosphorus"),
            ("🔴 Potassium (K)",  sh_k,       40,  120, "kg/ha", "Add MOP or NPK to increase potassium"),
            ("⚗️ Soil pH",        sh_ph,       5.5,  7.5, "",     "Add lime to raise pH or sulphur to lower pH"),
            ("🌊 Moisture",       sh_moisture, 20,   50, "%",     "Improve irrigation or drainage"),
        ]

        for name, val, low, high, unit, tip in params:
            status, _ = score_param(val, low, high)
            p1, p2, p3, p4 = st.columns([2, 1, 1, 3])
            with p1: st.markdown(f"**{name}**")
            with p2: st.markdown(f"`{val} {unit}`")
            with p3: st.markdown(status)
            with p4:
                if "Good" not in status:
                    st.caption(f"💡 {tip}")
                else:
                    st.caption("✅ Within optimal range")

        # Soil type info
        st.divider()
        st.markdown("### 🪨 Soil Type Characteristics")
        soil_chars = {
            "Sandy":  "🏜️ **Sandy Soil** — Good drainage but low water retention. Add organic matter. Best for: Groundnut, Carrot, Potato",
            "Loamy":  "🌱 **Loamy Soil** — Best all-around soil. Good drainage and water retention. Best for: Most crops universally",
            "Clay":   "🧱 **Clay Soil** — High water retention but poor drainage. Add gypsum. Best for: Rice, Wheat",
            "Silt":   "💧 **Silt Soil** — Fertile and smooth. Good for moisture retention. Best for: Vegetables, Wheat",
            "Peaty":  "🌿 **Peaty Soil** — High organic content, acidic. Good for acid-loving crops. Best for: Blueberries, Oats"
        }
        st.info(soil_chars.get(sh_soil_type, ""))

        # Recommendations
        st.markdown("### 💊 Improvement Recommendations")
        recs = []
        if "Low" in n_status:  recs.append("🟡 Apply **Urea** (100-150 kg/ha) to boost Nitrogen")
        if "High" in n_status: recs.append("🟡 Reduce nitrogen fertilizer. Consider leaching management")
        if "Low" in p_status:  recs.append("🟠 Apply **DAP or SSP** to boost Phosphorus")
        if "Low" in k_status:  recs.append("🔴 Apply **MOP** (50-100 kg/ha) to boost Potassium")
        if sh_ph < 5.5:        recs.append("⚗️ Apply **Agricultural Lime** to raise soil pH")
        if sh_ph > 7.5:        recs.append("⚗️ Apply **Sulphur or Gypsum** to lower soil pH")
        if not recs:           recs.append("✅ Your soil is in excellent condition! Maintain with regular organic matter addition.")

        for r in recs:
            st.markdown(f"- {r}")

# ════════════════════════════════════════════════════════════════
# TAB 5 — FERTILIZER ANALYSIS
# ════════════════════════════════════════════════════════════════
with tab5:
    st.markdown("### 📊 Fertilizer Analysis & Comparison")
    st.markdown("Compare fertilizers and understand their properties!")
    st.divider()

    fa_col1, fa_col2 = st.columns(2)

    with fa_col1:
        st.markdown("#### 🔍 Fertilizer Details")
        selected_fert = st.selectbox("Select Fertilizer", list(fert_info.keys()), key="fa_select")
        info = fert_info[selected_fert]
        st.markdown(f"""
        <div class="result-box">
            <div class="result-value">{info['icon']} {selected_fert}</div>
            <div class="info-box">
                <b>📌 Description:</b> {info['desc']}<br><br>
                <b>📊 NPK Composition:</b> {info['npk']}<br><br>
                <b>🌾 Best Crops:</b> {info['crops']}<br><br>
                <b>💊 Dose:</b> {info['dose']}<br><br>
                <b>📋 Application:</b> {info['apply']}
            </div>
        </div>""", unsafe_allow_html=True)

    with fa_col2:
        st.markdown("#### 📊 NPK Comparison Chart")
        npk_data = {
            'Fertilizer': list(fert_info.keys()),
            'Nitrogen':   [46, 18, 0,  17, 21, 0,  2,  14],
            'Phosphorus': [0,  46, 0,  17, 0,  16, 1,  35],
            'Potassium':  [0,  0,  60, 17, 0,  0,  2,  14],
        }
        npk_df = pd.DataFrame(npk_data)

        fig, ax = plt.subplots(figsize=(8, 5))
        x     = np.arange(len(npk_df['Fertilizer']))
        width = 0.25
        ax.bar(x - width, npk_df['Nitrogen'],   width, label='Nitrogen (N)',   color='#f9a825')
        ax.bar(x,         npk_df['Phosphorus'], width, label='Phosphorus (P)', color='#e65100')
        ax.bar(x + width, npk_df['Potassium'],  width, label='Potassium (K)',  color='#b71c1c')
        ax.set_xticks(x)
        ax.set_xticklabels(npk_df['Fertilizer'], rotation=45, ha='right', fontsize=8)
        ax.set_ylabel('Percentage (%)')
        ax.set_title('NPK Composition Comparison')
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig)

    st.divider()
    st.markdown("### 📋 All Fertilizers Comparison Table")
    table_data = []
    for name, info in fert_info.items():
        table_data.append({
            'Fertilizer': f"{info['icon']} {name}",
            'NPK':        info['npk'],
            'Best Crops': info['crops'],
            'Dose':       info['dose'],
        })
    st.dataframe(pd.DataFrame(table_data), use_container_width=True, hide_index=True)

# ════════════════════════════════════════════════════════════════
# TAB 6 — FERTILIZER USAGE GUIDE
# ════════════════════════════════════════════════════════════════
with tab6:
    st.markdown("### 📖 Fertilizer Usage Guide")
    st.markdown("Complete guide on **how, when and how much** fertilizer to use!")
    st.divider()

    guide_fert = st.selectbox("📌 Select Fertilizer for Detailed Guide",
                               list(fert_info.keys()), key="guide_select")
    info = fert_info[guide_fert]

    g1, g2 = st.columns(2)
    with g1:
        st.markdown(f"## {info['icon']} {guide_fert}")
        st.markdown(f"**{info['desc']}**")
        st.divider()
        st.markdown("#### 📊 Nutrient Content")
        st.code(info['npk'])
        st.markdown("#### 💊 Recommended Dose")
        st.success(f"✅ {info['dose']}")
        st.markdown("#### 🌾 Best Suited Crops")
        st.info(f"🌱 {info['crops']}")

    with g2:
        st.markdown("#### 📋 Application Method")
        st.warning(f"📌 {info['apply']}")
        st.markdown("#### ⚠️ General Precautions")
        st.error("""
⚠️ Always follow label instructions
⚠️ Wear gloves when handling chemicals
⚠️ Store in cool, dry place away from children
⚠️ Do not mix fertilizers without expert advice
⚠️ Apply during early morning or evening
⚠️ Avoid application before heavy rainfall
        """)
        st.markdown("#### 🌿 Organic Alternatives")
        organic = {
            'Urea':              'Compost, Vermicompost, Green Manure',
            'DAP':               'Bone Meal, Rock Phosphate',
            'MOP':               'Wood Ash, Compost',
            'NPK':               'Farmyard Manure + Compost mix',
            'Ammonium Sulphate': 'Compost + Sulphur amendment',
            'SSP':               'Bone Meal, Rock Phosphate',
            'Compost':           'Already organic! Use Vermicompost',
            '14-35-14':          'Bone Meal + Wood Ash + Compost',
        }
        st.success(f"🌿 {organic.get(guide_fert, 'Compost and farmyard manure')}")

    st.divider()
    st.markdown("### 📅 Fertilizer Application Schedule")
    schedule = {
        'Urea':              [('Basal', '1/3 dose at sowing'), ('Top dress 1', '1/3 dose at 30 days'), ('Top dress 2', '1/3 dose at 60 days')],
        'DAP':               [('Basal', 'Full dose at sowing'), ('No further', 'Single application sufficient'), ('', '')],
        'MOP':               [('Basal', 'Half dose at sowing'), ('Top dress', 'Half dose at 45 days'), ('', '')],
        'NPK':               [('Basal', 'Half dose at sowing'), ('Top dress 1', 'Quarter at 30 days'), ('Top dress 2', 'Quarter at 60 days')],
        'Ammonium Sulphate': [('Basal', '1/3 at sowing'), ('Top dress 1', '1/3 at 30 days'), ('Top dress 2', '1/3 at 60 days')],
        'SSP':               [('Basal', 'Full dose at sowing'), ('No further', 'Single application sufficient'), ('', '')],
        'Compost':           [('Pre-planting', 'Full dose 2-3 weeks before sowing'), ('No further', 'Single application sufficient'), ('', '')],
        '14-35-14':          [('Basal', 'Half at sowing'), ('Flowering', 'Half at flowering stage'), ('', '')],
    }
    sched = schedule.get(guide_fert, [])
    if sched:
        sc1, sc2, sc3 = st.columns(3)
        cols = [sc1, sc2, sc3]
        for i, (stage, action) in enumerate(sched):
            if stage:
                with cols[i]:
                    st.markdown(f"**📅 {stage}**")
                    st.markdown(action)

# ── Footer ────────────────────────────────────────────────────────
st.divider()
st.markdown("""
<div style='text-align:center; color:#888; font-size:0.85rem;'>
    🌱 Fertilizer Prediction System &nbsp;|&nbsp;
    Built with Streamlit & Scikit-learn &nbsp;|&nbsp;
    AI Chatbot powered by Claude &nbsp;|&nbsp;
    CSE Capstone Project
</div>
""", unsafe_allow_html=True)