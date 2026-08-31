import streamlit as st
import os
import time
import pandas as pd
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END

from core.state import VibeState
from agents.data_cleaner import data_cleaner_node
from agents.vibe_selector import vibe_selector_node
from agents.dashboard_generator import dashboard_generator_node
from utils.file_handlers import save_uploaded_file

# 1. Initialization
load_dotenv()
for dir_name in ["raw_data", "clean_data", "generated_apps"]:
    os.makedirs(os.path.join("workspace", dir_name), exist_ok=True)

def build_multi_agent_system():
    workflow = StateGraph(VibeState)
    workflow.add_node("data_cleaner", data_cleaner_node)
    workflow.add_node("vibe_selector", vibe_selector_node)
    workflow.add_node("dashboard_generator", dashboard_generator_node)
    
    workflow.add_edge(START, "data_cleaner")
    workflow.add_edge("data_cleaner", "vibe_selector")
    workflow.add_edge("vibe_selector", "dashboard_generator")
    workflow.add_edge("dashboard_generator", END)
    return workflow.compile()

app_pipeline = build_multi_agent_system()

# 2. SAAS UI CONFIGURATION & CSS INJECTION
st.set_page_config(page_title="Nexus AutoML | AI Data Studio", layout="wide", page_icon="✨", initial_sidebar_state="collapsed")

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;800&display=swap');
    
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    
    /* Hide default Streamlit elements */
    header {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Custom Scrollbar */
    ::-webkit-scrollbar { width: 8px; height: 8px; }
    ::-webkit-scrollbar-track { background: #0f172a; }
    ::-webkit-scrollbar-thumb { background: #334155; border-radius: 4px; }
    ::-webkit-scrollbar-thumb:hover { background: #475569; }

    /* Gradient Text */
    .gradient-text {
        background: linear-gradient(to right, #38bdf8, #8b5cf6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
    }

    /* Glassmorphism Metric Cards */
    div[data-testid="metric-container"] {
        background: rgba(30, 41, 59, 0.5);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border-radius: 16px;
        padding: 24px;
        border: 1px solid rgba(255, 255, 255, 0.05);
        box-shadow: 0 10px 30px -10px rgba(0, 0, 0, 0.5);
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    }
    div[data-testid="metric-container"]:hover {
        transform: translateY(-5px) scale(1.02);
        border: 1px solid rgba(139, 92, 246, 0.5);
        box-shadow: 0 20px 40px -10px rgba(139, 92, 246, 0.2);
    }

    /* Primary Button Glow */
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #3b82f6 0%, #8b5cf6 100%);
        border-radius: 12px;
        font-weight: 600;
        letter-spacing: 0.5px;
        border: none;
        box-shadow: 0 4px 15px rgba(139, 92, 246, 0.4);
        transition: all 0.3s ease;
    }
    .stButton > button[kind="primary"]:hover {
        box-shadow: 0 0 25px rgba(139, 92, 246, 0.6);
        transform: translateY(-2px);
    }
</style>
""", unsafe_allow_html=True)

# 3. MAIN APP LAYOUT
st.markdown("<h1 style='text-align: center; font-size: 3.5rem; margin-top: -2rem;'>Nexus <span class='gradient-text'>AutoML</span></h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #94a3b8; font-size: 1.2rem; margin-bottom: 3rem;'>Enterprise-grade machine learning pipelines, generated in seconds.</p>", unsafe_allow_html=True)

# Centralize the input form
col_spacer1, col_form, col_spacer2 = st.columns([1, 2, 1])

with col_form:
    with st.container(border=True):
        st.markdown("### 🛠️ Configure Workspace")
        
        # Accessibility: Added 'help' tooltips for screen readers and beginners
        uploaded_file = st.file_uploader(
            "Upload Dataset (CSV)", 
            type=["csv"], 
            help="Upload a clean or messy CSV file. Maximum size 200MB."
        )
        
        user_intent = st.text_area(
            "Business Objective", 
            placeholder="e.g., Predict customer churn based on account tenure and monthly charges...",
            help="Describe what you want the AI to predict. Be specific about the target outcome."
        )
        
        st.markdown("<br>", unsafe_allow_html=True)
        generate_btn = st.button("🚀 Initialize Multi-Agent Pipeline", type="primary", use_container_width=True)

# 4. EXECUTION ENGINE
if generate_btn:
    if not uploaded_file or not user_intent:
        st.toast("⚠️ Please upload a dataset and define your objective.", icon="🚨")
    else:
        # SaaS UX: Unobtrusive Toast Notification
        st.toast("Uploading dataset securely to workspace...", icon="📂")
        time.sleep(1) # Simulated network delay for UX feel
        
        st.markdown("---")
        st.markdown("## ⚡ Live Telemetry")
        
        raw_path = os.path.join("workspace", "raw_data", uploaded_file.name)
        save_uploaded_file(uploaded_file, raw_path)
        
        initial_state = {"raw_data_path": raw_path, "user_intent": user_intent, "messages": []}
        final_state = initial_state.copy()
        
        # Sleek Loading Status with Progress Bar
        progress_bar = st.progress(0)
        
        with st.status("Agents deploying to sandbox...", expanded=True) as status:
            st.markdown("<br>", unsafe_allow_html=True)
            
            for output in app_pipeline.stream(initial_state):
                for node_name, node_state in output.items():
                    final_state.update(node_state) 
                    
                    if node_name == "data_cleaner":
                        st.info("🧹 **Agent 1 [Data Engineer]:** Sanitized dataset, handled NaNs, and engineered features.")
                        progress_bar.progress(33)
                        time.sleep(0.5)
                        
                    elif node_name == "vibe_selector":
                        algo = node_state.get('selected_algorithm', 'Model')
                        st.success(f"🧠 **Agent 2 [Lead Scientist]:** Conducted statistical profiling. Algorithm locked: `{algo}`.")
                        progress_bar.progress(66)
                        time.sleep(0.5)
                        
                    elif node_name == "dashboard_generator":
                        st.success("💻 **Agent 3 [ML Engineer]:** Compiled production-ready Streamlit architecture.")
                        progress_bar.progress(100)
                        
            status.update(label="System Ready. Pipeline execution complete.", state="complete", expanded=False)
            st.toast("Pipeline generated successfully!", icon="✅")
            time.sleep(0.5)
            progress_bar.empty() # Remove progress bar once done for a cleaner look
        
        # 5. ENTERPRISE RESULTS DASHBOARD
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("### 📊 Architecture Overview")
        
        # KPI Bar
        c1, c2, c3 = st.columns(3)
        c1.metric("📌 Task Type", str(final_state.get("task_type", "Unknown")).title())
        c2.metric("⚙️ Optimal Algorithm", final_state.get("selected_algorithm", "Unknown"))
        
        meta = final_state.get("data_metadata", {})
        c3.metric("📈 Predictive Features", meta.get("final_shape", [0, 0])[1] if "final_shape" in meta else "N/A")
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Refined Tabs
        tab1, tab2, tab3 = st.tabs(["🚀 Deploy Application", "🧠 AI Reasoning", "🛠️ Data Engineering Report"])
        
        with tab1:
            st.markdown("### Production Asset Ready")
            st.info("""
            **Terminal Quick-Start Guide:**
            1. Download the generated Python script below.
            2. Open your terminal and ensure your virtual environment is active.
            3. Execute the application using the Streamlit runtime:
            """)
            st.code("streamlit run workspace/generated_apps/auto_dashboard.py", language="bash")
            
            col_dl, col_blank = st.columns([1, 2])
            with col_dl:
                st.download_button(
                    label="📥 Download App Source Code",
                    data=final_state.get("dashboard_code", ""),
                    file_name="auto_dashboard.py",
                    mime="text/x-python",
                    type="primary",
                    use_container_width=True
                )
            
            with st.expander("👀 Inspect Generated Source Code"):
                st.code(final_state.get("dashboard_code", ""), language="python")

        with tab2:
            st.markdown("### 🧠 Algorithmic Selection Justification")
            st.write(final_state.get("justification", "No justification provided."))

        with tab3:
            st.markdown("### 🛠️ Data Transformation Log")
            st.markdown("Agent 1 processed your dataset before passing it to the ML engine. Here is the audit log:")
            
            # Highlight Shape Changes
            c_orig, c_final, c_dropped = st.columns(3)
            c_orig.metric("Original Data Shape", f"{meta.get('original_shape', [0,0])[0]} rows × {meta.get('original_shape', [0,0])[1]} cols")
            c_final.metric("Cleaned Data Shape", f"{meta.get('final_shape', [0,0])[0]} rows × {meta.get('final_shape', [0,0])[1]} cols")
            c_dropped.metric("Anomalous Columns Dropped", len(meta.get('dropped_columns', [])))
            
            st.markdown("---")
            
            col_feat_1, col_feat_2 = st.columns(2)
            with col_feat_1:
                st.markdown("#### 🗑️ Purged Data")
                dropped = meta.get('dropped_columns', [])
                if dropped:
                    st.error(f"**Dropped:** `{', '.join(dropped)}`\n\nIdentified as >60% nulls or high-cardinality IDs.")
                else:
                    st.success("Dataset was perfectly dense. No columns dropped.")
                    
            with col_feat_2:
                st.markdown("#### ✨ Retained Features")
                st.markdown("**Numeric:** " + ", ".join([f"`{c}`" for c in meta.get('numeric_features', [])]))
                st.markdown("**Categorical:** " + ", ".join([f"`{c}`" for c in meta.get('categorical_features', [])]))
                    
            st.markdown("<br>", unsafe_allow_html=True)
            
            st.markdown("#### 📂 Sanitized Data Blueprint")
            clean_path = final_state.get("cleaned_data_path")
            if clean_path and os.path.exists(clean_path):
                clean_df = pd.read_csv(clean_path)
                st.dataframe(clean_df.head(10), use_container_width=True)