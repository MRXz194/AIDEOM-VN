"""
app.py — AIDEOM-VN Main Streamlit Application
AI-Integrated Decision & Optimization Model for Vietnam (2024)
"""
import streamlit as st
from pathlib import Path

# ── PAGE CONFIG ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="AIDEOM-VN | Tối ưu kinh tế Việt Nam",
    page_icon="🇻🇳",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": None,
        "Report a bug": None,
        "About": "**AIDEOM-VN** — AI-Integrated Decision & Optimization Model for Vietnam",
    },
)

# ── LOAD CSS ──────────────────────────────────────────────────────────
css_path = Path(__file__).parent / "assets" / "style.css"
if css_path.exists():
    with open(css_path) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ── SIDEBAR NAVIGATION ────────────────────────────────────────────────
MODULES = {
    "🏠 Trang chủ": "home",
    "🏭 Bài 1: Hàm Sản Xuất Cobb-Douglas": "mod01",
    "📐 Bài 2: LP Đơn Giản": "mod02",
    "🎯 Bài 3: MCDM – AHP + WSM": "mod03",
    "🗺️ Bài 4: LP Đầy Đủ – Đa Vùng": "mod04",
    "🔢 Bài 5: MIP – Lựa Chọn Đầu Tư": "mod05",
    "📏 Bài 6: TOPSIS": "mod06",
    "🌐 Bài 7: Pareto & NSGA-II": "mod07",
    "⏳ Bài 8: Tối Ưu Động (DP)": "mod08",
    "👷 Bài 9: Mô Phỏng Lao Động (MC)": "mod09",
    "🎲 Bài 10: Stochastic LP": "mod10",
    "🤖 Bài 11: Q-Learning (RL)": "mod11",
    "🏛️ Bài 12: Đồ Án Tổng Hợp AIDEOM-VN": "mod12",
}

with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 1.5rem 0 1rem 0;'>
        <div style='font-size: 3.5rem; margin-bottom: 0px; text-shadow: 0 0 15px rgba(99,102,241,0.6);'>💠</div>
        <h1 style='font-size:2.2rem; background: linear-gradient(90deg, #6366f1 0%, #a855f7 50%, #06b6d4 100%);
                   -webkit-background-clip:text; -webkit-text-fill-color:transparent;
                   font-weight:900; letter-spacing: 1px; margin-bottom: 0;'>AIDEOM-VN</h1>
        <p style='color:#94a3b8; font-size:0.8rem; margin-top: 5px; text-transform: uppercase; letter-spacing: 2px; font-weight: 600;'>
            AI Decision Model
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()
    selected = st.selectbox("📋 Chọn bài tập", list(MODULES.keys()), key="nav_select")
    st.divider()

    st.markdown("### 📂 Dữ liệu nguồn")
    st.caption("• vietnam_macro_2020_2025.csv")
    st.caption("• vietnam_sectors_2024.csv")
    st.caption("• vietnam_regions_2024.csv")
    st.caption("• vietnam_priorities.csv")
    st.divider()

    st.markdown("### 📖 Tham chiếu")
    st.caption("• NQ 57-NQ/TW (12/2024) - Đột phá KH-CN, AI")
    st.caption("• QĐ 749/QĐ-TTg (06/2020) - Chuyển đổi số QG")
    st.caption("• QĐ 127/QĐ-TTg (01/2021) - Chiến lược AI")
    st.caption("• QĐ 411/QĐ-TTg (03/2022) - Kinh tế số")
    st.caption("• NQ 81/2023/QH15 - Quy hoạch vùng & QG")
    st.divider()
    st.caption("🤖 AI Analysis: Google Gemini")

def _render_home():
    st.markdown("""
    <div style='text-align:center; padding: 4rem 0 3rem 0; background: radial-gradient(circle, rgba(99,102,241,0.1) 0%, rgba(0,0,0,0) 70%); border-radius: 20px; margin-bottom: 2rem;'>
        <div style='font-size: 5rem; text-shadow: 0 0 20px rgba(99,102,241,0.5); margin-bottom: -10px;'>💠</div>
        <h1 style='font-size:5rem; font-weight: 900; letter-spacing: -2px; margin-bottom: 0.5rem;
                   background: linear-gradient(135deg, #6366f1 0%, #a855f7 50%, #06b6d4 100%);
                   -webkit-background-clip: text; -webkit-text-fill-color: transparent;'>
            AIDEOM-VN
        </h1>
        <p style='font-size:1.4rem; color:#94a3b8; font-weight: 400; max-width: 800px; margin: 0 auto; line-height: 1.6;'>
            Hệ thống Mô phỏng Kinh tế Học thuật & Trí tuệ Nhân tạo<br>
            <span style='color: #a855f7; font-weight: 600;'>Tối ưu hóa Nguồn lực Quốc gia</span>
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("📊 Bài tập", "12 Modules")
    col2.metric("🗂️ Dataset", "4 Files CSV")
    col3.metric("🌍 Vùng KT", "6 Vùng")
    col4.metric("🏭 Ngành", "10 Ngành")

    st.markdown("---")

    st.markdown("## 📚 Danh sách bài tập")

    modules_info = [
        ("🏭", "Bài 1", "Hàm Sản Xuất Cobb-Douglas",
         "Y = A·L^α·K^β·T^γ | TFP, Returns to Scale, Bề mặt 3D"),
        ("📐", "Bài 2", "LP Đơn Giản",
         "Phân bổ ngân sách ngành | PuLP | Shadow prices"),
        ("🎯", "Bài 3", "MCDM – AHP + WSM",
         "Xếp hạng 10 ngành | Consistency Ratio | Radar chart"),
        ("🗺️", "Bài 4", "LP Đầy Đủ – Đa Vùng",
         "6 vùng KT-XH | Gini constraint | Sensitivity analysis"),
        ("🔢", "Bài 5", "MIP – Lựa Chọn Đầu Tư",
         "MILP binary selection | Big-M | AI Readiness filter"),
        ("📏", "Bài 6", "TOPSIS",
         "Closeness C* | D+/D- distances | Profile radar"),
        ("🌐", "Bài 7", "Pareto & NSGA-II",
         "Multi-objective | pymoo | Pareto front 3D"),
        ("⏳", "Bài 8", "Tối Ưu Động (DP)",
         "Dynamic Programming | Value function | DP vs Greedy"),
        ("👷", "Bài 9", "Mô Phỏng Lao Động",
         "Monte Carlo | N=500 runs | Spaghetti plot | CI 90%"),
        ("🎲", "Bài 10", "Stochastic LP",
         "Two-Stage SLP | EVPI | VSS | 3 kịch bản"),
        ("🤖", "Bài 11", "Q-Learning RL",
         "Q-table | Training curve | Learned policy | Interactive"),
        ("🏛️", "Bài 12", "Đồ Án Tổng Hợp",
         "6 mô-đun | 5 kịch bản | KPI dashboard | Gemini AI"),
    ]

    for i in range(0, len(modules_info), 3):
        cols = st.columns(3)
        for j, col in enumerate(cols):
            if i + j < len(modules_info):
                icon, bai, title, desc = modules_info[i + j]
                with col:
                    st.markdown(f"""
                    <div style='background: linear-gradient(135deg, rgba(99,102,241,0.1), rgba(168,85,247,0.08));
                                border: 1px solid rgba(99,102,241,0.25); border-radius: 12px;
                                padding: 1.2rem; margin-bottom: 1rem; min-height: 140px;'>
                        <div style='font-size:1.8rem;'>{icon}</div>
                        <div style='color:#a5b4fc; font-size:0.8rem; font-weight:600;'>{bai}</div>
                        <div style='color:#e2e8f0; font-weight:600; font-size:0.95rem; margin:0.3rem 0;'>{title}</div>
                        <div style='color:#64748b; font-size:0.78rem;'>{desc}</div>
                    </div>
                    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("## 🛠️ Thư viện sử dụng")
    st.markdown("""
    | Loại | Thư viện |
    |---|---|
    | **Tối ưu hóa** | PuLP, Pyomo, pymoo, scipy |
    | **Dữ liệu** | Pandas, NumPy |
    | **Trực quan** | Plotly (interactive) |
    | **AI Phân tích** | Google Gemini API |
    | **Web App** | Streamlit |
    | **ML/RL** | Q-learning (custom), Monte Carlo |
    """)


# ── ROUTING ───────────────────────────────────────────────────────────
page = MODULES[selected]

if page == "home":
    _render_home()
elif page == "mod01":
    from modules import mod01_production; mod01_production.run()
elif page == "mod02":
    from modules import mod02_lp_simple; mod02_lp_simple.run()
elif page == "mod03":
    from modules import mod03_mcdm; mod03_mcdm.run()
elif page == "mod04":
    from modules import mod04_lp_full; mod04_lp_full.run()
elif page == "mod05":
    from modules import mod05_mip; mod05_mip.run()
elif page == "mod06":
    from modules import mod06_topsis; mod06_topsis.run()
elif page == "mod07":
    from modules import mod07_pareto; mod07_pareto.run()
elif page == "mod08":
    from modules import mod08_dynamic; mod08_dynamic.run()
elif page == "mod09":
    from modules import mod09_labor_sim; mod09_labor_sim.run()
elif page == "mod10":
    from modules import mod10_stochastic; mod10_stochastic.run()
elif page == "mod11":
    from modules import mod11_qlearning; mod11_qlearning.run()
elif page == "mod12":
    from modules import mod12_integration; mod12_integration.run()
