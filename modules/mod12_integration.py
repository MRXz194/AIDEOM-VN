"""
modules/mod12_integration.py
Bài 12: Đồ án tổng hợp - Xây dựng nguyên mẫu mô hình AIDEOM-VN
"""
import streamlit as st
import numpy as np
import pandas as pd
import pulp
import plotly.graph_objects as go
from core import load_macro, load_sectors, load_regions, render_ai_panel, COLORS, GRADIENT, bar_chart, radar_chart

# 5 Kịch bản chính sách theo yêu cầu Rubric Bài 12
SCENARIOS_DEF = {
    "S1. Cơ sở (Baseline)": {"I": 0.40, "D": 0.30, "AI": 0.10, "H": 0.20},
    "S2. Đột phá AI (AI-Centric)": {"I": 0.20, "D": 0.20, "AI": 0.45, "H": 0.15},
    "S3. Cân bằng vùng (Regional Balance)": {}, # Sẽ tính bằng thuật toán LP
    "S4. Xanh hóa (Green Transformation)": {"I": 0.15, "D": 0.25, "AI": 0.25, "H": 0.35},
    "S5. Khủng hoảng (Crisis)": {"I": 0.40, "D": 0.30, "AI": 0.10, "H": 0.20} # Cơ sở nhưng chịu Shock
}

def optimize_s3_allocation(budget):
    """Mô phỏng bài toán phân bổ công bằng vùng miền (M4)"""
    prob = pulp.LpProblem("S3_Optimal", pulp.LpMaximize)
    variables = ['I', 'D', 'AI', 'H']
    x = pulp.LpVariable.dicts("x", variables, lowBound=0, upBound=budget)
    beta = {'I': 1.05, 'D': 1.15, 'AI': 1.30, 'H': 0.95}
    prob += pulp.lpSum([beta[j] * x[j] for j in variables])
    prob += pulp.lpSum([x[j] for j in variables]) == budget
    
    # Cân bằng: mỗi hạng mục nhận ít nhất 20% ngân sách để đảm bảo lan tỏa đều
    for j in variables:
        prob += x[j] >= 0.20 * budget
        
    prob.solve(pulp.PULP_CBC_CMD(msg=0))
    return {j: x[j].value() / budget for j in variables}

def run_simulation(sc_name, budget, allocation, params, gdp_base=430.0, years=6):
    """Mô phỏng các chỉ số KPI tích hợp từ 6 mô-đun cốt lõi của AIDEOM-VN"""
    I = allocation.get("I", 0) * budget
    D = allocation.get("D", 0) * budget
    AI = allocation.get("AI", 0) * budget
    H = allocation.get("H", 0) * budget
    
    # 1. Tăng trưởng GDP 2030 (Module 1 - Cobb Douglas)
    shock_penalty = 1.0
    if "Khủng hoảng" in sc_name:
        shock_penalty = 1.0 - (params["crisis_shock"] / 100)
        
    growth_boost = (I**0.33 * D**0.10 * AI**0.08 * H**0.07) / 100
    avg_growth_rate = (0.06 + growth_boost * 0.005) * shock_penalty
    gdp_2030 = gdp_base * (1 + avg_growth_rate)**years
    
    # 2. NetJob (Module 9 - Mô phỏng lao động)
    auto_risk_factor = params["automation_risk"] / 100
    displaced = AI * 3.5 * auto_risk_factor
    upgrade = H * 3.0 
    newjob = D * 1.5 + I * 1.0 + AI * 0.5
    netjob = newjob + upgrade - displaced
    
    # 3. Phát thải & Xanh hóa (Module 7 - Pareto)
    green_eff = params["green_tech_efficiency"] / 100
    if "Xanh hóa" in sc_name:
        green_eff *= 1.5 # Boost cho kịch bản xanh
    emissions = (I * 0.4 + AI * 0.6) * (1 - green_eff)
    green_index = 100 - emissions # Càng cao càng tốt
    
    # 4. Rủi ro Cyber & Xã hội (Module 10, 11)
    cyber_risk = (D * 0.8 + AI * 1.2) / (H * 0.5 + 1)
    social_risk = max(0, displaced - upgrade) / budget * 100
    
    # 5. Bao trùm vùng miền (Module 4)
    inclusive_score = (H * 0.5 + I * 0.5) / budget * 100
    if "Cân bằng vùng" in sc_name:
        inclusive_score += 15
        
    return {
        "GDP 2030 (tỷ USD)": gdp_2030,
        "Tăng trưởng TB (%)": avg_growth_rate * 100,
        "NetJob (Nghìn)": netjob,
        "Chỉ số Xanh (Index)": green_index,
        "Bao trùm vùng (Điểm)": min(100, inclusive_score),
        "Rủi ro Cyber (Index)": cyber_risk,
        "Rủi ro Xã hội (Index)": social_risk
    }

def run():
    st.header("🏆 Bài 12: Đồ án tích hợp AIDEOM-VN")
    st.markdown("""
    **Hệ thống phân tích chính sách kinh tế hoàn chỉnh:** Tích hợp 6 mô-đun lõi: Sản xuất (M1), Phân bổ & Công bằng vùng (M2-M4), Đa mục tiêu (M7), Động học (M8), Lao động (M9) và Rủi ro/RL (M10-M11).
    """)

    # ── PARAMS ───────────────────────────────────────────────────────
    st.sidebar.markdown("### ⚙️ Tham số Vĩ mô & Cú sốc")
    budget = st.sidebar.number_input("Tổng ngân sách đầu tư (tỷ USD)", 10.0, 100.0, 30.0, 5.0)
    gdp_2024 = 430.0 # Tỷ USD
    
    crisis_shock = st.sidebar.slider("S5. Mức độ suy giảm do Khủng hoảng (%)", 1.0, 15.0, 5.0, 1.0)
    green_tech_efficiency = st.sidebar.slider("S4. Hiệu suất Công nghệ Xanh (%)", 10.0, 80.0, 30.0, 5.0)
    automation_risk = st.sidebar.slider("S2. Hệ số rủi ro Tự động hóa (%)", 20.0, 100.0, 50.0, 5.0)
    
    st.sidebar.markdown("### 🎛️ Chế độ Hộp cát (Custom Sandbox)")
    st.sidebar.caption("Tạo Kịch bản S6 của riêng bạn:")
    s6_i = st.sidebar.slider("S6. Hạ tầng (I) %", 0, 100, 25, 5)
    s6_d = st.sidebar.slider("S6. Dữ liệu (D) %", 0, 100, 25, 5)
    s6_ai = st.sidebar.slider("S6. AI %", 0, 100, 25, 5)
    s6_h = st.sidebar.slider("S6. Nhân lực (H) %", 0, 100, 25, 5)
    
    s6_tot = s6_i + s6_d + s6_ai + s6_h
    if s6_tot == 0: s6_tot = 1
    SCENARIOS_DEF["S6. Custom (Tùy chỉnh)"] = {
        "I": s6_i / s6_tot, "D": s6_d / s6_tot, "AI": s6_ai / s6_tot, "H": s6_h / s6_tot
    }
    
    params = {
        "crisis_shock": crisis_shock,
        "green_tech_efficiency": green_tech_efficiency,
        "automation_risk": automation_risk
    }
    
    # Cập nhật cấu hình S3
    SCENARIOS_DEF["S3. Cân bằng vùng (Regional Balance)"] = optimize_s3_allocation(budget)

    # ── RUN SIMULATION ─────────────────────────────────────────────
    results = {}
    with st.spinner("Đang chạy mô phỏng AIDEOM-VN trên 5 kịch bản..."):
        for sc_name, alloc in SCENARIOS_DEF.items():
            results[sc_name] = run_simulation(sc_name, budget, alloc, params, gdp_base=gdp_2024, years=6)

    # ── COMPOSITE INDEX & EXECUTIVE SUMMARY ───────────────────────
    kpi_df = pd.DataFrame(results).T.reset_index()
    kpi_df.rename(columns={"index": "Kịch bản"}, inplace=True)
    
    # Chuẩn hóa Max-Min để tính AIDEOM-VN Index (Điểm tổng hợp 0-100)
    for col in ["GDP 2030 (tỷ USD)", "NetJob (Nghìn)", "Chỉ số Xanh (Index)", "Bao trùm vùng (Điểm)"]:
        kpi_df[f"{col}_norm"] = (kpi_df[col] - kpi_df[col].min()) / (kpi_df[col].max() - kpi_df[col].min() + 1e-9)
        
    for col in ["Rủi ro Cyber (Index)", "Rủi ro Xã hội (Index)"]:
        kpi_df[f"{col}_norm"] = (kpi_df[col].max() - kpi_df[col]) / (kpi_df[col].max() - kpi_df[col].min() + 1e-9) # Rủi ro thấp -> Điểm cao
        
    kpi_df["AIDEOM-VN Index"] = (
        kpi_df["GDP 2030 (tỷ USD)_norm"] * 0.3 + 
        kpi_df["NetJob (Nghìn)_norm"] * 0.2 + 
        kpi_df["Chỉ số Xanh (Index)_norm"] * 0.15 + 
        kpi_df["Bao trùm vùng (Điểm)_norm"] * 0.15 + 
        kpi_df["Rủi ro Cyber (Index)_norm"] * 0.1 + 
        kpi_df["Rủi ro Xã hội (Index)_norm"] * 0.1
    ) * 100
    
    best_scenario = kpi_df.loc[kpi_df["AIDEOM-VN Index"].idxmax()]
    base_scenario = kpi_df[kpi_df["Kịch bản"] == "S1. Cơ sở (Baseline)"].iloc[0]
    
    st.markdown("### 🌟 Executive Summary: Kịch bản Tối ưu nhất (AIDEOM-VN Index)")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Kịch bản Vô địch", best_scenario["Kịch bản"].split(".")[0], f"Điểm: {best_scenario['AIDEOM-VN Index']:.1f}/100")
    col2.metric("GDP 2030 (tỷ USD)", f"{best_scenario['GDP 2030 (tỷ USD)']:.1f}", f"{best_scenario['GDP 2030 (tỷ USD)'] - base_scenario['GDP 2030 (tỷ USD)']:.1f} so với Cơ sở")
    col3.metric("NetJob (Nghìn việc)", f"{best_scenario['NetJob (Nghìn)']:.1f}", f"{best_scenario['NetJob (Nghìn)'] - base_scenario['NetJob (Nghìn)']:.1f} so với Cơ sở")
    col4.metric("Tốc độ Tăng trưởng TB", f"{best_scenario['Tăng trưởng TB (%)']:.2f}%", f"{best_scenario['Tăng trưởng TB (%)'] - base_scenario['Tăng trưởng TB (%)']:.2f}% so với Cơ sở")
    st.divider()

    # ── TABS ───────────────────────────────────────────────────────
    tabs = st.tabs(["🏗️ Kiến trúc Hệ thống", "📊 Bảng xếp hạng KPI", "🗺️ Phân bổ Nguồn lực", "🕸️ Kịch bản so sánh", "⚠️ Cảnh báo Rủi ro", "🌪️ Phân tích Độ nhạy", "🎲 Monte Carlo"])

    with tabs[0]:
        st.markdown("### Sơ đồ Luồng dữ liệu (Data Pipeline Architecture)")
        st.markdown("""
        ```mermaid
        graph TD
            A[Dữ liệu Vĩ mô & Ngành] --> B(M1. Sản xuất Cobb-Douglas)
            A --> C(M4. LP Phân bổ Vùng)
            A --> D(M9. NetJob Lao động)
            B --> E{M12. Đồ án Tích hợp}
            C --> E
            D --> E
            F(M7. Đa mục tiêu Xanh hóa) --> E
            G(M10. Rủi ro & Stochastic) --> E
            
            E --> S1[S1. Cơ sở]
            E --> S2[S2. Đột phá AI]
            E --> S3[S3. Cân bằng Vùng]
            E --> S4[S4. Xanh hóa]
            E --> S5[S5. Khủng hoảng]
        ```
        """)
        st.info("💡 **Ghi chú:** Đồ án tổng hợp tự động trích xuất các quy tắc toán học (Heuristics) từ 6 mô-đun trước đó để đưa vào hàm mô phỏng KPI chung.")

    with tabs[1]:
        st.markdown("### 📋 Bảng xếp hạng KPI toàn diện (Bao gồm S6 Custom)")
        
        display_cols = ["Kịch bản", "AIDEOM-VN Index", "GDP 2030 (tỷ USD)", "Tăng trưởng TB (%)", "NetJob (Nghìn)", "Chỉ số Xanh (Index)", "Bao trùm vùng (Điểm)", "Rủi ro Cyber (Index)", "Rủi ro Xã hội (Index)"]
        
        st.dataframe(
            kpi_df[display_cols].sort_values("AIDEOM-VN Index", ascending=False).style
            .background_gradient(subset=["AIDEOM-VN Index"], cmap="YlOrBr")
            .highlight_max(subset=["GDP 2030 (tỷ USD)", "Tăng trưởng TB (%)", "NetJob (Nghìn)", "Chỉ số Xanh (Index)", "Bao trùm vùng (Điểm)"], color="#1e3a2e")
            .highlight_min(subset=["Rủi ro Cyber (Index)", "Rủi ro Xã hội (Index)"], color="#1e3a2e")
            .format(precision=1),
            use_container_width=True, hide_index=True
        )

        fig_gdp = go.Figure(go.Bar(
            x=kpi_df["Kịch bản"], y=kpi_df["GDP 2030 (tỷ USD)"],
            marker_color=[COLORS["muted"], COLORS["accent"], COLORS["warning"], COLORS["success"], COLORS["danger"]],
            text=kpi_df["GDP 2030 (tỷ USD)"].round(1), textposition='auto'
        ))
        fig_gdp.update_layout(
            title="Dự báo Quy mô GDP năm 2030",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e2e8f0"), height=400, yaxis_title="Tỷ USD"
        )
        st.plotly_chart(fig_gdp, use_container_width=True)

    with tabs[2]:
        st.markdown("### 💰 Cơ cấu phân bổ ngân sách")
        alloc_data = []
        for sc_name, alloc in SCENARIOS_DEF.items():
            alloc_data.append({
                "Kịch bản": sc_name,
                "I (Hạ tầng)": alloc["I"],
                "D (Dữ liệu)": alloc["D"],
                "AI (Trí tuệ Nhân tạo)": alloc["AI"],
                "H (Nhân lực)": alloc["H"],
            })
        df_alloc = pd.DataFrame(alloc_data)
        
        fig_alloc = go.Figure()
        for i, col in enumerate(['I', 'D', 'AI', 'H']):
            fig_alloc.add_trace(go.Bar(
                x=df_alloc["Kịch bản"], y=df_alloc[f"{col} (Hạ tầng)" if col=='I' else f"{col} (Dữ liệu)" if col=='D' else f"{col} (Trí tuệ Nhân tạo)" if col=='AI' else f"{col} (Nhân lực)"],
                name=col, marker_color=["#3b82f6", "#8b5cf6", "#ec4899", "#10b981"][i]
            ))
            
        fig_alloc.update_layout(
            barmode="stack", title="Tỷ trọng phân bổ nguồn lực (1.0 = 100%)",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e2e8f0"), height=400
        )
        st.plotly_chart(fig_alloc, use_container_width=True)

    with tabs[3]:
        st.markdown("### 🕸️ Hồ sơ đa chiều (Radar Chart)")
        radar_cats = ["Tăng trưởng GDP", "Việc làm (NetJob)", "Bao trùm vùng", "Xanh hóa", "An sinh XH"]
        radar_vals = {}
        
        # Chuẩn hóa dữ liệu cho Radar (0-1)
        max_gdp = kpi_df["GDP 2030 (tỷ USD)"].max()
        max_job = kpi_df["NetJob (Nghìn)"].max()
        max_inc = kpi_df["Bao trùm vùng (Điểm)"].max()
        max_gre = kpi_df["Chỉ số Xanh (Index)"].max()
        max_soc = max(0.1, kpi_df["Rủi ro Xã hội (Index)"].max())
        
        for sc_name, res in results.items():
            radar_vals[sc_name] = [
                res["GDP 2030 (tỷ USD)"] / max_gdp,
                res["NetJob (Nghìn)"] / max_job,
                res["Bao trùm vùng (Điểm)"] / max_inc,
                res["Chỉ số Xanh (Index)"] / max_gre,
                1 - (res["Rủi ro Xã hội (Index)"] / max_soc), # Đảo ngược: điểm cao = an toàn
            ]

        fig_r = radar_chart(radar_cats, radar_vals, title="So sánh Trade-offs 5 kịch bản")
        st.plotly_chart(fig_r, use_container_width=True)

    with tabs[4]:
        st.markdown("### ⚠️ Phân tích Rủi ro & Tác động Cú sốc")
        
        fig_risk = go.Figure()
        fig_risk.add_trace(go.Scatter(
            x=kpi_df["Rủi ro Cyber (Index)"], 
            y=kpi_df["Rủi ro Xã hội (Index)"],
            mode='markers+text',
            text=kpi_df["Kịch bản"],
            textposition="top center",
            marker=dict(size=20, color=kpi_df["Tăng trưởng TB (%)"], colorscale='Viridis', showscale=True)
        ))
        fig_risk.update_layout(
            title="Ma trận Rủi ro (Bong bóng màu thể hiện Tốc độ tăng trưởng)",
            xaxis_title="Rủi ro An ninh mạng (Cyber Risk)",
            yaxis_title="Rủi ro Xã hội (Thất nghiệp cơ cấu)",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e2e8f0"), height=500
        )
        st.plotly_chart(fig_risk, use_container_width=True)

    with tabs[5]:
        st.markdown("### 🌪️ Biểu đồ Tornado (Phân tích Độ nhạy)")
        st.caption("Mức độ tác động của các tham số đầu vào đến Quy mô GDP năm 2030 (Kịch bản S1. Cơ sở)")
        
        # Base GDP for S1
        base_gdp = results["S1. Cơ sở"]["GDP 2030 (tỷ USD)"]
        
        # Parameters to test (+10% and -10%)
        test_params = [
            ("Tỷ lệ Rủi ro Tự động hóa", "automation_risk"),
            ("Hiệu suất Xanh hóa", "green_tech_efficiency"),
            ("Mức độ Khủng hoảng", "crisis_shock")
        ]
        
        tornado_data = []
        for name, key in test_params:
            # Low scenario (-10%)
            params_low = params.copy()
            params_low[key] = params_low[key] * 0.9
            res_low = run_simulation("S1. Cơ sở", budget, SCENARIOS_DEF["S1. Cơ sở"], params_low, gdp_2024, 6)
            
            # High scenario (+10%)
            params_high = params.copy()
            params_high[key] = params_high[key] * 1.1
            res_high = run_simulation("S1. Cơ sở", budget, SCENARIOS_DEF["S1. Cơ sở"], params_high, gdp_2024, 6)
            
            diff_low = res_low["GDP 2030 (tỷ USD)"] - base_gdp
            diff_high = res_high["GDP 2030 (tỷ USD)"] - base_gdp
            
            tornado_data.append({
                "Parameter": name,
                "Low (-10%)": diff_low,
                "High (+10%)": diff_high
            })
            
        fig_tor = go.Figure()
        fig_tor.add_trace(go.Bar(
            y=[d["Parameter"] for d in tornado_data],
            x=[d["Low (-10%)"] for d in tornado_data],
            name="Giảm 10%", orientation='h', marker_color=COLORS["danger"]
        ))
        fig_tor.add_trace(go.Bar(
            y=[d["Parameter"] for d in tornado_data],
            x=[d["High (+10%)"] for d in tornado_data],
            name="Tăng 10%", orientation='h', marker_color=COLORS["success"]
        ))
        
        fig_tor.update_layout(
            barmode='relative',
            title="Tornado Chart - Thay đổi GDP 2030 (Tỷ USD)",
            yaxis=dict(autorange="reversed"),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e2e8f0"), height=350,
            xaxis_title="Thay đổi GDP (Tỷ USD)"
        )
        st.plotly_chart(fig_tor, use_container_width=True)

    with tabs[6]:
        st.markdown("### 🎲 Mô phỏng Monte Carlo: Rủi ro Khủng hoảng")
        st.caption("Mô phỏng 200 quỹ đạo ngẫu nhiên của GDP dựa trên phân phối rủi ro Khủng hoảng (Crisis Shock) quanh Kịch bản S1.")
        
        np.random.seed(42)
        n_sim = 200
        # Tạo 200 giá trị random shock với trung bình là crisis_shock, std = 3.0
        shocks = np.random.normal(loc=crisis_shock, scale=3.0, size=n_sim)
        shocks = np.clip(shocks, 0, 30) # Cắt bỏ các giá trị phi lý
        
        # Mô phỏng nhanh từng năm
        mc_years = np.arange(2024, 2031)
        mc_gdp_paths = np.zeros((n_sim, len(mc_years)))
        mc_gdp_paths[:, 0] = gdp_2024
        
        alloc_s1 = SCENARIOS_DEF["S1. Cơ sở (Baseline)"]
        growth_boost = (alloc_s1["I"]**0.33 * alloc_s1["D"]**0.10 * alloc_s1["AI"]**0.08 * alloc_s1["H"]**0.07) / 100
        
        for i in range(n_sim):
            shock_penalty = 1.0 - (shocks[i] / 100)
            avg_gr = (0.06 + growth_boost * 0.005) * shock_penalty
            for y_idx in range(1, len(mc_years)):
                mc_gdp_paths[i, y_idx] = mc_gdp_paths[i, y_idx-1] * (1 + avg_gr)
                
        fig_mc = go.Figure()
        # Vẽ các đường nhạt
        for i in range(n_sim):
            fig_mc.add_trace(go.Scatter(x=mc_years, y=mc_gdp_paths[i], mode='lines', line=dict(color='rgba(99, 102, 241, 0.05)'), showlegend=False))
            
        # Tính P10, P50, P90
        p10 = np.percentile(mc_gdp_paths, 10, axis=0)
        p50 = np.percentile(mc_gdp_paths, 50, axis=0)
        p90 = np.percentile(mc_gdp_paths, 90, axis=0)
        
        fig_mc.add_trace(go.Scatter(x=mc_years, y=p90, mode='lines', name='P90 (Lạc quan)', line=dict(color=COLORS['success'], width=2, dash='dash')))
        fig_mc.add_trace(go.Scatter(x=mc_years, y=p50, mode='lines', name='P50 (Trung vị)', line=dict(color=COLORS['accent'], width=3)))
        fig_mc.add_trace(go.Scatter(x=mc_years, y=p10, mode='lines', name='P10 (Bi quan)', line=dict(color=COLORS['danger'], width=2, dash='dash')))
        
        fig_mc.update_layout(
            title="Fan Chart - Dải tin cậy của GDP 2030 dưới áp lực Cú sốc Ngẫu nhiên",
            xaxis_title="Năm", yaxis_title="GDP (Tỷ USD)",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e2e8f0"), height=450, hovermode='x unified'
        )
        st.plotly_chart(fig_mc, use_container_width=True)

    # ── AI AGENT ──────────────────────────────────────────────────────
    st.divider()
    with st.expander("💬 Thảo luận Chính sách & Báo cáo", expanded=True):
        st.markdown("""
        **Yêu cầu Đồ án:**
        1. Dựa trên Bảng KPI, kịch bản nào mang lại quy mô GDP cao nhất vào 2030? Kịch bản nào giải quyết tốt nhất bài toán việc làm ròng (NetJob)?
        2. Phân tích sự đánh đổi (Trade-off) giữa tăng trưởng đột phá (Kịch bản S2: Đột phá AI) và an sinh xã hội, rủi ro tự động hóa.
        3. Khuyến nghị chiến lược dài hạn cho Việt Nam để đạt được mục tiêu kép: vừa bắt kịp xu hướng AI, vừa phát triển bao trùm, xanh hóa và bền vững (như Kịch bản S3 hoặc S4).
        """)

        
    best_gdp = kpi_df.loc[kpi_df["GDP 2030 (tỷ USD)"].idxmax()]
    best_job = kpi_df.loc[kpi_df["NetJob (Nghìn)"].idxmax()]
        
    prompt = f"""
    Dựa trên kết quả chạy mô hình Đồ án AIDEOM-VN với ngân sách {budget} tỷ USD:
    - Kịch bản GDP cao nhất: {best_gdp['Kịch bản']} đạt {best_gdp['GDP 2030 (tỷ USD)']:,.1f} tỷ USD.
    - Kịch bản Việc làm tốt nhất: {best_job['Kịch bản']} tạo ra {best_job['NetJob (Nghìn)']:,.1f} nghìn NetJob.
    - Kịch bản S2 (Đột phá AI) có rủi ro Cyber cao nhất ({results['S2. Đột phá AI (AI-Centric)']['Rủi ro Cyber (Index)']:,.1f}) và rủi ro Xã hội ({results['S2. Đột phá AI (AI-Centric)']['Rủi ro Xã hội (Index)']:,.1f}).
    - Kịch bản S3 (Cân bằng vùng) có tỷ lệ: I={SCENARIOS_DEF['S3. Cân bằng vùng (Regional Balance)']['I']:.2f}, D={SCENARIOS_DEF['S3. Cân bằng vùng (Regional Balance)']['D']:.2f}, AI={SCENARIOS_DEF['S3. Cân bằng vùng (Regional Balance)']['AI']:.2f}, H={SCENARIOS_DEF['S3. Cân bằng vùng (Regional Balance)']['H']:.2f}.
        
    Hãy đóng vai chuyên gia kinh tế trình bày tóm tắt (3 đoạn) trả lời 3 câu hỏi thảo luận trên, đề xuất hướng đi phù hợp nhất cho Việt Nam.
    """
    render_ai_panel("Đồ án Tổng hợp AIDEOM-VN", prompt)
