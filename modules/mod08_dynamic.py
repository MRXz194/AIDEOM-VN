"""
modules/mod08_dynamic.py
Bài 8: Tối ưu động phân bổ liên thời gian 2026-2035
"""
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from scipy.optimize import minimize
from core import render_ai_panel, COLORS

def run():
    st.header("⏳ Bài 8: Tối Ưu Động Phân Bổ Nguồn Lực (2026-2035)")
    st.markdown("""
    **Mô hình Tối ưu Động Liên thời gian (Dynamic Programming / NLP)**
    - Mục tiêu: Tối đa hóa tổng phúc lợi xã hội $\\sum \\rho^t \\ln(C_t)$.
    - Biến quyết định (40 biến): Mức đầu tư hàng năm $I_K, I_D, I_{AI}, I_H$.
    - Ràng buộc: $C_t + I_{K,t} + I_{D,t} + I_{AI,t} + I_{H,t} \\le Y_t$.
    - Động học: Tích lũy vốn ($K, D, AI, H$) và Năng suất nhân tố tổng hợp (TFP $A_t$) nội sinh.
    """)

    # Tham số
    T = 10
    years = np.arange(2026, 2036)
    delta_K, delta_D, delta_AI = 0.05, 0.12, 0.15
    theta_H, mu = 0.8, 0.02
    phi1, phi2, phi3 = 0.003, 0.002, 0.004
    rho = 0.97
    
    # Điều kiện ban đầu
    K0 = 27500.0
    L0 = 53.9
    D0 = 20.3
    AI0 = 86.0
    H0 = 30.0
    # Tune A0 to get a reasonable Y0 (around 10000)
    # Y = A * K^0.33 * L^0.42 * D^0.10 * AI^0.08 * H^0.07
    prod_factors = (K0**0.33) * (L0**0.42) * (D0**0.10) * (AI0**0.08) * (H0**0.07)
    A0 = 10000.0 / prod_factors  # Y0 = 10000
    
    def simulate_economy(I_flat, shock_year=None, shock_pct=0.08):
        """Simulate the economy given a flat array of investments (size 4*T)"""
        I_K = I_flat[0:T]
        I_D = I_flat[T:2*T]
        I_AI = I_flat[2*T:3*T]
        I_H = I_flat[3*T:4*T]
        
        K, D, AI, H, A = np.zeros(T), np.zeros(T), np.zeros(T), np.zeros(T), np.zeros(T)
        Y, C = np.zeros(T), np.zeros(T)
        
        # Initial state
        k, d, ai, h, a = K0, D0, AI0, H0, A0
        
        for t in range(T):
            K[t], D[t], AI[t], H[t], A[t] = k, d, ai, h, a
            Y[t] = a * (k**0.33) * (L0**0.42) * (d**0.10) * (ai**0.08) * (h**0.07)
            
            # Áp dụng cú sốc (Yagi 2024 / Khủng hoảng)
            if shock_year is not None and (2026 + t) == shock_year:
                Y[t] *= (1 - shock_pct)
                
            C[t] = Y[t] - I_K[t] - I_D[t] - I_AI[t] - I_H[t]
            
            # Tránh lỗi log âm
            if C[t] < 1e-3: C[t] = 1e-3
                
            # Cập nhật trạng thái cho năm sau
            if t < T - 1:
                k = (1 - delta_K)*k + I_K[t]
                d = (1 - delta_D)*d + I_D[t]
                ai = (1 - delta_AI)*ai + I_AI[t]
                h = h + theta_H*I_H[t] - mu*h
                a = a * (1 + phi1*D[t] + phi2*AI[t] + phi3*H[t])
                
        welfare = np.sum((rho**np.arange(T)) * np.log(C))
        return welfare, Y, C, K, D, AI, H, A

    def objective(I_flat, shock_year=None):
        welfare, _, _, _, _, _, _, _ = simulate_economy(I_flat, shock_year)
        return -welfare  # Minimize negative welfare

    def constraint(I_flat, shock_year=None):
        # Y - I >= 0.1 * Y  => C >= 0.1 Y (Tiết kiệm tối đa 90% GDP)
        _, Y, C, _, _, _, _, _ = simulate_economy(I_flat, shock_year)
        return C - 0.1 * Y

    # ── SIDEBAR PARAMS ───────────────────────────────────────────────────────
    st.sidebar.markdown("### ⚙️ Kịch bản Cú sốc")
    enable_shock = st.sidebar.checkbox("Kích hoạt Khủng hoảng (Năm 2028 giảm 8% Y)", value=False)
    shock_yr = 2028 if enable_shock else None
    
    st.sidebar.markdown("### 🔍 Phương pháp Khởi tạo")
    init_strategy = st.sidebar.selectbox("Chiến lược cơ sở:", ["Trải đều (Evenly)", "Dồn vốn đầu kỳ (Front-loaded)"])

    # Xây dựng initial guess
    # Y_avg khoảng 12000, giả sử đầu tư tổng cộng 30% GDP = 3600 mỗi năm.
    # K: 1500, D: 800, AI: 800, H: 500
    I0 = np.zeros(4 * T)
    if init_strategy == "Trải đều (Evenly)":
        I0[0:T] = 1500
        I0[T:2*T] = 800
        I0[2*T:3*T] = 800
        I0[3*T:4*T] = 500
    else: # Front-loaded
        weights = np.linspace(1.5, 0.5, T) # Nặng đầu kỳ, nhẹ cuối kỳ
        I0[0:T] = 1500 * weights
        I0[T:2*T] = 800 * weights
        I0[2*T:3*T] = 800 * weights
        I0[3*T:4*T] = 500 * weights

    # Tự động chạy tối ưu hóa lần đầu hoặc khi đổi tham số trong sidebar
    params_key = f"dp_params_{enable_shock}_{init_strategy}"
    
    if "dp_res" not in st.session_state or st.session_state.get("dp_params_key") != params_key:
        with st.spinner("Đang giải bài toán NLP 40 biến với ràng buộc động học..."):
            bounds = [(100, 10000) for _ in range(4 * T)] # Tối thiểu 100 tỷ để tránh số 0 do tác động cận biên cuối kỳ
            cons = {'type': 'ineq', 'fun': lambda x: constraint(x, shock_yr)}
            
            res = minimize(
                objective, I0, args=(shock_yr,),
                method='SLSQP', bounds=bounds, constraints=cons,
                options={'maxiter': 200, 'disp': False, 'ftol': 1e-4}
            )
            
            st.session_state["dp_res"] = res
            st.session_state["I0"] = I0
            st.session_state["shock_yr"] = shock_yr
            st.session_state["dp_params_key"] = params_key

    res = st.session_state["dp_res"]
    I0_used = st.session_state["I0"]
    shock_yr_used = st.session_state["shock_yr"]
    
    # Lấy quỹ đạo
    w0, Y0_traj, C0_traj, K0_traj, D0_traj, AI0_traj, H0_traj, A0_traj = simulate_economy(I0_used, shock_yr_used)
    w_opt, Y_opt, C_opt, K_opt, D_opt, AI_opt, H_opt, A_opt = simulate_economy(res.x, shock_yr_used)

    I_K_opt = res.x[0:T]
    I_D_opt = res.x[T:2*T]
    I_AI_opt = res.x[2*T:3*T]
    I_H_opt = res.x[3*T:4*T]

    tabs = st.tabs(["📈 Quỹ đạo Vĩ mô (Y, C, A)", "💰 Phân bổ Đầu tư", "⚖️ So sánh Chiến lược"])

    with tabs[0]:
        st.markdown("### Quỹ đạo Sản lượng (Y) và Tiêu dùng (C) 10 năm")
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=years, y=Y_opt, name="Sản lượng Y (Tối ưu)", line=dict(color=COLORS["success"], width=3)))
        fig.add_trace(go.Scatter(x=years, y=C_opt, name="Tiêu dùng C (Tối ưu)", line=dict(color=COLORS["primary"], width=3)))
        
        if shock_yr_used:
            fig.add_vline(x=shock_yr_used, line_width=2, line_dash="dash", line_color=COLORS["danger"], 
                          annotation_text="Cú sốc Khủng hoảng (Y giảm 8%)", annotation_position="top right")

        fig.update_layout(
            title="Quỹ đạo Y và C (2026-2035)",
            xaxis_title="Năm", yaxis_title="Tỷ USD",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e2e8f0"), height=400,
            hovermode="x unified"
        )
        st.plotly_chart(fig, use_container_width=True)
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Tốc độ tăng trưởng TFP (A) trung bình", f"{((A_opt[-1]/A_opt[0])**(1/10) - 1)*100:.2f}%/năm")
        with col2:
            st.metric("Tốc độ tăng trưởng Y trung bình", f"{((Y_opt[-1]/Y_opt[0])**(1/10) - 1)*100:.2f}%/năm")

    with tabs[1]:
        st.markdown("### Cơ cấu Phân bổ Đầu tư theo thời gian (Area Chart)")
        
        fig_area = go.Figure()
        fig_area.add_trace(go.Scatter(x=years, y=I_K_opt, name="Đầu tư Vật chất (K)", stackgroup='one', fillcolor="#3b82f6"))
        fig_area.add_trace(go.Scatter(x=years, y=I_H_opt, name="Vốn Nhân lực (H)", stackgroup='one', fillcolor="#10b981"))
        fig_area.add_trace(go.Scatter(x=years, y=I_D_opt, name="Hạ tầng Số (D)", stackgroup='one', fillcolor="#8b5cf6"))
        fig_area.add_trace(go.Scatter(x=years, y=I_AI_opt, name="Năng lực AI (AI)", stackgroup='one', fillcolor="#ec4899"))
        
        fig_area.update_layout(
            title="Tỷ trọng Phân bổ vốn lũy kế (Area Chart)",
            xaxis_title="Năm", yaxis_title="Đầu tư (Tỷ USD)",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e2e8f0"), height=400,
            hovermode="x unified"
        )
        st.plotly_chart(fig_area, use_container_width=True)
        
        # NÂNG CẤP SÁNG TẠO: ANIMATED BAR CHART
        st.markdown("#### 🎬 Mô phỏng Động: Dịch chuyển Dòng vốn từng năm")
        anim_data = []
        for i, y in enumerate(years):
            anim_data.append({"Năm": y, "Hạng mục": "Vật chất (K)", "Vốn": I_K_opt[i]})
            anim_data.append({"Năm": y, "Hạng mục": "Nhân lực (H)", "Vốn": I_H_opt[i]})
            anim_data.append({"Năm": y, "Hạng mục": "Hạ tầng Số (D)", "Vốn": I_D_opt[i]})
            anim_data.append({"Năm": y, "Hạng mục": "Năng lực AI (AI)", "Vốn": I_AI_opt[i]})
        
        df_anim = pd.DataFrame(anim_data)
        fig_anim = px.bar(
            df_anim, x="Hạng mục", y="Vốn", color="Hạng mục",
            animation_frame="Năm", range_y=[0, max(res.x)*1.1],
            color_discrete_map={
                "Vật chất (K)": "#3b82f6", "Nhân lực (H)": "#10b981",
                "Hạ tầng Số (D)": "#8b5cf6", "Năng lực AI (AI)": "#ec4899"
            }
        )
        fig_anim.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e2e8f0"), height=500
        )
        # Fix animation buttons styling
        fig_anim.layout.updatemenus[0].buttons[0].args[1]['frame']['duration'] = 800
        st.plotly_chart(fig_anim, use_container_width=True)

    with tabs[2]:
        st.markdown("### So sánh: Tối ưu NLP vs Chiến lược cơ sở")
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Welfare Tổng (Tối ưu)", f"{w_opt:,.2f}")
        with col2:
            st.metric(f"Welfare Tổng ({init_strategy})", f"{w0:,.2f}", f"{w_opt - w0:,.2f}")
            
        fig_cmp = go.Figure()
        fig_cmp.add_trace(go.Scatter(x=years, y=Y_opt, name="Y (Tối ưu NLP)", line=dict(color=COLORS["success"])))
        fig_cmp.add_trace(go.Scatter(x=years, y=Y0_traj, name=f"Y ({init_strategy})", line=dict(color=COLORS["muted"], dash="dash")))
        fig_cmp.update_layout(
            title="Sản lượng Y: Tối ưu vs Cơ sở",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e2e8f0"), height=350,
        )
        st.plotly_chart(fig_cmp, use_container_width=True)

    # ── DISCUSSION & AI AGENT ─────────────────────────────────────────
    st.divider()
    with st.expander("💬 Câu hỏi thảo luận chính sách", expanded=True):
        st.markdown("""
        **Thảo luận nhóm:**
        1. Phân tích tác động của biến nội sinh TFP ($A_t$): Tại sao mô hình có xu hướng hi sinh tiêu dùng ở những năm đầu để đầu tư mạnh vào D, AI và H?
        2. Nếu xảy ra cú sốc 2028 (giảm 8% Y), mô hình đã điều chỉnh hành vi tiêu dùng (C) và đầu tư (I) như thế nào trong các năm 2029-2030 để phục hồi?
        3. So sánh Front-loaded và Evenly distributed: Tại sao trong dài hạn, chiến lược Front-loaded (dồn lực ban đầu) lại đem lại tổng phúc lợi (Welfare) cao hơn?
        """)

        
    prompt = f"""
    Dựa trên kết quả Tối ưu động phân bổ liên thời gian:
    - Welfare tối ưu NLP: {w_opt:.2f}. Welfare {init_strategy}: {w0:.2f}.
    - Có cú sốc không? {'Có (năm 2028)' if shock_yr_used else 'Không'}
    - Đầu tư trung bình: Vật chất {I_K_opt.mean():.0f}, Nhân lực {I_H_opt.mean():.0f}, Số hóa {I_D_opt.mean():.0f}, AI {I_AI_opt.mean():.0f}.
    - Tăng trưởng TFP nội sinh: {((A_opt[-1]/A_opt[0])**(1/10) - 1)*100:.2f}%/năm.
        
    Hãy trả lời 3 câu hỏi thảo luận. Nhấn mạnh "hiệu ứng lãi kép" của TFP ($A_t$) do đầu tư sớm vào Hạ tầng số và AI. Giải thích cách phương pháp tối ưu động "trải phẳng (smooth)" tiêu dùng khi gặp cú sốc để tối đa hóa hàm Log(C).
    """
    render_ai_panel("Tối ưu Động Phân bổ Nguồn lực", prompt)
