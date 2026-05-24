"""
modules/mod01_production.py
Bài 1: Hàm sản xuất Cobb-Douglas mở rộng với AI và số hóa
Y = A * K^α * L^β * D^γ * AI^δ * H^θ
"""
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from core import load_macro, load_sectors, render_ai_panel, bar_chart, line_chart, COLORS

def run():
    st.header("🏭 Bài 1: Hàm Sản Xuất Cobb-Douglas Mở Rộng")
    st.markdown("""
    **Mô hình**: $Y_t = A_t \cdot K_t^\\alpha \cdot L_t^\\beta \cdot D_t^\\gamma \cdot AI_t^\\delta \cdot H_t^\\theta$
    
    Trong đó: 
    *   **Y**: GDP (nghìn tỷ VND)
    *   **A**: Năng suất nhân tố tổng hợp (TFP)
    *   **K**: Vốn tích lũy (nghìn tỷ VND)
    *   **L**: Lao động (triệu người)
    *   **D**: Tỷ trọng kinh tế số / GDP (%)
    *   **AI**: Số doanh nghiệp công nghệ số (nghìn DN)
    *   **H**: Tỷ lệ lao động qua đào tạo (%)
    """)

    # ── SIDEBAR PARAMS ──────────────────────────────────────────────
    st.sidebar.markdown("### ⚙️ Tham số Cobb-Douglas")
    alpha = st.sidebar.slider("α (Vốn K)", 0.1, 0.5, 0.33, 0.01, key="cd_alpha")
    beta  = st.sidebar.slider("β (Lao động L)", 0.1, 0.6, 0.42, 0.01, key="cd_beta")
    gamma = st.sidebar.slider("γ (Kinh tế số D)", 0.01, 0.3, 0.10, 0.01, key="cd_gamma")
    delta = st.sidebar.slider("δ (Năng lực AI)", 0.01, 0.3, 0.08, 0.01, key="cd_delta")
    theta = st.sidebar.slider("θ (Nhân lực số H)", 0.01, 0.3, 0.07, 0.01, key="cd_theta")

    rts = alpha + beta + gamma + delta + theta
    if abs(rts - 1.0) < 0.01:
        st.sidebar.info(f"📌 Tổng hệ số = {rts:.2f} → Lợi suất không đổi theo quy mô")
    elif rts > 1:
        st.sidebar.success(f"📈 Tổng hệ số = {rts:.2f} → Lợi suất tăng theo quy mô")
    else:
        st.sidebar.warning(f"📉 Tổng hệ số = {rts:.2f} → Lợi suất giảm theo quy mô")

    # ── DATA PREP ───────────────────────────────────────────────────
    df = load_macro()
    # Dữ liệu 2020-2025 từ context2.md
    years = np.array([2020, 2021, 2022, 2023, 2024, 2025])
    K = np.array([16500, 17800, 19600, 21300, 23500, 25900])
    L = np.array([53.6, 50.5, 51.7, 52.4, 52.9, 53.4])
    D = np.array([12.0, 12.7, 14.3, 16.5, 18.3, 19.5])
    AI = np.array([55.6, 60.2, 65.4, 67.0, 73.8, 80.1])
    H = np.array([24.1, 26.1, 26.2, 27.0, 28.4, 29.2])
    Y_actual = df['GDP_trillion_VND'].values[:6] # Lấy 6 năm

    # Tính TFP (A_t)
    A_t = Y_actual / (K**alpha * L**beta * D**gamma * AI**delta * H**theta)
    
    # Tính GDP dự báo với TFP trung bình
    A_mean = np.mean(A_t)
    Y_pred = A_mean * (K**alpha * L**beta * D**gamma * AI**delta * H**theta)

    # Tính MAPE
    mape = np.mean(np.abs((Y_actual - Y_pred) / Y_actual)) * 100

    tabs = st.tabs(["📊 Kết quả TFP", "📈 Phân rã Tăng trưởng", "🔮 Dự báo 2030", "🗺️ Bề mặt sản xuất"])

    # ── TAB 1: TFP ─────────────────────────────────────────
    with tabs[0]:
        st.markdown("### Ước lượng Năng suất nhân tố tổng hợp (TFP - $A_t$)")
        col1, col2, col3 = st.columns(3)
        col1.metric("MAPE (Sai số)", f"{mape:.2f} %")
        col2.metric("TFP Trung bình (20-25)", f"{A_mean:.4f}")
        col3.metric("GDP 2025 (Thực vs Dự báo)", f"{Y_actual[-1]:.0f} vs {Y_pred[-1]:.0f}")

        fig_tfp = line_chart(
            years.tolist(),
            {"TFP (A_t)": A_t.tolist(), "TFP Trung bình": [A_mean]*len(years)},
            title="Xu hướng Năng suất nhân tố tổng hợp (TFP) 2020-2025",
            xlabel="Năm", ylabel="Giá trị TFP"
        )
        st.plotly_chart(fig_tfp, use_container_width=True)
        
        res_df = pd.DataFrame({
            "Năm": years,
            "GDP thực (nghìn tỷ)": Y_actual.round(1),
            "GDP dự báo (nghìn tỷ)": Y_pred.round(1),
            "TFP tính toán": A_t.round(4)
        })
        st.dataframe(res_df, use_container_width=True, hide_index=True)

    # ── TAB 2: Growth Accounting ─────────────────────────────────────────
    with tabs[1]:
        st.markdown("### Phân rã đóng góp tăng trưởng (Growth Accounting)")
        st.markdown("Công thức phân rã: $\\Delta \\ln Y_t = \\Delta \\ln A_t + \\alpha \\Delta \\ln K_t + \\dots + \\theta \\Delta \\ln H_t$")
        
        # Log differences
        dY = np.diff(np.log(Y_actual)) * 100
        dA = np.diff(np.log(A_t)) * 100
        dK = alpha * np.diff(np.log(K)) * 100
        dL = beta * np.diff(np.log(L)) * 100
        dD = gamma * np.diff(np.log(D)) * 100
        dAI = delta * np.diff(np.log(AI)) * 100
        dH = theta * np.diff(np.log(H)) * 100
        
        growth_df = pd.DataFrame({
            "Năm": [f"{years[i-1]}-{years[i]}" for i in range(1, len(years))],
            "TFP": dA, "Vốn (K)": dK, "Lao động (L)": dL,
            "Số hóa (D)": dD, "AI": dAI, "Nhân lực số (H)": dH
        })
        
        fig_ga = go.Figure()
        for col in ["TFP", "Vốn (K)", "Lao động (L)", "Số hóa (D)", "AI", "Nhân lực số (H)"]:
            fig_ga.add_trace(go.Bar(
                name=col, x=growth_df["Năm"], y=growth_df[col]
            ))
            
        # Add actual line for historical
        fig_ga.add_trace(go.Scatter(
            x=growth_df["Năm"], y=dY,
            mode='lines+markers', name='Tổng tăng trưởng GDP (%)',
            line=dict(color=COLORS['accent'], width=3, dash='dash')
        ))
            
        fig_ga.update_layout(
            barmode='relative',
            title="Đóng góp của các yếu tố vào Tăng trưởng GDP (%) (2020-2025)",
            xaxis_title="Giai đoạn", yaxis_title="% Điểm phần trăm",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e2e8f0"), height=350
        )
        st.plotly_chart(fig_ga, use_container_width=True)
        
        # ── NÂNG CẤP SÁNG TẠO: WATERFALL CHART 2024-2025 ──
        st.markdown("#### Phân rã Thác nước (Waterfall) cho năm gần nhất (2024-2025)")
        # Get the last row of differences (2024-2025)
        last_dY = dY[-1]
        last_dA = dA[-1]
        last_dK = dK[-1]
        last_dL = dL[-1]
        last_dD = dD[-1]
        last_dAI = dAI[-1]
        last_dH = dH[-1]
        
        fig_wf = go.Figure(go.Waterfall(
            name="2024-2025", orientation="v",
            measure=["relative", "relative", "relative", "relative", "relative", "relative", "total"],
            x=["TFP", "Vốn (K)", "Lao động (L)", "Số hóa (D)", "AI", "Nhân lực (H)", "Tổng Tăng Trưởng"],
            textposition="outside",
            text=[f"{last_dA:.2f}%", f"{last_dK:.2f}%", f"{last_dL:.2f}%", f"{last_dD:.2f}%", f"{last_dAI:.2f}%", f"{last_dH:.2f}%", f"{last_dY:.2f}%"],
            y=[last_dA, last_dK, last_dL, last_dD, last_dAI, last_dH, last_dY],
            connector={"line": {"color": "rgb(63, 63, 63)"}},
            decreasing={"marker": {"color": COLORS['danger']}},
            increasing={"marker": {"color": COLORS['success']}},
            totals={"marker": {"color": COLORS['primary']}}
        ))
        
        fig_wf.update_layout(
            title="Dòng chảy tăng trưởng GDP 2024-2025",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e2e8f0"), height=400
        )
        st.plotly_chart(fig_wf, use_container_width=True)

    # ── TAB 3: Forecast 2030 ───────────────────────────────────────────
    with tabs[2]:
        st.markdown("### Kịch bản Dự báo đến năm 2030")
        st.info("Kịch bản mặc định: Số hóa D lên 30%, AI lên 100k DN, H lên 35%. K & L tăng 6%/năm. TFP tăng 1.2%/năm.")
        
        col1, col2 = st.columns(2)
        target_D = col1.number_input("Mục tiêu Kinh tế số / GDP (%) năm 2030", value=30.0)
        target_AI = col2.number_input("Mục tiêu AI (nghìn DN) năm 2030", value=100.0)
        target_H = col1.number_input("Mục tiêu Nhân lực số (%) năm 2030", value=35.0)
        growth_KL = col2.number_input("Tăng trưởng K, L (%/năm)", value=6.0)
        growth_TFP = col1.number_input("Tăng trưởng TFP (%/năm)", value=1.2)
        
        # Calculate 2030 values
        K_2030 = K[-1] * (1 + growth_KL/100)**5
        L_2030 = L[-1] * (1 + growth_KL/100)**5
        A_2030 = A_t[-1] * (1 + growth_TFP/100)**5
        
        Y_2030 = A_2030 * (K_2030**alpha) * (L_2030**beta) * (target_D**gamma) * (target_AI**delta) * (target_H**theta)
        
        st.metric(label="Dự báo GDP Việt Nam 2030 (nghìn tỷ VND)", value=f"{Y_2030:,.0f}", delta=f"+{(Y_2030/Y_actual[-1] - 1)*100:.1f}% so với 2025")
        
        # Plot trajectory 2020 - 2030
        years_proj = np.append(years, [2030])
        Y_proj = np.append(Y_actual, [Y_2030])
        
        fig_proj = line_chart(
            years_proj.tolist(),
            {"GDP (Lịch sử & Dự báo)": Y_proj.tolist()},
            title="Quỹ đạo GDP Việt Nam đến năm 2030",
            xlabel="Năm", ylabel="GDP (nghìn tỷ VND)"
        )
        # Highlight 2030 point
        fig_proj.add_trace(go.Scatter(
            x=[2030], y=[Y_2030], mode='markers',
            marker=dict(size=12, color=COLORS['success']),
            name="Mục tiêu 2030"
        ))
        st.plotly_chart(fig_proj, use_container_width=True)

    # ── TAB 4: Production surface ─────────────────────────────────────
    with tabs[3]:
        st.markdown("### Bề mặt sản xuất 3D (Tập trung vào Chuyển đổi số & AI)")
        st.markdown("Giữ K, L, H cố định ở mức 2025. Phân tích tác động của Số hóa (D) và năng lực AI lên GDP.")
        
        D_range = np.linspace(15, 35, 50)
        AI_range = np.linspace(50, 150, 50)
        D_grid, AI_grid = np.meshgrid(D_range, AI_range)
        
        Y_grid = A_t[-1] * (K[-1]**alpha) * (L[-1]**beta) * (D_grid**gamma) * (AI_grid**delta) * (H[-1]**theta)
        
        fig3d = go.Figure(go.Surface(
            x=D_range, y=AI_range, z=Y_grid,
            colorscale=[[0, "#0f1117"], [0.5, "#6366f1"], [1, "#06b6d4"]],
            opacity=0.9,
            contours=dict(z=dict(show=True, usecolormap=True, highlightcolor="limegreen", project_z=True))
        ))
        fig3d.update_layout(
            scene=dict(
                xaxis_title="Số hóa (D %)",
                yaxis_title="Năng lực AI (nghìn DN)",
                zaxis_title="GDP (nghìn tỷ)",
                bgcolor="rgba(0,0,0,0)",
            ),
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e2e8f0"),
            title="Bề mặt sản xuất Cobb-Douglas 3D (D & AI)",
            height=600,
            margin=dict(l=0, r=0, b=0, t=40)
        )
        st.plotly_chart(fig3d, use_container_width=True)

    # ── DISCUSSION & AI AGENT ─────────────────────────────────────────
    st.divider()
    with st.expander("💬 Câu hỏi thảo luận chính sách", expanded=True):
        st.markdown("""
        **Thảo luận nhóm:**
        1. TFP của Việt Nam có xu hướng tăng hay giảm trong giai đoạn 2020-2025? Điều đó nói lên gì về chất lượng tăng trưởng?
        2. Trong các yếu tố mới (D, AI, H), yếu tố nào đóng góp nhiều nhất cho tăng trưởng giai đoạn vừa qua qua biểu đồ Phân rã? Vì sao?
        3. Mục tiêu Việt Nam đạt 30% kinh tế số/GDP vào 2030 (QĐ 411/QĐ-TTg) có khả thi không nếu dựa trên mô hình này? Cần những điều kiện (ràng buộc) gì?
        """)


        
    prompt = f"""
    Dựa trên kết quả phân tích hàm sản xuất Cobb-Douglas mở rộng:
    - Hệ số α={alpha}, β={beta}, γ={gamma}, δ={delta}, θ={theta}.
    - MAPE: {mape:.2f}%.
    - Đóng góp vào tăng trưởng (năm gần nhất): TFP: {dA[-1]:.2f}%, Vốn: {dK[-1]:.2f}%, LĐ: {dL[-1]:.2f}%, CĐS: {dD[-1]:.2f}%, AI: {dAI[-1]:.2f}%, H: {dH[-1]:.2f}%.
    - GDP 2030 kỳ vọng: {Y_2030:.0f} nghìn tỷ VND.
        
    Hãy trả lời 3 câu hỏi thảo luận trên, liên hệ trực tiếp với định hướng NQ 57-NQ/TW (Đột phá KH-CN, AI) và QĐ 411/QĐ-TTg (Kinh tế số).
    """
    render_ai_panel("Hàm sản xuất & Tăng trưởng", prompt)

