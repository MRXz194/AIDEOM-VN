"""
modules/mod09_labor_sim.py
Bài 9: Tác động AI tới thị trường lao động Việt Nam (Mô hình NetJob)
"""
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pulp
from core import render_ai_panel, COLORS

def run():
    st.header("👷 Bài 9: Tác Động AI Tới Việc Làm (NetJob Model)")
    st.markdown("""
    **Mô hình Phân bổ Đầu tư Đào tạo lại (Retraining) và Trí tuệ Nhân tạo (AI):**
    - $NetJob_i = NewJob_i + Upgrade_i - Displaced_i$
    - $NewJob_i = a_{1i} \\cdot x_{AI,i}$
    - $Upgrade_i = b_{1i} \\cdot x_{H,i}$
    - $Displaced_i = c_{1i} \\cdot risk_i \\cdot x_{AI,i}$
    - $RetrainCap_i = d_{1i} \\cdot x_{H,i}$
    
    *Ràng buộc: Tối đa hóa tổng NetJob, sao cho $NetJob_i \\ge 0$, và $Displaced_i \\le RetrainCap_i$ ở mỗi ngành.*
    """)

    # ── DATA ─────────────────────────────────────────────────────────
    # Dữ liệu từ context2.md (8 ngành)
    sectors = ["Nông-Lâm-Thủy sản", "CN chế biến chế tạo", "Xây dựng", "Bán buôn-bán lẻ",
               "Tài chính-Ngân hàng", "Logistics-Vận tải", "CNTT-Truyền thông", "Giáo dục-Đào tạo"]
    
    labor_M = np.array([13.20, 11.50, 4.80, 7.80, 0.55, 1.95, 0.62, 2.15]) # Triệu người
    risk = np.array([18, 42, 25, 38, 52, 35, 28, 22]) / 100.0
    a1 = np.array([8.5, 32.5, 12.8, 22.4, 45.8, 28.5, 62.5, 18.5])
    b1 = np.array([45, 28, 35, 32, 22, 30, 20, 55])
    c1 = np.array([5.2, 62.4, 18.5, 48.2, 72.5, 42.8, 32.5, 12.5])
    d1 = np.array([50, 32, 42, 38, 26, 36, 24, 62])
    N = len(sectors)

    # ── SIDEBAR PARAMS ───────────────────────────────────────────────────────
    st.sidebar.markdown("### ⚙️ Cấu hình Ngân sách")
    budget = st.sidebar.number_input("Tổng ngân sách (Tỷ VND)", 10000, 100000, 30000, 5000)
    
    st.sidebar.markdown("### 🔒 Ràng buộc Xã hội")
    enforce_max_displaced = st.sidebar.checkbox("Giới hạn việc làm mất tối đa 5% tổng LĐ mỗi ngành", value=False)
    
    # ── SOLVE LP ─────────────────────────────────────────────────────────
    def solve_netjob_lp():
        prob = pulp.LpProblem("NetJob_Maximization", pulp.LpMaximize)
        
        x_AI = [pulp.LpVariable(f"xAI_{i}", lowBound=0) for i in range(N)]
        x_H = [pulp.LpVariable(f"xH_{i}", lowBound=0) for i in range(N)]
        
        # Biểu thức
        new_jobs = [a1[i] * x_AI[i] for i in range(N)]
        upgrades = [b1[i] * x_H[i] for i in range(N)]
        displaced = [c1[i] * risk[i] * x_AI[i] for i in range(N)]
        retrain_cap = [d1[i] * x_H[i] for i in range(N)]
        net_jobs = [new_jobs[i] + upgrades[i] - displaced[i] for i in range(N)]
        
        # Hàm mục tiêu: Max tổng NetJob
        prob += pulp.lpSum(net_jobs)
        
        # Ràng buộc ngân sách
        prob += pulp.lpSum(x_AI) + pulp.lpSum(x_H) <= budget
        
        # Ràng buộc ngành
        for i in range(N):
            prob += net_jobs[i] >= 0 # Không để âm việc làm ròng
            prob += displaced[i] <= retrain_cap[i] # Khả năng đào tạo lại phải gánh được số việc làm bị mất
            
            # Ràng buộc phân bổ thực tế: Tránh dồn toàn bộ ngân sách vào 1 ngành, mỗi ngành nhận tối thiểu 3% và tối đa 25% ngân sách
            prob += x_AI[i] + x_H[i] >= budget * 0.03
            prob += x_AI[i] + x_H[i] <= budget * 0.25
            
            if enforce_max_displaced:
                max_jobs_lost = labor_M[i] * 1_000_000 * 0.05
                prob += displaced[i] <= max_jobs_lost
                
        status = prob.solve(pulp.PULP_CBC_CMD(msg=0))
        
        if prob.status == 1:
            res_AI = np.array([v.value() for v in x_AI])
            res_H = np.array([v.value() for v in x_H])
            return res_AI, res_H, prob.status
        else:
            return None, None, prob.status

    res_AI, res_H, status = solve_netjob_lp()
    
    if status != 1:
        st.error("❌ Bài toán vô nghiệm. Hãy nới lỏng ràng buộc hoặc tăng ngân sách.")
        st.stop()
        
    # Tính toán kết quả
    new_job_vals = a1 * res_AI
    upgrade_vals = b1 * res_H
    displaced_vals = c1 * risk * res_AI
    retrain_cap_vals = d1 * res_H
    net_job_vals = new_job_vals + upgrade_vals - displaced_vals
    
    # ── DISPLAY ───────────────────────────────────────────────────────
    col1, col2, col3 = st.columns(3)
    col1.metric("Tổng Đầu tư AI ($x_{AI}$)", f"{res_AI.sum():,.0f} tỷ")
    col2.metric("Tổng Đầu tư Nhân lực ($x_H$)", f"{res_H.sum():,.0f} tỷ")
    col3.metric("Tổng Việc Làm Ròng Tạo Ra", f"{net_job_vals.sum():,.0f} việc")

    tabs = st.tabs(["📊 Kết quả Phân bổ", "🌊 Dòng chảy Việc làm (Sankey)", "🔍 Phân tích Ngành", "📈 Phân cực Việc làm"])

    with tabs[0]:
        st.markdown("### Bảng Phân Bổ Ngân Sách và Tác Động Việc Làm")
        df_res = pd.DataFrame({
            "Ngành": sectors,
            "Đầu tư AI (Tỷ)": res_AI,
            "Đầu tư Đào tạo (Tỷ)": res_H,
            "Việc làm mới": new_job_vals,
            "Việc làm nâng cấp": upgrade_vals,
            "Việc làm bị thay thế": displaced_vals,
            "NetJob (Việc)": net_job_vals
        })
        
        st.dataframe(
            df_res.style.format(precision=0, thousands=",").background_gradient(subset=["NetJob (Việc)"], cmap="Blues"),
            use_container_width=True, hide_index=True
        )

        fig_bar = go.Figure()
        fig_bar.add_trace(go.Bar(x=sectors, y=new_job_vals, name="Việc mới (+)", marker_color=COLORS["success"]))
        fig_bar.add_trace(go.Bar(x=sectors, y=upgrade_vals, name="Nâng cấp (+)", marker_color=COLORS["primary"]))
        fig_bar.add_trace(go.Bar(x=sectors, y=-displaced_vals, name="Thay thế (-)", marker_color=COLORS["danger"]))
        fig_bar.add_trace(go.Scatter(x=sectors, y=net_job_vals, name="NetJob ròng", mode="markers+lines", marker=dict(color="white", size=10)))
        
        fig_bar.update_layout(
            barmode="relative",
            title="Cấu trúc Việc Làm dưới tác động AI và Đào tạo",
            xaxis_title="Ngành", yaxis_title="Số lượng việc làm",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e2e8f0"), height=450,
            hovermode="x unified"
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with tabs[1]:
        st.markdown("### Biểu đồ Sankey: Dịch chuyển lao động phổ thông")
        st.caption("Minh họa cho các ngành chịu tác động mạnh (Nông nghiệp, Chế biến chế tạo, Bán lẻ)")
        
        # Nông nghiệp (0), Chế biến chế tạo (1), Bán lẻ (3)
        focus_idx = [0, 1, 3]
        labels = [sectors[i] for i in focus_idx] + ["Lao động bị thay thế (Displaced)", "Đào tạo lại (Retrained)", "Thất nghiệp", "Việc làm nâng cấp", "Việc làm mới AI"]
        
        # Indices
        node_src_offset = 0
        node_disp = len(focus_idx)
        node_retrain = node_disp + 1
        node_unemp = node_disp + 2
        node_upg = node_disp + 3
        node_new = node_disp + 4
        
        sources = []
        targets = []
        values = []
        
        for idx_seq, orig_idx in enumerate(focus_idx):
            disp_val = displaced_vals[orig_idx]
            if disp_val > 0:
                # Từ Ngành gốc -> Bị thay thế
                sources.append(idx_seq)
                targets.append(node_disp)
                values.append(disp_val)
                
                # Từ Bị thay thế -> Đào tạo lại / Thất nghiệp
                retrain_cap = retrain_cap_vals[orig_idx]
                actual_retrained = min(disp_val, retrain_cap)
                unemployed = max(0, disp_val - retrain_cap)
                
                if actual_retrained > 0:
                    sources.append(node_disp)
                    targets.append(node_retrain)
                    values.append(actual_retrained)
                    
                    # Từ Đào tạo lại -> Việc làm mới / Nâng cấp
                    # Tỉ lệ chia tương đối theo new_jobs vs upgrade_jobs
                    total_pos = new_job_vals[orig_idx] + upgrade_vals[orig_idx]
                    if total_pos > 0:
                        pct_new = new_job_vals[orig_idx] / total_pos
                        pct_upg = upgrade_vals[orig_idx] / total_pos
                        
                        sources.append(node_retrain)
                        targets.append(node_new)
                        values.append(actual_retrained * pct_new)
                        
                        sources.append(node_retrain)
                        targets.append(node_upg)
                        values.append(actual_retrained * pct_upg)
                    else:
                        # Nếu không có việc mới/nâng cấp, thì thất nghiệp
                        unemployed += actual_retrained
                        
                if unemployed > 0:
                    sources.append(node_disp)
                    targets.append(node_unemp)
                    values.append(unemployed)
                    
        fig_sk = go.Figure(data=[go.Sankey(
            node=dict(
                pad=15, thickness=20,
                line=dict(color="black", width=0.5),
                label=labels,
                color=[COLORS["muted"], COLORS["muted"], COLORS["muted"], COLORS["danger"], COLORS["warning"], "#9ca3af", COLORS["primary"], COLORS["success"]]
            ),
            link=dict(source=sources, target=targets, value=values)
        )])
        
        fig_sk.update_layout(title_text="Dòng chảy việc làm khi áp dụng AI", font_size=12, height=500, paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#e2e8f0"))
        st.plotly_chart(fig_sk, use_container_width=True)

    with tabs[2]:
        st.markdown("### Câu 9.4.2: Phân tích Ngành Công nghiệp Chế biến, Chế tạo")
        st.info(f"""
        - **Hệ số tạo việc AI ($a_1$)**: {a1[1]}
        - **Hệ số rủi ro ($c_1 \\cdot risk$)**: {c1[1] * risk[1]:.2f}
        - **Hệ số đào tạo ($d_1$)**: {d1[1]}
        
        Để $NetJob \\ge 0$ khi tối đa hóa AI, mô hình đã cấp **{res_H[1]:,.0f}** tỷ VND cho đào tạo lại, chiếm **{res_H[1]/(res_AI[1]+res_H[1]+1e-9)*100:.1f}%** tổng đầu tư vào ngành này.
        """)

    # NÂNG CẤP SÁNG TẠO: JOB POLARIZATION CURVE
    with tabs[3]:
        st.markdown("### Đường cong Phân cực Việc làm (Job Polarization)")
        st.caption("Mô phỏng sự chuyển dịch cấu trúc kỹ năng lao động do tác động của AI.")
        
        # Mô phỏng phân phối kỹ năng (Thấp, Trung bình, Cao)
        skills = ["Kỹ năng Thấp", "Kỹ năng Trung bình", "Kỹ năng Cao"]
        # Phân phối gốc (dạng chuông - Normal distribution)
        base_dist = [25, 50, 25] 
        
        # AI thay thế kỹ năng trung bình nhiều nhất, sinh ra kỹ năng cao, đẩy một số xuống kỹ năng thấp (dịch vụ)
        # Giả lập sự thay đổi tỷ trọng
        total_disp = displaced_vals.sum()
        total_upg = upgrade_vals.sum()
        
        # Tác động AI: giảm middle, tăng high (do upg) và tăng low (do disp không upg được)
        ai_dist = [
            base_dist[0] + total_disp * 0.4 / (total_disp+1e-9) * 15, # Tăng nhẹ
            base_dist[1] - total_disp * 0.8 / (total_disp+1e-9) * 30, # Giảm mạnh
            base_dist[2] + total_upg * 1.0 / (total_upg+1e-9) * 20    # Tăng khá
        ]
        
        # Chuẩn hóa lại 100%
        ai_dist = [x / sum(ai_dist) * 100 for x in ai_dist]
        
        fig_pol = go.Figure()
        fig_pol.add_trace(go.Scatter(x=skills, y=base_dist, name="Trước AI (Dạng Chuông)", mode='lines+markers', line=dict(color=COLORS['muted'], width=3, dash='dash'), fill='tozeroy'))
        fig_pol.add_trace(go.Scatter(x=skills, y=ai_dist, name="Sau AI (Dạng Chữ U)", mode='lines+markers', line=dict(color=COLORS['accent'], width=4), fill='tozeroy'))
        
        fig_pol.update_layout(
            title="Sự Dịch chuyển Kỹ năng: Từ Dạng Chuông sang Dạng Chữ U",
            xaxis_title="Cấp độ Kỹ năng", yaxis_title="Tỷ trọng Việc làm (%)",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e2e8f0"), height=450
        )
        st.plotly_chart(fig_pol, use_container_width=True)

    # ── DISCUSSION & AI AGENT ─────────────────────────────────────────
    st.divider()
    with st.expander("💬 Câu hỏi thảo luận chính sách", expanded=True):
        st.markdown("""
        **Thảo luận nhóm:**
        1. Ngành nào cần đầu tư đào tạo lại nhiều nhất theo kết quả tối ưu? Có khớp với cảm nhận thực tế ở Việt Nam không?
        2. Ngành Tài chính-Ngân hàng có nguy cơ thay thế 52% nhưng cũng có hệ số tạo việc làm mới rất cao. Mô hình khuyến nghị chiến lược gì cho ngành này?
        3. Có nên đầu tư AI vào ngành Nông-Lâm-Thủy sản không, vì hệ số tạo việc làm AI thấp nhưng số lao động dịch chuyển lại rất lớn?
        4. "Tốc độ tự động hóa không nên vượt quá năng lực đào tạo lại" được biểu diễn bằng ràng buộc nào? Đề xuất bổ sung ràng buộc an sinh xã hội?
        """)

        
    max_H_idx = np.argmax(res_H)
    max_H_sector = sectors[max_H_idx]
        
    prompt = f"""
    Dựa trên kết quả mô hình phân bổ NetJob (Ngân sách {budget} tỷ):
    - Ngành nhận đầu tư đào tạo (x_H) lớn nhất: {max_H_sector} ({res_H[max_H_idx]:.0f} tỷ).
    - Ngành Tài chính - Ngân hàng nhận: {res_AI[4]:.0f} tỷ AI, {res_H[4]:.0f} tỷ đào tạo.
    - Ngành Nông nghiệp nhận: {res_AI[0]:.0f} tỷ AI, {res_H[0]:.0f} tỷ đào tạo.
    - Ràng buộc an sinh: {'Có kích hoạt (Tối đa 5% LĐ)' if enforce_max_displaced else 'Không kích hoạt'}.
        
    Hãy trả lời 4 câu hỏi thảo luận trên. Lưu ý phân tích Trade-off giữa việc tối đa hóa NetJob ròng (thường ưu tiên đổ tiền vào CNTT/Tài chính) và việc bảo vệ LĐ phổ thông ở ngành Nông nghiệp/Chế biến.
    """
    render_ai_panel("Tối ưu NetJob & Tác động AI", prompt)
