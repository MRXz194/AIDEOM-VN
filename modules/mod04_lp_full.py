"""
modules/mod04_lp_full.py
Bài 4: LP đa vùng – Phân bổ ngân sách cho 6 vùng kinh tế - xã hội
"""
import streamlit as st
import numpy as np
import pandas as pd
import pulp
import plotly.graph_objects as go
from core import load_regions, render_ai_panel, bar_chart, heatmap, COLORS

def run():
    st.header("🗺️ Bài 4: LP Đa Vùng – Phân Bổ Nguồn Lực Kinh Tế")
    st.markdown("""
    **Mô hình toán học**:
    - **Mục tiêu**: Tối đa hóa tổng tăng trưởng GRDP dự kiến: $\\max \\sum_{v=1}^{6} g_v \\cdot x_v$
    - **Ràng buộc cơ bản**: $\\sum x_v \\le B$, $x_v^{min} \\le x_v \\le x_v^{max}$
    - **Ràng buộc công bằng (Fairness)**: Sử dụng biến phụ $M = \\max(x_v)$ và $m = \\min(x_v)$, ép $M - m \\le \\Delta$
    """)

    regions = load_regions()
    n = len(regions)
    region_names = regions["region_name_vi"].tolist()
    g_coefs = (regions["grdp_growth_pct"] / 100.0).values # Dùng tỷ lệ % làm hệ số

    # ── SIDEBAR PARAMS ───────────────────────────────────────────────────────
    st.sidebar.markdown("### ⚙️ Tham số LP Đa Vùng")
    budget = st.sidebar.number_input("Tổng ngân sách B (nghìn tỷ)", 50.0, 300.0, 150.0, 10.0, key="lp4_budget")
    min_alloc = st.sidebar.slider("Sàn đầu tư/vùng (nghìn tỷ)", 5.0, 30.0, 10.0, 1.0, key="lp4_min")
    max_alloc = st.sidebar.slider("Trần đầu tư/vùng (nghìn tỷ)", 15.0, 100.0, 40.0, 5.0, key="lp4_max")
    
    st.sidebar.markdown("### ⚖️ Ràng buộc Đặc biệt")
    enable_fairness = st.sidebar.checkbox("Bật Ràng buộc Công bằng (Fairness)", value=True, key="lp4_fair_toggle")
    max_gap = st.sidebar.slider("Chênh lệch tối đa M - m (nghìn tỷ)", 5.0, 50.0, 15.0, 1.0, key="lp4_gap", disabled=not enable_fairness)
    
    enable_taynguyen = st.sidebar.checkbox("Bảo vệ Tây Nguyên (Bù đắp AI Readiness)", value=False, key="lp4_tn_toggle")

    # ── SOLVE LP ─────────────────────────────────────────────────────────
    def solve_regional_lp(use_fairness):
        prob = pulp.LpProblem("Regional_Allocation", pulp.LpMaximize)
        
        # Biến quyết định chính
        x = [pulp.LpVariable(f"x_{i}", lowBound=min_alloc, upBound=max_alloc) for i in range(n)]
        
        # Biến phụ cho Ràng buộc công bằng
        M = pulp.LpVariable("M_max", lowBound=0)
        m = pulp.LpVariable("m_min", lowBound=0)
        
        # Hàm mục tiêu
        prob += pulp.lpSum(g_coefs[i] * x[i] for i in range(n))
        
        # Ngân sách tổng
        prob += pulp.lpSum(x[i] for i in range(n)) <= budget
        
        # Ràng buộc công bằng
        if use_fairness:
            for i in range(n):
                prob += x[i] <= M
                prob += x[i] >= m
            prob += M - m <= max_gap
            
        # Ràng buộc Tây Nguyên (Vùng có ID = 4)
        if enable_taynguyen:
            # Tìm index Tây Nguyên
            tn_idx = regions[regions["region_id"] == 4].index[0]
            # Ép Tây Nguyên nhận ít nhất 1.5 lần mức tối thiểu
            prob += x[tn_idx] >= min_alloc * 1.5
            
        status = prob.solve(pulp.PULP_CBC_CMD(msg=0))
        
        if prob.status == 1:
            alloc = np.array([pulp.value(xi) for xi in x])
            obj_val = pulp.value(prob.objective)
            gap = alloc.max() - alloc.min()
            return alloc, obj_val, gap, status
        else:
            return None, 0, 0, status

    # Giải kịch bản người dùng chọn
    alloc, obj_val, gap, status = solve_regional_lp(enable_fairness)
    
    # Giải kịch bản đối chứng (Trái ngược với lựa chọn của người dùng để so sánh)
    alloc_comp, obj_val_comp, gap_comp, _ = solve_regional_lp(not enable_fairness)

    # ── DISPLAY ───────────────────────────────────────────────────────
    if alloc is not None:
        st.success(f"✅ Trạng thái: **Optimal** | Tổng GRDP tăng thêm: **{obj_val:.2f}** nghìn tỷ | Chênh lệch lớn nhất: **{gap:.2f}** nghìn tỷ")
    else:
        st.error("❌ Bài toán vô nghiệm (Infeasible). Hãy kiểm tra lại khoảng Min/Max hoặc MaxGap.")
        st.stop()

    tabs = st.tabs(["📊 Kết quả Phân bổ", "⚖️ Phân tích Công bằng", "🗺️ Heatmap Vùng"])

    with tabs[0]:
        res_df = pd.DataFrame({
            "Vùng": region_names,
            "Đầu tư x* (nghìn tỷ)": alloc.round(2),
            "Hệ số g_v (%)": (g_coefs * 100).round(2),
            "GRDP tăng thêm": (alloc * g_coefs).round(2),
        }).sort_values("Đầu tư x* (nghìn tỷ)", ascending=False)
        st.dataframe(res_df, use_container_width=True, hide_index=True)

        fig = bar_chart(
            x=res_df["Vùng"], y=res_df["Đầu tư x* (nghìn tỷ)"],
            title="Đầu tư phân bổ theo vùng",
            xlabel="Vùng", ylabel="Ngân sách (nghìn tỷ)"
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # NÂNG CẤP SÁNG TẠO: TREEMAP PHÂN BỔ VÙNG
        st.markdown("#### Bản đồ Cây (Treemap) Phân bổ Ngân sách Vùng")
        fig_tree = go.Figure(go.Treemap(
            labels=res_df["Vùng"],
            parents=["Việt Nam"] * len(res_df),
            values=res_df["Đầu tư x* (nghìn tỷ)"],
            textinfo="label+value+percent root",
            marker=dict(
                colors=res_df["Hệ số g_v (%)"],
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(title="Hệ số g_v (%)")
            )
        ))
        fig_tree.update_layout(
            margin=dict(t=30, l=10, r=10, b=10),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e2e8f0"), height=400
        )
        st.plotly_chart(fig_tree, use_container_width=True)

    with tabs[1]:
        st.markdown("### Đánh đổi giữa Tăng trưởng (Efficiency) và Công bằng (Fairness)")
        
        if alloc_comp is not None:
            # Chuẩn bị dữ liệu so sánh Grouped Bar Chart
            comp_df = pd.DataFrame({
                "Vùng": region_names,
                "Có Ràng buộc Công bằng": alloc if enable_fairness else alloc_comp,
                "Không có Ràng buộc Công bằng": alloc_comp if enable_fairness else alloc,
            })
            
            fig_comp = go.Figure()
            fig_comp.add_trace(go.Bar(
                x=comp_df["Vùng"], y=comp_df["Có Ràng buộc Công bằng"],
                name="Có Công bằng", marker_color=COLORS["primary"]
            ))
            fig_comp.add_trace(go.Bar(
                x=comp_df["Vùng"], y=comp_df["Không có Ràng buộc Công bằng"],
                name="Không Công bằng", marker_color=COLORS["danger"]
            ))
            fig_comp.update_layout(
                barmode='group', title="So sánh phân bổ: Có vs Không có Fairness Constraint",
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e2e8f0"), height=400
            )
            st.plotly_chart(fig_comp, use_container_width=True)
            
            val_fair = obj_val if enable_fairness else obj_val_comp
            val_unf = obj_val_comp if enable_fairness else obj_val
            cost = val_unf - val_fair
            
            st.info(f"💡 **Chi phí kinh tế của sự công bằng (Price of Fairness):** Để duy trì chênh lệch không quá {max_gap} nghìn tỷ, nền kinh tế phải hy sinh **{cost:.2f}** nghìn tỷ GRDP tăng thêm.")
        else:
            st.warning("Kịch bản đối chứng vô nghiệm.")

    with tabs[2]:
        st.markdown("### Heatmap: Phân bổ vốn so với Hiện trạng kinh tế")
        # Chuẩn hóa dữ liệu vùng để vẽ Heatmap chung với Vốn phân bổ
        h_data = []
        labels = ["Đầu tư (x*)", "GRDP Hiện tại", "Lao động đào tạo", "AI Readiness"]
        
        alloc_norm = alloc / alloc.max()
        grdp_norm = regions["grdp_trillion_VND"] / regions["grdp_trillion_VND"].max()
        labor_norm = regions["trained_labor_pct"] / regions["trained_labor_pct"].max()
        ai_norm = regions["ai_readiness_0_100"] / regions["ai_readiness_0_100"].max()
        
        h_data = [alloc_norm, grdp_norm, labor_norm, ai_norm]
        
        fig_h = heatmap(
            np.array(h_data).T.tolist(), labels, region_names,
            title="Tương quan giữa Vốn phân bổ và Nền tảng Vùng (Chuẩn hóa 0-1)"
        )
        st.plotly_chart(fig_h, use_container_width=True)

    # ── DISCUSSION & AI AGENT ─────────────────────────────────────────
    st.divider()
    with st.expander("💬 Câu hỏi thảo luận chính sách", expanded=True):
        st.markdown("""
        **Thảo luận nhóm:**
        1. Khi **Tắt** ràng buộc công bằng, dòng vốn có xu hướng chảy về những vùng nào nhiều nhất? Điều này tạo ra rủi ro gì về mặt xã hội?
        2. Chi phí kinh tế của sự công bằng (Price of Fairness) được hiển thị ở Tab 2 là bao nhiêu? Xã hội có nên chấp nhận đánh đổi mức suy giảm GRDP này không?
        3. Phân tích logic của ràng buộc "Bảo vệ Tây Nguyên" trong mô hình. Tại sao Tây Nguyên lại cần sự can thiệp ngoài thị trường (ràng buộc phi tuyến tính) để phát triển AI/Chuyển đổi số?
        """)

        
    val_fair = obj_val if enable_fairness else obj_val_comp
    val_unf = obj_val_comp if enable_fairness else obj_val
    cost = val_unf - val_fair if alloc_comp is not None else 0
        
    top_region = region_names[alloc.argmax()]
        
    prompt = f"""
    Dựa trên bài toán LP phân bổ ngân sách đa vùng:
    - Tổng ngân sách: {budget} nghìn tỷ. Ràng buộc công bằng: {'Bật' if enable_fairness else 'Tắt'}.
    - Chi phí công bằng (Price of Fairness - suy giảm GRDP): {cost:.2f} nghìn tỷ.
    - Vùng nhận nhiều vốn nhất hiện tại: {top_region}.
    - Kịch bản Bảo vệ Tây Nguyên: {'Bật' if enable_taynguyen else 'Tắt'}.
        
    Hãy phân tích 3 câu hỏi thảo luận trên, đặc biệt làm rõ sự đánh đổi giữa hiệu quả kinh tế (vốn chảy về vùng lõi như ĐBSH, ĐNB) và sự bao trùm (Tây Nguyên, Trung du MNBB) theo tinh thần Quy hoạch Tổng thể Quốc gia (NQ 81/2023/QH15).
    """
    render_ai_panel("LP Phân bổ Vùng & Đánh đổi", prompt)
