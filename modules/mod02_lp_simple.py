"""
modules/mod02_lp_simple.py
Bài 2: Phân bổ ngân sách đơn giản theo 4 hạng mục đầu tư số
Max: Z = 0.85*x1 + 1.20*x2 + 0.95*x3 + 1.35*x4
s.t. x1+x2+x3+x4 <= B
"""
import streamlit as st
import numpy as np
import pandas as pd
import pulp
from core import render_ai_panel, bar_chart, line_chart, COLORS
import plotly.graph_objects as go

def run():
    st.header("📐 Bài 2: LP Đơn Giản – Phân Bổ Ngân Sách Đầu Tư Số")
    st.markdown("""
    **Mô hình toán học**:
    Phân bổ ngân sách cho 4 hạng mục (nghìn tỷ VND): 
    $x_1$: Hạ tầng số, $x_2$: AI & Dữ liệu, $x_3$: Nhân lực số, $x_4$: R&D công nghệ.
    
    **Mục tiêu**: Tối đa hóa GDP tăng thêm
    $\\max Z = 0.85x_1 + 1.20x_2 + 0.95x_3 + 1.35x_4$
    
    **Ràng buộc cơ bản**:
    - Ngân sách tổng: $x_1 + x_2 + x_3 + x_4 \\le B$
    - Ngân sách tối thiểu: $x_1 \\ge 25, x_2 \\ge 15, x_3 \\ge 20, x_4 \\ge 10$
    - Tỷ trọng công nghệ chiến lược: $x_2 + x_4 \\ge 0.35(x_1 + x_2 + x_3 + x_4)$
    """)

    # ── SIDEBAR PARAMS ──────────────────────────────────────────────
    st.sidebar.markdown("### ⚙️ Tham số LP")
    budget = st.sidebar.number_input("Tổng ngân sách B (nghìn tỷ VND)", 70.0, 200.0, 100.0, 5.0, key="lp2_budget")
    min_x1 = st.sidebar.slider("Sàn Hạ tầng số (x1)", 0.0, 50.0, 25.0, 5.0, key="lp2_x1")
    min_x2 = st.sidebar.slider("Sàn AI & Dữ liệu (x2)", 0.0, 50.0, 15.0, 5.0, key="lp2_x2")
    min_x3 = st.sidebar.slider("Sàn Nhân lực số (x3)", 0.0, 50.0, 20.0, 5.0, key="lp2_x3")
    min_x4 = st.sidebar.slider("Sàn R&D (x4)", 0.0, 50.0, 10.0, 5.0, key="lp2_x4")
    tech_ratio = st.sidebar.slider("Tỷ lệ công nghệ chiến lược (%)", 0, 100, 35, 5, key="lp2_ratio") / 100.0
    
    force_h_30 = st.sidebar.checkbox("Kịch bản thiếu hụt kỹ sư: Ép $x_3 \\ge 30$", value=False)
    if force_h_30:
        min_x3 = max(min_x3, 30.0)

    # ── SOLVE LP ───────────────────────────────────────────────────────
    def solve_budget_allocation(B, m_x1, m_x2, m_x3, m_x4, ratio):
        prob = pulp.LpProblem("Budget_Allocation", pulp.LpMaximize)
        
        x1 = pulp.LpVariable("x1_Hatang", lowBound=0)
        x2 = pulp.LpVariable("x2_AI", lowBound=0)
        x3 = pulp.LpVariable("x3_Nhanluc", lowBound=0)
        x4 = pulp.LpVariable("x4_RnD", lowBound=0)
        
        # Hàm mục tiêu
        prob += 0.85*x1 + 1.20*x2 + 0.95*x3 + 1.35*x4
        
        # Ràng buộc
        prob += x1 + x2 + x3 + x4 <= B, "Total_Budget"
        prob += x1 >= m_x1, "Min_x1"
        prob += x2 >= m_x2, "Min_x2"
        prob += x3 >= m_x3, "Min_x3"
        prob += x4 >= m_x4, "Min_x4"
        prob += x2 + x4 >= ratio * (x1 + x2 + x3 + x4), "Tech_Ratio"
        
        prob.solve(pulp.PULP_CBC_CMD(msg=0))
        return prob, [x1, x2, x3, x4]

    prob, vars_x = solve_budget_allocation(budget, min_x1, min_x2, min_x3, min_x4, tech_ratio)
    
    status_text = pulp.LpStatus[prob.status]
    is_optimal = status_text == "Optimal"
    
    if is_optimal:
        obj_val = pulp.value(prob.objective)
        alloc = [pulp.value(v) for v in vars_x]
        st.success(f"✅ Trạng thái: **{status_text}** | GDP tăng thêm kỳ vọng: **{obj_val:.2f}** nghìn tỷ VND")
    else:
        obj_val = 0
        alloc = [0, 0, 0, 0]
        st.error(f"❌ Bài toán không có nghiệm (Infeasible). Hãy kiểm tra lại ngân sách hoặc các điều kiện ràng buộc.")

    tabs = st.tabs(["📊 Phân bổ tối ưu", "📈 Phân tích độ nhạy $Z^*(B)$", "💡 Giá đối ngẫu (Shadow Price)"])

    # ── TAB 1: Phân bổ ─────────────────────────────────────────
    with tabs[0]:
        if is_optimal:
            labels = ["Hạ tầng số (I)", "AI & Dữ liệu (AI)", "Nhân lực số (H)", "R&D Công nghệ"]
            coefs = [0.85, 1.20, 0.95, 1.35]
            
            result_df = pd.DataFrame({
                "Hạng mục": labels,
                "Phân bổ tối ưu (x*)": alloc,
                "Hệ số tác động (GDP/Vốn)": coefs,
                "Đóng góp GDP": [a * c for a, c in zip(alloc, coefs)]
            })
            
            st.dataframe(result_df.round(2), use_container_width=True, hide_index=True)
            
            col1, col2 = st.columns(2)
            with col1:
                fig_bar = bar_chart(
                    labels, alloc,
                    title="Phân bổ ngân sách tối ưu",
                    xlabel="Hạng mục", ylabel="Ngân sách (nghìn tỷ VND)"
                )
                st.plotly_chart(fig_bar, use_container_width=True)
                
            with col2:
                # NÂNG CẤP SÁNG TẠO: GAUGE CHART CHO CAM KẾT TỐI THIỂU
                min_total = min_x1 + min_x2 + min_x3 + min_x4
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=min_total,
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': "Cam kết tối thiểu / Tổng ngân sách"},
                    gauge={
                        'axis': {'range': [None, budget]},
                        'bar': {'color': COLORS['accent']},
                        'steps': [
                            {'range': [0, budget*0.5], 'color': "rgba(16, 185, 129, 0.2)"},
                            {'range': [budget*0.5, budget*0.8], 'color': "rgba(245, 158, 11, 0.2)"},
                            {'range': [budget*0.8, budget], 'color': "rgba(239, 68, 68, 0.2)"}
                        ],
                        'threshold': {'line': {'color': COLORS['danger'], 'width': 4}, 'thickness': 0.75, 'value': min_total}
                    }
                ))
                fig_gauge.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#e2e8f0"), height=350, margin=dict(t=50, b=0, l=20, r=20)
                )
                st.plotly_chart(fig_gauge, use_container_width=True)
        else:
            st.warning("Không có dữ liệu phân bổ vì bài toán vô nghiệm.")

    # ── TAB 2: Độ nhạy Z*(B) ─────────────────────────────────────────
    with tabs[1]:
        st.markdown("### Đường cong độ nhạy $Z^*(B)$ khi thay đổi Tổng Ngân sách")
        budgets_test = np.linspace(70, 150, 17) # 70 to 150, step 5
        z_vals = []
        for b in budgets_test:
            p_test, v_test = solve_budget_allocation(b, min_x1, min_x2, min_x3, min_x4, tech_ratio)
            if p_test.status == 1: # Optimal
                z_vals.append(pulp.value(p_test.objective))
            else:
                z_vals.append(None)
                
        valid_b = [b for b, z in zip(budgets_test, z_vals) if z is not None]
        valid_z = [z for z in z_vals if z is not None]
        
        if valid_b:
            fig_z = line_chart(
                valid_b, {"GDP kỳ vọng (Z*)": valid_z},
                title="Đường cong Z*(B) - Độ nhạy của GDP theo Ngân sách",
                xlabel="Tổng ngân sách B (nghìn tỷ VND)", ylabel="GDP tăng thêm Z* (nghìn tỷ)"
            )
            st.plotly_chart(fig_z, use_container_width=True)
        else:
            st.warning("Không tìm thấy nghiệm khả thi trong dải ngân sách thử nghiệm.")

    # ── TAB 3: Shadow Price ───────────────────────────────────────────
    with tabs[2]:
        st.markdown("### Giá đối ngẫu (Dual values / Shadow prices)")
        st.markdown("""
        Giá đối ngẫu thể hiện mức tăng của hàm mục tiêu (GDP) nếu nới lỏng giới hạn của một ràng buộc thêm 1 đơn vị (1 nghìn tỷ VND).
        """)
        
        if is_optimal:
            constraints_data = []
            for name, constraint in prob.constraints.items():
                constraints_data.append({
                    "Tên ràng buộc": name,
                    "Giá trị Slack": constraint.slack,
                    "Giá đối ngẫu (Shadow Price)": constraint.pi
                })
            sp_df = pd.DataFrame(constraints_data)
            st.dataframe(sp_df.round(4), use_container_width=True, hide_index=True)
            
            sp_budget = prob.constraints.get("Total_Budget").pi if "Total_Budget" in prob.constraints else 0
            st.info(f"💡 **Ý nghĩa:** Khi ngân sách tăng thêm 1 tỷ VND, GDP sẽ tăng thêm **{sp_budget:.2f}** tỷ VND. Đây là cận trên của chi phí cơ hội của vốn.")

    # ── DISCUSSION & AI AGENT ─────────────────────────────────────────
    st.divider()
    with st.expander("💬 Câu hỏi thảo luận chính sách", expanded=True):
        st.markdown("""
        **Thảo luận nhóm:**
        1. Khi ngân sách tổng tăng thêm 1 tỷ VND, GDP kỳ vọng tăng thêm bao nhiêu? Đây có phải là cận trên hợp lý của chi phí cơ hội của vốn công?
        2. Vì sao R&D có hệ số tác động cao nhất (1.35) nhưng lại có ràng buộc tối thiểu thấp nhất (10)?
        3. Trong thực tiễn quản lý, tỷ lệ 35% công nghệ chiến lược (AI + R&D) có khả thi không khi ngân sách nhà nước Việt Nam 2025 ưu tiên hạ tầng giao thông và an sinh xã hội?
        4. Khi ép ràng buộc nhân lực số $x_3 \ge 30$, Z* thay đổi như thế nào so với kịch bản gốc?
        """)

        
    if is_optimal:
        sp = prob.constraints.get("Total_Budget").pi
        prompt = f"""
        Dựa trên kết quả bài toán phân bổ ngân sách LP:
        - Tổng ngân sách: {budget} nghìn tỷ VND.
        - Phân bổ: Hạ tầng {alloc[0]:.1f}, AI {alloc[1]:.1f}, Nhân lực {alloc[2]:.1f}, R&D {alloc[3]:.1f}.
        - Z* (GDP tăng thêm): {obj_val:.1f} nghìn tỷ.
        - Shadow price ngân sách tổng: {sp:.2f}.
        - Kịch bản ép $x_3 \ge 30$: {'Đang Bật' if force_h_30 else 'Đang Tắt'}.
            
        Hãy trả lời 4 câu hỏi thảo luận trên dưới góc độ chính sách công. Liên hệ Quyết định 411/QĐ-TTg về tỷ lệ phân bổ ngân sách.
        """
        render_ai_panel("LP Phân bổ Ngân sách Số", prompt)
    else:
        st.warning("Vui lòng chỉnh tham số để bài toán có nghiệm trước khi gọi AI.")
