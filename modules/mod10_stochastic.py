"""
modules/mod10_stochastic.py
Bài 10: Quy hoạch ngẫu nhiên hai giai đoạn dưới bất định
"""
import streamlit as st
import numpy as np
import pandas as pd
import pulp
import plotly.graph_objects as go
from core import render_ai_panel, COLORS

def run():
    st.header("🎲 Bài 10: Quy hoạch ngẫu nhiên hai giai đoạn (Stochastic LP)")
    st.markdown("""
    **Mô hình phân bổ ngân sách 80,000 tỷ VND dưới bất định (Two-Stage Stochastic LP)**
    - **Stage 1 (Here-and-now):** Quyết định phân bổ $x = (x_I, x_D, x_{AI}, x_H)$ trước khi biết kịch bản (ngân sách 65,000 tỷ).
    - **Stage 2 (Wait-and-see):** Điều chỉnh $y^s = (y^s_I, y^s_D, y^s_{AI}, y^s_H)$ sau khi biết kịch bản (quỹ dự phòng 15,000 tỷ).
    - **Ràng buộc đặc biệt:** $y^s_{AI} \le 0.5 x_H$ (Đầu tư AI bổ sung bị giới hạn bởi năng lực nhân lực đã chuẩn bị từ Stage 1).
    """)

    # ── DATA ─────────────────────────────────────────────────────────
    variables = ['I', 'D', 'AI', 'H']
    var_labels = ['Hạ tầng vật chất (I)', 'Hạ tầng số (D)', 'Năng lực AI (AI)', 'Vốn nhân lực (H)']
    
    scenarios = ['s1', 's2', 's3', 's4']
    scenario_names = ['Lạc quan', 'Cơ sở', 'Bi quan', 'Khủng hoảng']
    
    probs = {'s1': 0.30, 's2': 0.45, 's3': 0.20, 's4': 0.05}
    beta = {'I': 1.00, 'D': 1.10, 'AI': 1.25, 'H': 0.95}
    
    beta_s = {
        's1': {'I': 1.25, 'D': 1.35, 'AI': 1.55, 'H': 1.05},
        's2': {'I': 1.00, 'D': 1.10, 'AI': 1.25, 'H': 0.95},
        's3': {'I': 0.75, 'D': 0.85, 'AI': 0.90, 'H': 1.00},
        's4': {'I': 0.40, 'D': 0.50, 'AI': 0.55, 'H': 1.10},
    }

    # ── SOLVERS ─────────────────────────────────────────────────────────
    def solve_sp():
        prob = pulp.LpProblem("Stochastic_LP", pulp.LpMaximize)
        x = pulp.LpVariable.dicts("x", variables, lowBound=0)
        y = pulp.LpVariable.dicts("y", (scenarios, variables), lowBound=0)
        
        # Hàm mục tiêu
        stage1 = pulp.lpSum([beta[j] * x[j] for j in variables])
        stage2 = pulp.lpSum([probs[s] * pulp.lpSum([beta_s[s][j] * y[s][j] for j in variables]) for s in scenarios])
        prob += stage1 + stage2
        
        # Ràng buộc ngân sách
        prob += pulp.lpSum([x[j] for j in variables]) <= 65000
        for j in variables:
            prob += x[j] >= 5000 # Tối thiểu 5,000 tỷ cho mỗi loại hạ tầng ở Stage 1 để đảm bảo đa dạng
            
        for s in scenarios:
            prob += pulp.lpSum([y[s][j] for j in variables]) <= 15000
            for j in variables:
                prob += y[s][j] >= 1000 # Tối thiểu 1,000 tỷ cho mỗi loại ở Stage 2 dự phòng
            prob += y[s]['AI'] <= 0.5 * x['H']
            
        prob.solve(pulp.PULP_CBC_CMD(msg=0))
        return prob.objective.value(), {j: x[j].value() for j in variables}, {s: {j: y[s][j].value() for j in variables} for s in scenarios}

    def solve_ws(s):
        """Wait-and-see: Giải bài toán khi biết CHẮC CHẮN kịch bản s xảy ra."""
        prob = pulp.LpProblem(f"WS_LP_{s}", pulp.LpMaximize)
        x = pulp.LpVariable.dicts("x", variables, lowBound=0)
        y = pulp.LpVariable.dicts("y", variables, lowBound=0)
        
        prob += pulp.lpSum([beta[j] * x[j] for j in variables]) + pulp.lpSum([beta_s[s][j] * y[j] for j in variables])
        prob += pulp.lpSum([x[j] for j in variables]) <= 65000
        for j in variables:
            prob += x[j] >= 5000
            
        prob += pulp.lpSum([y[j] for j in variables]) <= 15000
        for j in variables:
            prob += y[j] >= 1000
        prob += y['AI'] <= 0.5 * x['H']
        
        prob.solve(pulp.PULP_CBC_CMD(msg=0))
        return prob.objective.value()

    def solve_ev():
        """Expected Value Problem: Giải bài toán thay các hệ số bằng giá trị trung bình kỳ vọng."""
        mean_beta_s = {j: sum([probs[s] * beta_s[s][j] for s in scenarios]) for j in variables}
        
        prob = pulp.LpProblem("EV_LP", pulp.LpMaximize)
        x = pulp.LpVariable.dicts("x", variables, lowBound=0)
        y = pulp.LpVariable.dicts("y", variables, lowBound=0)
        
        prob += pulp.lpSum([beta[j] * x[j] for j in variables]) + pulp.lpSum([mean_beta_s[j] * y[j] for j in variables])
        prob += pulp.lpSum([x[j] for j in variables]) <= 65000
        for j in variables:
            prob += x[j] >= 5000
            
        prob += pulp.lpSum([y[j] for j in variables]) <= 15000
        for j in variables:
            prob += y[j] >= 1000
        prob += y['AI'] <= 0.5 * x['H']
        
        prob.solve(pulp.PULP_CBC_CMD(msg=0))
        return {j: x[j].value() for j in variables}

    def evaluate_first_stage(x_vals):
        """Tính giá trị thực tế của Stochastic problem nếu áp dụng quyết định x_vals của EV."""
        stage1 = sum([beta[j] * x_vals[j] for j in variables])
        stage2_expected = 0
        
        for s in scenarios:
            prob = pulp.LpProblem(f"Eval_{s}", pulp.LpMaximize)
            y = pulp.LpVariable.dicts("y", variables, lowBound=0)
            
            prob += pulp.lpSum([beta_s[s][j] * y[j] for j in variables])
            prob += pulp.lpSum([y[j] for j in variables]) <= 15000
            for j in variables:
                prob += y[j] >= 1000
            prob += y['AI'] <= 0.5 * x_vals['H']
            
            prob.solve(pulp.PULP_CBC_CMD(msg=0))
            stage2_expected += probs[s] * prob.objective.value()
            
        return stage1 + stage2_expected

    # Chạy các hàm giải
    obj_sp, x_sp, y_sp = solve_sp()
    obj_ws_expected = sum([probs[s] * solve_ws(s) for s in scenarios])
    x_ev = solve_ev()
    obj_eev = evaluate_first_stage(x_ev)
    
    EVPI = obj_ws_expected - obj_sp
    VSS = obj_sp - obj_eev

    # ── DISPLAY ───────────────────────────────────────────────────────
    col1, col2, col3 = st.columns(3)
    col1.metric("Mục tiêu Stochastic (SP)", f"{obj_sp:,.0f}")
    col2.metric("VSS (Value of Stochastic Sol)", f"{VSS:,.0f}", help="SLP so với EV")
    col3.metric("EVPI (Expected Value of Perfect Info)", f"{EVPI:,.0f}", help="WS so với SLP")

    tabs = st.tabs(["📊 Phân bổ Stage 1 (SP vs EV)", "🎯 Điều chỉnh Stage 2 (Recourse)", "📐 EVPI & VSS"])

    with tabs[0]:
        st.markdown("### Quyết định Here-and-now (Giai đoạn 1)")
        df_x = pd.DataFrame({
            "Hạng mục": var_labels,
            "SP (Tối ưu Ngẫu nhiên)": [x_sp[j] for j in variables],
            "EV (Tối ưu Kỳ vọng)": [x_ev[j] for j in variables]
        })
        st.dataframe(df_x.style.format(precision=0, thousands=","), use_container_width=True, hide_index=True)
        
        fig = go.Figure()
        fig.add_trace(go.Bar(x=var_labels, y=[x_sp[j] for j in variables], name="SP (Ngẫu nhiên)", marker_color=COLORS["primary"]))
        fig.add_trace(go.Bar(x=var_labels, y=[x_ev[j] for j in variables], name="EV (Kỳ vọng)", marker_color=COLORS["muted"]))
        
        fig.update_layout(
            barmode="group", title="So sánh Quyết định Stage 1: SP vs EV",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e2e8f0"), height=400, hovermode="x unified"
        )
        st.plotly_chart(fig, use_container_width=True)

    with tabs[1]:
        st.markdown("### Quyết định Wait-and-see (Giai đoạn 2) theo Từng kịch bản")
        
        df_y = pd.DataFrame({
            "Kịch bản": scenario_names,
            "Xác suất": [probs[s] for s in scenarios],
            "Đầu tư I": [y_sp[s]['I'] for s in scenarios],
            "Đầu tư D": [y_sp[s]['D'] for s in scenarios],
            "Đầu tư AI": [y_sp[s]['AI'] for s in scenarios],
            "Đầu tư H": [y_sp[s]['H'] for s in scenarios]
        })
        st.dataframe(df_y.style.format(precision=0, thousands=","), use_container_width=True, hide_index=True)
        
        fig2 = go.Figure()
        for j, color in zip(variables, ["#3b82f6", "#8b5cf6", "#ec4899", "#10b981"]):
            fig2.add_trace(go.Bar(x=scenario_names, y=[y_sp[s][j] for s in scenarios], name=f"Hạng mục {j}", marker_color=color))
            
        fig2.update_layout(
            barmode="stack", title="Phân bổ ngân sách dự phòng (15,000 tỷ) ở Giai đoạn 2",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e2e8f0"), height=400
        )
        st.plotly_chart(fig2, use_container_width=True)
        
        # NÂNG CẤP SÁNG TẠO: BOX PLOT (PHÂN TÁN RỦI RO)
        st.markdown("#### Phân tán Rủi ro: Biến động Đầu tư Giai đoạn 2")
        box_data = []
        for s in scenarios:
            for j in variables:
                box_data.append({"Kịch bản": s, "Hạng mục": f"Đầu tư {j}", "Giá trị": y_sp[s][j]})
                
        df_box = pd.DataFrame(box_data)
        fig_box = go.Figure()
        for j, color in zip(variables, ["#3b82f6", "#8b5cf6", "#ec4899", "#10b981"]):
            fig_box.add_trace(go.Box(
                y=df_box[df_box["Hạng mục"] == f"Đầu tư {j}"]["Giá trị"],
                name=f"Hạng mục {j}", marker_color=color, boxpoints='all', jitter=0.3, pointpos=-1.8
            ))
            
        fig_box.update_layout(
            title="Độ phân tán của từng hạng mục đầu tư qua 3 kịch bản",
            yaxis_title="Giá trị đầu tư Stage 2",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e2e8f0"), height=400
        )
        st.plotly_chart(fig_box, use_container_width=True)

    with tabs[2]:
        st.markdown("""
        ### Đánh giá Mô hình Bất định
        | Chỉ số | Giá trị | Ý nghĩa |
        |---|---|---|
        | **WS (Wait-and-see)** | {:,.0f} | Mục tiêu tối đa nếu Chính phủ có thể dự báo chính xác 100% kịch bản |
        | **SP (Stochastic)** | {:,.0f} | Mục tiêu tối đa khi ra quyết định dưới rủi ro xác suất |
        | **EEV (Expected EV)** | {:,.0f} | Mục tiêu nếu áp dụng kết quả của mô hình EV vào thực tế bất định |
        | **EVPI (WS - SP)** | {:,.0f} | Giá trị của thông tin hoàn hảo. Mức tối đa Chính phủ nên chi để mua dự báo. |
        | **VSS (SP - EEV)** | {:,.0f} | Lợi ích mang lại do áp dụng tư duy xác suất thay vì chỉ tính trung bình. |
        """.format(obj_ws_expected, obj_sp, obj_eev, EVPI, VSS))

    # ── DISCUSSION & AI AGENT ─────────────────────────────────────────
    st.divider()
    with st.expander("💬 Câu hỏi thảo luận chính sách", expanded=True):
        st.markdown("""
        **Thảo luận nhóm:**
        1. So với lời giải xác định (EV), lời giải ngẫu nhiên (SP) có xu hướng đầu tư vào Vốn nhân lực (H) nhiều hơn hay ít hơn? Tại sao sự khác biệt này lại xuất hiện dựa trên ràng buộc Stage 2 ($y_{AI} \le 0.5 x_H$)?
        2. VSS dương nói lên điều gì về giá trị của tư duy xác suất trong hoạch định chính sách Việt Nam? Nếu VSS = 0 thì điều gì xảy ra?
        3. Cú sốc bão Yagi (2024) hay đại dịch COVID-19 cho thấy bài học gì? Liệu Việt Nam có đang "dưới đầu tư" vào nhân lực số như một hàng hóa bảo hiểm (insurance good)?
        """)

        
    prompt = f"""
    Dựa trên kết quả Quy hoạch ngẫu nhiên hai giai đoạn (Stochastic Programming):
    - Đầu tư H ở Stage 1 (SP): {x_sp['H']:,.0f} tỷ. Đầu tư H ở Stage 1 (EV): {x_ev['H']:,.0f} tỷ.
    - Đầu tư AI ở Stage 1 (SP): {x_sp['AI']:,.0f} tỷ. Đầu tư AI ở Stage 1 (EV): {x_ev['AI']:,.0f} tỷ.
    - Giá trị VSS = {VSS:,.0f}. Giá trị EVPI = {EVPI:,.0f}.
    - Các kịch bản: Lạc quan (30%), Cơ sở (45%), Bi quan (20%), Khủng hoảng (5%). 
    Trong khủng hoảng, hệ số H tăng (1.10) trong khi I, D, AI giảm mạnh.
        
    Hãy trả lời 3 câu hỏi thảo luận trên. Nhấn mạnh việc SP dự phòng Vốn nhân lực (H) từ Stage 1 để tạo "quyền chọn" (option value) cho việc nâng cấp AI ở Stage 2, cũng như khả năng chống chịu của H trong khủng hoảng.
    """
    render_ai_panel("Stochastic LP Hai giai đoạn", prompt)
