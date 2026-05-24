"""
modules/mod05_mip.py
Bài 5: MIP – Lựa chọn dự án đầu tư chuyển đổi số quốc gia (Knapsack 15 dự án)
"""
import streamlit as st
import numpy as np
import pandas as pd
import pulp
import plotly.graph_objects as go
from core import render_ai_panel, COLORS

def run():
    st.header("🔢 Bài 5: MIP – Lựa Chọn 15 Dự Án Chuyển Đổi Số")
    st.markdown("""
    **Bài toán Knapsack nguyên hỗn hợp (MIP)**:
    - **Mục tiêu**: Tối đa hóa tổng lợi ích (NPV) từ các dự án được chọn: $\\max \\sum B_i \\cdot y_i$
    - **Ràng buộc**: Ngân sách tổng, ngân sách phân kỳ năm 1-2, loại trừ lẫn nhau (C3), tiên quyết (C4, C5), 
    bắt buộc (C6), giới hạn số lượng dự án (C7).
    """)

    # ── DỮ LIỆU DỰ ÁN ────────────────────────────────────────────────────────
    # Dữ liệu từ context2.md
    projects_data = [
        {"id": 1, "name": "P1 Trung tâm dữ liệu quốc gia Hòa Lạc", "domain": "Hạ tầng", "cost": 12000, "cost12": 8500, "benefit": 21500, "prob": 0.85},
        {"id": 2, "name": "P2 Trung tâm dữ liệu quốc gia phía Nam", "domain": "Hạ tầng", "cost": 11500, "cost12": 7500, "benefit": 20800, "prob": 0.85},
        {"id": 3, "name": "P3 Hệ thống 5G phủ sóng toàn quốc", "domain": "Hạ tầng", "cost": 18000, "cost12": 12000, "benefit": 32500, "prob": 0.85},
        {"id": 4, "name": "P4 Hệ thống định danh điện tử VNeID 2.0", "domain": "Chính phủ số", "cost": 4500, "cost12": 3500, "benefit": 9200, "prob": 0.75},
        {"id": 5, "name": "P5 Cổng dịch vụ công quốc gia v3", "domain": "Chính phủ số", "cost": 3200, "cost12": 2500, "benefit": 6800, "prob": 0.75},
        {"id": 6, "name": "P6 Y tế số quốc gia (hồ sơ sức khỏe)", "domain": "Y tế số", "cost": 5800, "cost12": 4000, "benefit": 11400, "prob": 0.80},
        {"id": 7, "name": "P7 Giáo dục số K-12 toàn quốc", "domain": "Giáo dục", "cost": 6500, "cost12": 4500, "benefit": 12200, "prob": 0.80},
        {"id": 8, "name": "P8 Trung tâm AI quốc gia + supercomputing", "domain": "AI", "cost": 15000, "cost12": 9000, "benefit": 28500, "prob": 0.65},
        {"id": 9, "name": "P9 Sandbox tài chính số (fintech)", "domain": "Tài chính số", "cost": 2500, "cost12": 1800, "benefit": 5800, "prob": 0.80},
        {"id": 10, "name": "P10 Logistics thông minh + cảng biển số", "domain": "Logistics", "cost": 7200, "cost12": 5000, "benefit": 13800, "prob": 0.80},
        {"id": 11, "name": "P11 Nông nghiệp số ĐBSCL", "domain": "Nông nghiệp", "cost": 4800, "cost12": 3500, "benefit": 8500, "prob": 0.80},
        {"id": 12, "name": "P12 Đào tạo 50.000 kỹ sư AI/bán dẫn", "domain": "Nhân lực", "cost": 8500, "cost12": 5500, "benefit": 16200, "prob": 0.80},
        {"id": 13, "name": "P13 Khu CN bán dẫn Bắc Ninh - Bắc Giang", "domain": "Bán dẫn", "cost": 20000, "cost12": 13000, "benefit": 35000, "prob": 0.65},
        {"id": 14, "name": "P14 An ninh mạng quốc gia (SOC)", "domain": "An ninh", "cost": 3800, "cost12": 2800, "benefit": 7500, "prob": 0.80},
        {"id": 15, "name": "P15 Open Data + dữ liệu mở quốc gia", "domain": "Dữ liệu", "cost": 1500, "cost12": 1200, "benefit": 3800, "prob": 0.80}
    ]
    df = pd.DataFrame(projects_data)
    n = len(df)
    P = df["id"].tolist()

    # ── SIDEBAR PARAMS ───────────────────────────────────────────────────────
    st.sidebar.markdown("### ⚙️ Ngân sách & Ràng buộc")
    budget_5y = st.sidebar.number_input("Ngân sách 5 năm (tỷ VNĐ)", 50000, 150000, 80000, 5000, key="mip_b5")
    budget_2y = st.sidebar.number_input("Ngân sách năm 1-2 (tỷ VNĐ)", 20000, 80000, 40000, 5000, key="mip_b2")
    
    st.sidebar.markdown("### 🎲 Rủi ro dự án")
    use_expected = st.sidebar.checkbox("Sử dụng Lợi ích kỳ vọng (Expected Benefit = P * B)", value=False)
    
    st.sidebar.markdown("### 🔒 Tùy chỉnh ràng buộc")
    force_p1_p2 = st.sidebar.checkbox("Bắt buộc chọn cả P1 và P2 (Redundancy)", value=False)
    force_p14 = st.sidebar.checkbox("Bắt buộc P14 (An ninh mạng)", value=True)
    min_proj = st.sidebar.slider("Số dự án tối thiểu", 1, 15, 7, 1)
    max_proj = st.sidebar.slider("Số dự án tối đa", min_proj, 15, 11, 1)

    # ── SOLVE MIP ─────────────────────────────────────────────────────────
    def solve_project_selection():
        prob = pulp.LpProblem("VN_Project_Selection", pulp.LpMaximize)
        y = pulp.LpVariable.dicts("y", P, cat="Binary")
        
        # Benefit array
        if use_expected:
            benefits = {row["id"]: row["benefit"] * row["prob"] for _, row in df.iterrows()}
        else:
            benefits = {row["id"]: row["benefit"] for _, row in df.iterrows()}
            
        costs = {row["id"]: row["cost"] for _, row in df.iterrows()}
        costs12 = {row["id"]: row["cost12"] for _, row in df.iterrows()}
        
        # Objective
        prob += pulp.lpSum(benefits[i] * y[i] for i in P)
        
        # Constraints
        prob += pulp.lpSum(costs[i] * y[i] for i in P) <= budget_5y  # C1
        prob += pulp.lpSum(costs12[i] * y[i] for i in P) <= budget_2y # C2
        
        if force_p1_p2:
            prob += y[1] == 1
            prob += y[2] == 1
        else:
            prob += y[1] + y[2] <= 1 # C3
            
        prob += y[8] <= y[12]  # C4: P8 (AI) cần P12 (Đào tạo)
        prob += y[13] <= y[12] # C5: P13 (Bán dẫn) cần P12 (Đào tạo)
        prob += y[4] + y[5] >= 1 # C6a: Ít nhất 1 chính phủ số
        
        if force_p14:
            prob += y[14] >= 1 # C6b: An ninh mạng
            
        prob += pulp.lpSum(y[i] for i in P) >= min_proj # C7
        prob += pulp.lpSum(y[i] for i in P) <= max_proj
        
        status = prob.solve(pulp.PULP_CBC_CMD(msg=0))
        
        if prob.status == 1:
            selected = [i for i in P if y[i].value() > 0.5]
            obj_val = pulp.value(prob.objective)
            total_cost = sum(costs[i] for i in selected)
            return selected, obj_val, total_cost, "Optimal"
        else:
            return [], 0, 0, "Infeasible"

    selected_ids, obj_val, total_cost, status = solve_project_selection()

    # ── DISPLAY ───────────────────────────────────────────────────────
    if status == "Optimal":
        st.success(f"✅ Tìm thấy tổ hợp tối ưu | Tổng lợi ích (NPV) = **{obj_val:,.0f}** tỷ | Tổng chi phí = **{total_cost:,.0f}** tỷ")
    else:
        st.error("❌ Bài toán vô nghiệm (Infeasible). Hãy nới lỏng ngân sách hoặc các ràng buộc.")
        st.stop()

    tabs = st.tabs(["📋 Danh mục Dự án", "🌊 Waterfall Lợi ích", "🕸️ Mạng lưới Dự án", "📈 So sánh ROI"])

    selected_df = df[df["id"].isin(selected_ids)].copy()
    rejected_df = df[~df["id"].isin(selected_ids)].copy()

    with tabs[0]:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Số dự án chọn", f"{len(selected_ids)}/{len(P)}")
        col2.metric("Ngân sách còn dư", f"{budget_5y - total_cost:,.0f} tỷ")
        col3.metric("Tỷ suất Lợi ích/Chi phí", f"{(obj_val / total_cost if total_cost > 0 else 0):.2f}")
        col4.metric("Loại lợi ích", "Kỳ vọng (Risk-adjusted)" if use_expected else "Danh nghĩa")

        st.markdown("### ✅ Danh sách dự án được CHỌN")
        st.dataframe(
            selected_df[["id", "name", "domain", "cost", "cost12", "benefit", "prob"]]
            .style.background_gradient(subset=["cost", "benefit"], cmap="Blues"),
            use_container_width=True, hide_index=True
        )

        st.markdown("### ❌ Danh sách dự án BỊ LOẠI")
        st.dataframe(
            rejected_df[["id", "name", "domain", "cost", "benefit"]]
            .style.applymap(lambda _: "color: #94a3b8;"),
            use_container_width=True, hide_index=True
        )

    with tabs[1]:
        st.markdown("### Waterfall: Đóng góp lợi ích cộng dồn của từng dự án")
        if len(selected_df) > 0:
            # Sort by benefit descending for better waterfall visually
            sorted_sel = selected_df.sort_values("benefit", ascending=False)
            
            x_vals = sorted_sel["name"].tolist() + ["Tổng Lợi Ích (NPV)"]
            
            y_vals = []
            for _, row in sorted_sel.iterrows():
                if use_expected:
                    y_vals.append(row["benefit"] * row["prob"])
                else:
                    y_vals.append(row["benefit"])
            
            y_vals.append(sum(y_vals)) # Total
            
            measures = ["relative"] * len(sorted_sel) + ["total"]
            
            fig_w = go.Figure(go.Waterfall(
                name="2026-2030", orientation="v",
                measure=measures,
                x=[n.split(" ")[0] for n in x_vals], # Chỉ lấy mã dự án (VD: P1, P3) cho ngắn gọn trên trục X
                y=y_vals,
                textposition="outside",
                text=[f"{v/1000:.1f}k" for v in y_vals],
                decreasing={"marker":{"color": COLORS["danger"]}},
                increasing={"marker":{"color": COLORS["success"]}},
                totals={"marker":{"color": COLORS["primary"]}}
            ))
            
            fig_w.update_layout(
                title="Waterfall Chart - Đóng góp Lợi ích (NPV) từ các dự án",
                xaxis_title="Dự án", yaxis_title="Tỷ VNĐ",
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e2e8f0"), height=450
            )
            st.plotly_chart(fig_w, use_container_width=True)

    with tabs[2]:
        st.markdown("### Mạng lưới Quan hệ Dự án (Network Graph)")
        st.markdown("Biểu đồ thể hiện mối quan hệ phụ thuộc giữa các dự án. **Các nút sáng màu** là dự án ĐƯỢC CHỌN. Mũi tên chỉ ra dự án yêu cầu (VD: P8 cần P12).")
        
        # Tạo toạ độ cứng cho 15 dự án (dạng lưới 3x5)
        # Các liên kết: P8 -> P12, P13 -> P12, P1 <--> P2 (độc quyền)
        nodes = {
            1: (1, 3), 2: (1, 2), 3: (1, 1), 4: (2, 3), 5: (2, 2),
            6: (2, 1), 7: (3, 3), 8: (3, 2), 9: (3, 1), 10: (4, 3),
            11: (4, 2), 12: (4, 1), 13: (5, 3), 14: (5, 2), 15: (5, 1)
        }
        edges = [(8, 12), (13, 12)] # Phụ thuộc (source -> target)
        conflicts = [(1, 2)] # Xung đột (độc quyền)
        
        node_x = []
        node_y = []
        node_text = []
        node_color = []
        
        for i in range(1, 16):
            node_x.append(nodes[i][0])
            node_y.append(nodes[i][1])
            name = df[df["id"]==i]["name"].values[0]
            node_text.append(name)
            if i in selected_ids:
                node_color.append(COLORS["accent"])
            else:
                node_color.append(COLORS["muted"])
                
        fig_net = go.Figure()
        
        # Vẽ liên kết phụ thuộc
        for edge in edges:
            x0, y0 = nodes[edge[0]]
            x1, y1 = nodes[edge[1]]
            fig_net.add_trace(go.Scatter(x=[x0, x1, None], y=[y0, y1, None], mode='lines', line=dict(width=2, color=COLORS["success"]), hoverinfo='none', showlegend=False))
            
        # Vẽ liên kết xung đột
        for c in conflicts:
            x0, y0 = nodes[c[0]]
            x1, y1 = nodes[c[1]]
            fig_net.add_trace(go.Scatter(x=[x0, x1, None], y=[y0, y1, None], mode='lines', line=dict(width=2, color=COLORS["danger"], dash='dash'), hoverinfo='none', showlegend=False))
            
        # Vẽ nodes
        fig_net.add_trace(go.Scatter(
            x=node_x, y=node_y, mode='markers+text',
            text=[f"P{i}" for i in range(1, 16)], textposition="top center",
            hovertext=node_text, hoverinfo='text',
            marker=dict(size=30, color=node_color, line=dict(width=2, color="white")),
            showlegend=False
        ))
        
        # Dummy traces cho legend
        fig_net.add_trace(go.Scatter(x=[None], y=[None], mode='lines', line=dict(color=COLORS["success"], width=2), name="Ràng buộc Phụ thuộc (cần có)"))
        fig_net.add_trace(go.Scatter(x=[None], y=[None], mode='lines', line=dict(color=COLORS["danger"], width=2, dash='dash'), name="Ràng buộc Xung đột (không cùng chọn)"))
        fig_net.add_trace(go.Scatter(x=[None], y=[None], mode='markers', marker=dict(size=15, color=COLORS["accent"]), name="Dự án ĐƯỢC chọn"))
        fig_net.add_trace(go.Scatter(x=[None], y=[None], mode='markers', marker=dict(size=15, color=COLORS["muted"]), name="Dự án BỊ LOẠI"))
        
        fig_net.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e2e8f0"), height=450,
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False)
        )
        st.plotly_chart(fig_net, use_container_width=True)

    with tabs[3]:
        st.markdown("### So sánh Hiệu quả Đầu tư (ROI) theo lĩnh vực")
        
        # Gom nhóm theo lĩnh vực
        domain_summary = selected_df.groupby("domain").agg({"cost": "sum", "benefit": "sum"}).reset_index()
        domain_summary["ROI"] = domain_summary["benefit"] / domain_summary["cost"]
        domain_summary = domain_summary.sort_values("ROI", ascending=False)
        
        fig_r = go.Figure(go.Bar(
            x=domain_summary["domain"], y=domain_summary["ROI"],
            text=domain_summary["ROI"].round(2), textposition='auto',
            marker_color=COLORS["accent"]
        ))
        fig_r.update_layout(
            title="Tỷ suất Sinh lời (Benefit / Cost) theo Lĩnh vực Đầu tư",
            xaxis_title="Lĩnh vực", yaxis_title="Hệ số ROI",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e2e8f0"), height=400
        )
        st.plotly_chart(fig_r, use_container_width=True)

    # ── DISCUSSION & AI AGENT ─────────────────────────────────────────
    st.divider()
    with st.expander("💬 Câu hỏi thảo luận chính sách", expanded=True):
        st.markdown("""
        **Thảo luận nhóm:**
        1. Vì sao mô hình thường bỏ qua dự án P15 (Open Data) dù tỷ suất lợi ích/chi phí (ROI) của nó rất cao? Đây có phải là kết quả mong muốn về mặt chính sách?
        2. Ràng buộc "bắt buộc P14 (an ninh mạng)" có làm giảm tổng lợi ích (Z*) không? Việc bắt buộc này có hợp lý không về khía cạnh an ninh quốc gia?
        3. Mô hình giả định các dự án độc lập về lợi ích. Trong thực tế, P8 (AI quốc gia) và P13 (Khu bán dẫn) có lợi ích cộng hưởng. Làm thế nào để mô hình hóa hiệu ứng cộng hưởng này?
        """)

        
    prompt = f"""
    Dựa trên kết quả bài toán Knapsack chọn dự án chuyển đổi số:
    - Ngân sách 5 năm: {budget_5y} tỷ. Đã chọn {len(selected_ids)} dự án, chi phí {total_cost} tỷ, NPV = {obj_val:,.0f} tỷ.
    - Dự án được chọn: {', '.join([f'P{i}' for i in selected_ids])}
    - Có sử dụng lợi ích kỳ vọng (phân tích rủi ro)? {'Có' if use_expected else 'Không'}
    - Bắt buộc P14? {'Có' if force_p14 else 'Không'}
        
    Hãy trả lời 3 câu hỏi thảo luận trên. Tập trung giải thích "Hiệu ứng kích thước (size effect)" trong bài toán Knapsack khiến các dự án ROI cao nhưng quy mô nhỏ bị loại khi bị kẹt vào ràng buộc số lượng dự án tối đa (C7).
    """
    render_ai_panel("MIP Chọn dự án (Knapsack)", prompt)
