"""
modules/mod07_pareto.py
Bài 7: Tối ưu đa mục tiêu Pareto với NSGA-II (Phân bổ 24 biến Vùng x Ngành)
"""
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from core import load_regions, render_ai_panel, COLORS

try:
    from pymoo.core.problem import ElementwiseProblem
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.operators.crossover.sbx import SBX
    from pymoo.operators.mutation.pm import PM
    from pymoo.optimize import minimize as pymoo_minimize
    PYMOO_OK = True
except ImportError:
    PYMOO_OK = False

def run():
    st.header("🌐 Bài 7: Tối Ưu Đa Mục Tiêu Pareto (NSGA-II)")
    st.markdown("""
    **Mô hình Phân bổ Ngân sách Đa mục tiêu (4 mục tiêu, 24 biến):**
    1. **$f_1$ (Tăng trưởng)**: Tối đa hóa đóng góp GDP.
    2. **$f_2$ (Bao trùm)**: Tối thiểu hóa bất bình đẳng vùng (Gini xấp xỉ bằng MAD).
    3. **$f_3$ (Môi trường)**: Tối thiểu hóa phát thải CO2 từ Hạ tầng & AI.
    4. **$f_4$ (An ninh)**: Tối thiểu hóa rủi ro dữ liệu ròng (Rủi ro AI - Giảm thiểu từ Nhân lực).
    """)

    regions = load_regions()
    region_names = regions["region_name_vi"].tolist()
    
    # Tham số cố định từ Bài 4 & Bài 7 (context2.md)
    beta = np.array([
        [1.15, 0.85, 0.55, 1.30],
        [0.95, 1.25, 1.40, 1.05],
        [1.05, 0.95, 0.85, 1.15],
        [1.20, 0.75, 0.45, 1.35],
        [0.90, 1.30, 1.55, 1.00],
        [1.10, 0.85, 0.65, 1.25]
    ])
    
    e = np.array([0.42, 0.55, 0.48, 0.32, 0.62, 0.38])
    rho = np.array([0.18, 0.45, 0.28, 0.12, 0.52, 0.22])
    sig = np.array([0.32, 0.28, 0.30, 0.35, 0.25, 0.30])
    
    class VietnamDigitalProblem(ElementwiseProblem):
        def __init__(self):
            # 24 biến, 4 mục tiêu, 25 ràng buộc bất phương trình
            super().__init__(n_var=24, n_obj=4, n_ieq_constr=14, xl=0.0, xu=12000.0)
            self.beta = beta
            self.e = e
            self.rho = rho
            self.sig = sig

        def _evaluate(self, x, out, *args, **kwargs):
            X = x.reshape(6, 4) # Hàng: 6 vùng, Cột: I, D, AI, H
            
            # f1: max GDP gain => min -f1
            f1 = -(self.beta * X).sum()
            
            # f2: min Bất bình đẳng (MAD của tổng ngân sách từng vùng)
            sums = X.sum(axis=1)
            f2 = np.abs(sums - sums.mean()).mean()
            
            # f3: min Phát thải (Hạ tầng + AI)
            f3 = (self.e * (X[:, 0] + X[:, 2])).sum()
            
            # f4: min Rủi ro an ninh ròng
            f4 = (self.rho * X[:, 2] - self.sig * X[:, 3]).sum()
            
            # Ràng buộc
            g = []
            # C1: Ngân sách tổng <= 50.000
            g.append(X.sum() - 50000.0)
            # C4: Sàn nhân lực số H >= 12.000
            g.append(12000.0 - X[:, 3].sum())
            # C2: Sàn vùng >= 5000 (6 ràng buộc)
            for i in range(6):
                g.append(5000.0 - sums[i])
            # C3: Trần vùng <= 12000 (6 ràng buộc)
            for i in range(6):
                g.append(sums[i] - 12000.0)
                
            out["F"] = [f1, f2, f3, f4]
            out["G"] = g

    # ── SIDEBAR PARAMS ───────────────────────────────────────────────────────
    st.sidebar.markdown("### ⚙️ Cấu hình NSGA-II")
    pop_size = st.sidebar.slider("Kích thước quần thể", 20, 200, 50, 10)
    n_gen = st.sidebar.slider("Số thế hệ tối ưu", 20, 300, 50, 10)
    
    st.sidebar.markdown("### ⚖️ Trọng số TOPSIS (Chọn nghiệm)")
    w_f1 = st.sidebar.slider("Tăng trưởng (f1)", 0.0, 1.0, 0.40, 0.05)
    w_f2 = st.sidebar.slider("Bao trùm (f2)", 0.0, 1.0, 0.25, 0.05)
    w_f3 = st.sidebar.slider("Môi trường (f3)", 0.0, 1.0, 0.20, 0.05)
    w_f4 = st.sidebar.slider("An ninh (f4)", 0.0, 1.0, 0.15, 0.05)
    topsis_w = np.array([w_f1, w_f2, w_f3, w_f4])
    topsis_w = topsis_w / topsis_w.sum()

    run_btn = st.button("▶ Chạy Thuật Toán NSGA-II", type="primary")

    if not PYMOO_OK:
        st.error("❌ **pymoo chưa cài đặt.**")
        return

    if run_btn or "nsga_res_b7" not in st.session_state:
        with st.spinner(f"Đang tiến hóa {n_gen} thế hệ..."):
            problem = VietnamDigitalProblem()
            algo = NSGA2(
                pop_size=pop_size,
                crossover=SBX(eta=15, prob=0.9),
                mutation=PM(eta=20),
                eliminate_duplicates=True,
            )
            res = pymoo_minimize(problem, algo, ("n_gen", n_gen), seed=42, verbose=False)
            st.session_state["nsga_res_b7"] = res

    res = st.session_state["nsga_res_b7"]
    
    if res.F is None:
        st.warning("Không tìm thấy nghiệm khả thi. Thử tăng kích thước quần thể hoặc thế hệ.")
        return
        
    F = res.F
    X = res.X
    
    # Khôi phục dấu thực cho f1 (Tăng trưởng)
    f1_vals = -F[:, 0]
    f2_vals = F[:, 1]
    f3_vals = F[:, 2]
    f4_vals = F[:, 3]

    st.success(f"✅ Tìm được **{len(F)}** giải pháp trên đường biên Pareto.")

    tabs = st.tabs(["🔮 Không gian Pareto 3D", "🔀 Parallel Coordinates", "🏆 Lựa chọn Thỏa hiệp"])

    with tabs[0]:
        st.markdown("### Khám phá không gian đánh đổi (Tăng trưởng vs Bao trùm vs Môi trường)")
        fig3d = go.Figure(go.Scatter3d(
            x=f1_vals, y=f2_vals, z=f3_vals, mode="markers",
            marker=dict(
                size=6,
                color=f4_vals, # Màu thể hiện f4 (An ninh ròng - càng thấp càng tốt)
                colorscale="Viridis",
                showscale=True,
                colorbar=dict(title="f4: Rủi ro DL", tickfont=dict(color="#e2e8f0"))
            ),
            hovertemplate="Tăng trưởng: %{x:.0f}<br>Gini (MAD): %{y:.0f}<br>CO2: %{z:.0f}<extra></extra>"
        ))
        fig3d.update_layout(
            scene=dict(
                xaxis_title="f1: Tăng trưởng (Max)",
                yaxis_title="f2: Gini (Min)",
                zaxis_title="f3: CO2 (Min)",
                bgcolor="rgba(0,0,0,0)",
            ),
            paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#e2e8f0"), height=600,
        )
        st.plotly_chart(fig3d, use_container_width=True)

    with tabs[1]:
        # NÂNG CẤP SÁNG TẠO: BẢNG TỶ LỆ ĐÁNH ĐỔI BIÊN (MRS)
        st.markdown("### Phân tích Tỷ lệ Đánh đổi Biên (Marginal Rate of Substitution - MRS)")
        st.caption("Cho biết: Để giảm 1 đơn vị Bất bình đẳng (Gini), quốc gia phải hy sinh bao nhiêu điểm Tăng trưởng?")
        
        # Sắp xếp theo Gini (f2) tăng dần
        sort_idx = np.argsort(f2_vals)
        f1_sorted = f1_vals[sort_idx]
        f2_sorted = f2_vals[sort_idx]
        
        df1 = np.diff(f1_sorted)
        df2 = np.diff(f2_sorted)
        
        # Tránh chia cho 0
        valid_idx = df2 > 1e-5
        mrs = np.zeros(len(df2))
        mrs[valid_idx] = df1[valid_idx] / df2[valid_idx]
        
        mrs_df = pd.DataFrame({
            "Mức Gini (f2)": f2_sorted[1:],
            "Mức Tăng trưởng (f1)": f1_sorted[1:],
            "Thay đổi Gini (Δf2)": df2,
            "Thay đổi Tăng trưởng (Δf1)": df1,
            "Tỷ lệ Đánh đổi (MRS = Δf1/Δf2)": mrs
        })
        
        # Lấy những điểm có sự đánh đổi thực sự (MRS > 0, tức là f1 tăng khi f2 tăng)
        mrs_df_valid = mrs_df[mrs_df["Tỷ lệ Đánh đổi (MRS = Δf1/Δf2)"] > 0].copy()
        
        if len(mrs_df_valid) > 0:
            st.dataframe(
                mrs_df_valid.style.background_gradient(subset=["Tỷ lệ Đánh đổi (MRS = Δf1/Δf2)"], cmap="Reds"),
                use_container_width=True, hide_index=True
            )
            st.info(f"💡 **Insight:** Ở vùng Gini trung bình, việc giảm thêm 1 đơn vị Gini sẽ làm mất khoảng **{mrs_df_valid['Tỷ lệ Đánh đổi (MRS = Δf1/Δf2)'].median():.2f}** điểm Tăng trưởng. Đây là Chi phí Cơ hội của Sự Công bằng (Price of Fairness).")
        else:
            st.warning("Không có đủ điểm dữ liệu đánh đổi biên rõ ràng trong không gian mẫu này.")
            
        st.markdown("---")
        
        st.markdown("### Biểu đồ Tọa độ Song song (Parallel Coordinates)")
        st.caption("Quan sát sự xung đột giữa 4 mục tiêu cùng lúc trên các giải pháp Pareto.")
        
        fig_pc = go.Figure(data=go.Parcoords(
            line=dict(color=f1_vals, colorscale="Turbo", showscale=True, colorbar=dict(title="Tăng trưởng")),
            dimensions=list([
                dict(label="f1: Tăng trưởng (Max)", values=f1_vals),
                dict(label="f2: Gini MAD (Min)", values=f2_vals),
                dict(label="f3: Phát thải CO2 (Min)", values=f3_vals),
                dict(label="f4: Rủi ro Dữ liệu (Min)", values=f4_vals)
            ])
        ))
        fig_pc.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#e2e8f0"), height=400,
        )
        st.plotly_chart(fig_pc, use_container_width=True)

    with tabs[2]:
        st.markdown("### Phương án Thỏa hiệp (Compromise Solution) - Ứng dụng TOPSIS")
        
        # TOPSIS implementation for selecting one solution from Pareto front
        # F contains [-f1, f2, f3, f4] which are all MINIMIZATION objectives natively in pymoo
        # So for TOPSIS, all these are "COST" criteria if we just use F directly
        
        F_norm = np.zeros_like(F)
        for j in range(4):
            c_min, c_max = F[:, j].min(), F[:, j].max()
            if c_max > c_min:
                F_norm[:, j] = (F[:, j] - c_min) / (c_max - c_min)
            else:
                F_norm[:, j] = 0
                
        # Since all columns in F are formulated as minimization, ideal point is 0, anti-ideal is 1
        V = F_norm * topsis_w
        A_ideal = np.zeros(4)
        A_anti = topsis_w
        
        D_pos = np.sqrt(((V - A_ideal) ** 2).sum(axis=1))
        D_neg = np.sqrt(((V - A_anti) ** 2).sum(axis=1))
        C_star = D_neg / (D_pos + D_neg + 1e-9)
        
        best_idx = np.argmax(C_star)
        best_X = X[best_idx].reshape(6, 4)
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("f1: Tăng trưởng", f"{f1_vals[best_idx]:,.0f} tỷ")
        col2.metric("f2: Gini (MAD)", f"{f2_vals[best_idx]:,.0f} tỷ")
        col3.metric("f3: Phát thải CO2", f"{f3_vals[best_idx]:,.0f}")
        col4.metric("f4: Rủi ro An ninh", f"{f4_vals[best_idx]:,.0f}")
        
        st.markdown("#### Chi tiết Phân bổ Ngân sách (Nghiệm thỏa hiệp)")
        df_best = pd.DataFrame(best_X, columns=["Hạ tầng số", "CĐS Doanh nghiệp", "Năng lực AI", "Nhân lực số"])
        df_best.insert(0, "Vùng", region_names)
        df_best["Tổng Vùng"] = df_best.iloc[:, 1:].sum(axis=1)
        
        st.dataframe(
            df_best.style.format(precision=0, thousands=",").background_gradient(subset=["Tổng Vùng"], cmap="Greens"),
            use_container_width=True, hide_index=True
        )
        
        st.info("💡 **Gợi ý chính sách**: Phương án trên cân bằng được sự phát triển nhanh của các vùng lõi và sự tụt hậu của các vùng rìa, trong khi vẫn kìm hãm phát thải CO2 và bảo đảm an ninh mạng.")

    # ── DISCUSSION & AI AGENT ─────────────────────────────────────────
    st.divider()
    with st.expander("💬 Câu hỏi thảo luận chính sách", expanded=True):
        st.markdown("""
        **Thảo luận nhóm:**
        1. Từ biểu đồ Parallel Coordinates, có thể thấy rõ sự xung đột (đường chéo chéo nhau) giữa Tăng trưởng (f1) và Bất bình đẳng (f2) không? Vì sao?
        2. Sự đánh đổi giữa f3 (Môi trường) và f1 (Tăng trưởng) có tuyến tính không? Nếu muốn giảm 10% phát thải, GDP sẽ giảm bao nhiêu?
        3. Trong thực tế quản lý nhà nước, ai sẽ là người ấn định các trọng số TOPSIS để chọn ra phương án thỏa hiệp cuối cùng?
        """)

        
    prompt = f"""
    Dựa trên kết quả tập Pareto NSGA-II phân bổ ngân sách 24 biến:
    - Tăng trưởng (f1) dao động từ {f1_vals.min():.0f} đến {f1_vals.max():.0f}
    - Bất bình đẳng (f2) dao động từ {f2_vals.min():.0f} đến {f2_vals.max():.0f}
    - Môi trường (f3) dao động từ {f3_vals.min():.0f} đến {f3_vals.max():.0f}
    - Trọng số thỏa hiệp TOPSIS: Tăng trưởng {w_f1}, Bao trùm {w_f2}, Môi trường {w_f3}, An ninh {w_f4}
    - Nghiệm thỏa hiệp chọn ra có Tăng trưởng = {f1_vals[best_idx]:.0f}, Gini = {f2_vals[best_idx]:.0f}
        
    Hãy phân tích 3 câu hỏi thảo luận trên. Liên kết với việc quá trình số hóa hiện tại tiêu tốn rất nhiều năng lượng (data centers) gây xung đột trực tiếp với cam kết Net Zero 2050.
    """
    render_ai_panel("NSGA-II Pareto Đa mục tiêu", prompt)
