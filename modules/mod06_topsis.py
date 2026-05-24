"""
modules/mod06_topsis.py
Bài 6: TOPSIS – Xếp hạng 6 vùng kinh tế theo mức độ ưu tiên đầu tư AI
"""
import streamlit as st
import numpy as np
import pandas as pd
from core import load_regions, render_ai_panel, bar_chart, radar_chart, COLORS
import plotly.graph_objects as go

CRITERIA = [
    ("grdp_per_capita_million_VND", "GRDP/người",    True),
    ("fdi_registered_billion_USD",  "FDI",            True),
    ("digital_index_0_100",         "Số hóa",         True),
    ("ai_readiness_0_100",          "AI Readiness",   True),
    ("trained_labor_pct",           "LĐ đào tạo",    True),
    ("rd_intensity_pct",            "R&D",            True),
    ("internet_penetration_pct",    "Internet",       True),
    ("gini_coef",                   "Gini",           False),  # cost
]

def entropy_weights(X):
    """Tính trọng số khách quan bằng phương pháp Entropy."""
    P = X / X.sum(axis=0)
    k = 1.0 / np.log(len(X))
    E = -k * np.nansum(P * np.log(P + 1e-12), axis=0)
    d = 1 - E
    return d / d.sum()

def topsis(matrix: np.ndarray, weights: np.ndarray, is_benefit: list):
    """Thuật toán TOPSIS."""
    # Bước 1: Chuẩn hóa vector
    norms = np.sqrt((matrix ** 2).sum(axis=0))
    R = matrix / (norms + 1e-12)

    # Bước 2: Nhân trọng số
    V = R * weights

    # Bước 3: Tìm A* (Ideal) và A- (Anti-Ideal)
    A_pos = np.where(is_benefit, V.max(axis=0), V.min(axis=0))
    A_neg = np.where(is_benefit, V.min(axis=0), V.max(axis=0))

    # Bước 4: Tính khoảng cách
    D_pos = np.sqrt(((V - A_pos) ** 2).sum(axis=1))
    D_neg = np.sqrt(((V - A_neg) ** 2).sum(axis=1))

    # Bước 5: Tính hệ số gần gũi C*
    C = D_neg / (D_pos + D_neg + 1e-12)
    return C, D_pos, D_neg, V

def slope_chart(df, col1, col2, labels, title="So sánh Xếp hạng"):
    """Vẽ biểu đồ Slope (Dumbbell) so sánh 2 bộ xếp hạng."""
    fig = go.Figure()
    
    # Define colors for lines based on rank change
    for i, row in df.iterrows():
        y0, y1 = row[col1], row[col2]
        color = COLORS["success"] if y1 < y0 else (COLORS["danger"] if y1 > y0 else COLORS["muted"])
        
        fig.add_trace(go.Scatter(
            x=["Chuyên gia", "Entropy"],
            y=[y0, y1],
            mode="lines+markers+text",
            text=[f"{row[labels]} ({y0})", f"{row[labels]} ({y1})"],
            textposition=["middle left", "middle right"],
            line=dict(color=color, width=3),
            marker=dict(size=10),
            name=row[labels]
        ))

    fig.update_layout(
        title=title,
        yaxis=dict(autorange="reversed", title="Hạng (1 = Tốt nhất)", showgrid=False, zeroline=False, showticklabels=False),
        xaxis=dict(showgrid=False, zeroline=False),
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e2e8f0"), height=500,
        margin=dict(l=150, r=150)
    )
    return fig

def run():
    st.header("📏 Bài 6: TOPSIS – Xếp Hạng 6 Vùng Ưu Tiên Đầu Tư AI")
    st.markdown("""
    **Quy trình TOPSIS & Entropy**:
    1. Xác định trọng số khách quan bằng **phương pháp Entropy** hoặc sử dụng trọng số **Chuyên gia**.
    2. Đo lường khoảng cách đến **Giải pháp lý tưởng** ($A^*$) và **Phản lý tưởng** ($A^-$).
    3. Xếp hạng thông qua hệ số gần gũi tương đối $C^*$.
    """)

    regions = load_regions()
    n_crit = len(CRITERIA)
    is_benefit = [c[2] for c in CRITERIA]
    matrix = regions[[c[0] for c in CRITERIA]].values.astype(float)
    
    # ── COMPUTE ENTROPY WEIGHTS ────────────────────────────────────────
    # Chuẩn hóa dữ liệu Min-Max trước khi tính Entropy (cần giá trị >= 0)
    matrix_norm = np.zeros_like(matrix)
    for j in range(n_crit):
        v = matrix[:, j]
        if is_benefit[j]:
            matrix_norm[:, j] = (v - v.min()) / (v.max() - v.min() + 1e-9)
        else:
            matrix_norm[:, j] = (v.max() - v) / (v.max() - v.min() + 1e-9)
    
    # Thay thế 0 bằng số rất nhỏ để tính log
    matrix_norm[matrix_norm == 0] = 1e-6
    ent_weights = entropy_weights(matrix_norm)

    # ── SIDEBAR PARAMS ───────────────────────────────────────────────────────
    st.sidebar.markdown("### ⚙️ Trọng số Chuyên Gia")
    raw_w = []
    default_w = [0.10, 0.10, 0.15, 0.20, 0.15, 0.15, 0.05, 0.10]
    
    for i, (col, label, benefit) in enumerate(CRITERIA):
        w = st.sidebar.slider(
            f"{'✅' if benefit else '❌'} {label}",
            0.0, 1.0, default_w[i], 0.05, key=f"topsis_w_{col}"
        )
        raw_w.append(w)
        
    raw_w = np.array(raw_w)
    if raw_w.sum() == 0:
        exp_weights = np.ones(n_crit) / n_crit
    else:
        exp_weights = raw_w / raw_w.sum()

    method = st.sidebar.radio("Sử dụng trọng số:", ["Chuyên gia", "Entropy (Khách quan)"], index=0)
    current_weights = exp_weights if method == "Chuyên gia" else ent_weights

    # ── COMPUTE TOPSIS ───────────────────────────────────────────────────────
    # Tính cho bộ trọng số đang chọn
    C, D_pos, D_neg, V_weighted = topsis(matrix, current_weights, np.array(is_benefit))
    ranks = pd.Series(C).rank(ascending=False).astype(int)

    # Tính cho bộ trọng số kia để so sánh
    C_exp, _, _, _ = topsis(matrix, exp_weights, np.array(is_benefit))
    ranks_exp = pd.Series(C_exp).rank(ascending=False).astype(int)
    
    C_ent, _, _, _ = topsis(matrix, ent_weights, np.array(is_benefit))
    ranks_ent = pd.Series(C_ent).rank(ascending=False).astype(int)

    result_df = pd.DataFrame({
        "Vùng": regions["region_name_vi"],
        "Hạng (Chuyên gia)": ranks_exp,
        "Hạng (Entropy)": ranks_ent,
        "C*": C.round(4),
        "D+ (Xa Lý Tưởng)": D_pos.round(4),
        "D- (Xa Phản Lý Tưởng)": D_neg.round(4),
    }).sort_values(f"Hạng ({method})").reset_index(drop=True)

    # ── DISPLAY ───────────────────────────────────────────────────────
    tabs = st.tabs(["🏆 Xếp hạng TOPSIS", "📈 Slope Chart (So sánh)", "⚖️ Phân phối Trọng số"])

    with tabs[0]:
        st.markdown(f"### Bảng xếp hạng theo: **{method}**")
        st.dataframe(
            result_df[["Vùng", f"Hạng ({method})", "C*", "D+ (Xa Lý Tưởng)", "D- (Xa Phản Lý Tưởng)"]]
            .style.background_gradient(subset=["C*"], cmap="Blues"),
            use_container_width=True, hide_index=True
        )

        fig = go.Figure(go.Bar(
            y=result_df["Vùng"][::-1],
            x=result_df["C*"][::-1],
            orientation="h",
            marker=dict(
                color=result_df["C*"][::-1],
                colorscale=[[0, "#0f1117"], [0.5, "#6366f1"], [1, "#06b6d4"]],
                showscale=True,
            ),
        ))
        fig.update_layout(
            title="Chỉ số C* (Closeness to Ideal)",
            xaxis_title="C*", yaxis_title="Vùng",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e2e8f0"), height=400,
        )
        st.plotly_chart(fig, use_container_width=True)

        # NÂNG CẤP SÁNG TẠO: BUBBLE CHART
        st.markdown("#### Tương quan giữa Mức độ sẵn sàng AI (C*) và Nền tảng Kinh tế")
        bubble_df = pd.merge(result_df, regions, left_on="Vùng", right_on="region_name_vi")
        fig_bubble = go.Figure(go.Scatter(
            x=bubble_df["C*"], 
            y=bubble_df["grdp_trillion_VND"],
            mode='markers+text',
            text=bubble_df["Vùng"],
            textposition="top center",
            marker=dict(
                size=bubble_df["fdi_billion_usd"],
                sizemode='area',
                sizeref=2.*max(bubble_df["fdi_billion_usd"])/(40.**2) if max(bubble_df["fdi_billion_usd"]) > 0 else 1,
                sizemin=4,
                color=bubble_df["C*"],
                colorscale='Viridis',
                showscale=True,
                line=dict(width=1, color='white')
            )
        ))
        fig_bubble.update_layout(
            title="Bubble Chart: Điểm TOPSIS vs GRDP (Kích thước bọt khí: Vốn FDI)",
            xaxis_title="Điểm TOPSIS (C*)",
            yaxis_title="GRDP (nghìn tỷ VND)",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e2e8f0"), height=500
        )
        st.plotly_chart(fig_bubble, use_container_width=True)

    with tabs[1]:
        st.markdown("### Sự dịch chuyển thứ hạng: Chuyên gia vs Entropy")
        st.caption("Đường màu xanh lá: Tăng hạng | Đỏ: Tụt hạng | Xám: Giữ nguyên")
        
        # Merge để lấy rank 2 bên cho Slope chart
        slope_df = pd.DataFrame({
            "Vùng": regions["region_name_vi"],
            "Rank_Exp": ranks_exp,
            "Rank_Ent": ranks_ent
        })
        fig_slope = slope_chart(slope_df, "Rank_Exp", "Rank_Ent", "Vùng", "Biến động Xếp hạng Vùng")
        st.plotly_chart(fig_slope, use_container_width=True)

    with tabs[2]:
        col1, col2 = st.columns(2)
        with col1:
            fig_w_exp = bar_chart([c[1] for c in CRITERIA], exp_weights.tolist(), "Trọng số Chuyên gia", "", "")
            st.plotly_chart(fig_w_exp, use_container_width=True)
        with col2:
            fig_w_ent = bar_chart([c[1] for c in CRITERIA], ent_weights.tolist(), "Trọng số Entropy (Từ dữ liệu)", "", "")
            st.plotly_chart(fig_w_ent, use_container_width=True)

    # ── DISCUSSION & AI AGENT ─────────────────────────────────────────
    st.divider()
    with st.expander("💬 Câu hỏi thảo luận chính sách", expanded=True):
        st.markdown("""
        **Thảo luận nhóm:**
        1. Vùng nào dẫn đầu theo TOPSIS với trọng số chuyên gia? Đây có phải vùng nên triển khai trung tâm AI quốc gia đầu tiên không?
        2. Khi dùng trọng số Entropy, vùng nào có sự thay đổi xếp hạng lớn nhất? Vì sao phương pháp Entropy lại đánh giá tiêu chí đó cao/thấp hơn chuyên gia?
        3. TOPSIS giả định độc lập tuyến tính giữa các tiêu chí. Trong thực tế, AI Readiness và Internet penetration có tương quan rất cao. Điều này ảnh hưởng đến kết quả ra sao? Đề xuất cách xử lý.
        """)

        
    best_exp = result_df[result_df["Hạng (Chuyên gia)"] == 1]["Vùng"].values[0]
    best_ent = result_df[result_df["Hạng (Entropy)"] == 1]["Vùng"].values[0]
        
    prompt = f"""
    Dựa trên kết quả TOPSIS xếp hạng vùng ưu tiên đầu tư AI:
    - Vùng số 1 (Chuyên gia): {best_exp}
    - Vùng số 1 (Entropy): {best_ent}
    - Trọng số Chuyên gia: {dict(zip([c[1] for c in CRITERIA], exp_weights.round(3).tolist()))}
    - Trọng số Entropy: {dict(zip([c[1] for c in CRITERIA], ent_weights.round(3).tolist()))}
        
    Hãy trả lời 3 câu hỏi thảo luận trên. Tập trung so sánh tính chủ quan của Chuyên gia vs tính khách quan mù quáng của Entropy (chỉ dựa trên phương sai dữ liệu), và vấn đề đa cộng tuyến (multicollinearity) trong MCDM.
    """
    render_ai_panel("TOPSIS Xếp hạng Vùng", prompt)
