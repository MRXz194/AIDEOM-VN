"""
modules/mod03_mcdm.py
Bài 3: Tính chỉ số ưu tiên ngành Priority_i cho 10 ngành Việt Nam (WSM / MCDM)
"""
import streamlit as st
import numpy as np
import pandas as pd
from core import load_sectors, render_ai_panel, radar_chart, heatmap, bar_chart, COLORS

CRITERIA = [
    ("growth_rate_2024_pct", "Tăng trưởng (%)", True),
    ("gdp_share_2024_pct", "Năng suất (GDP share)", True),
    ("spillover_coef_0_1", "Tính lan tỏa", True),
    ("export_billion_USD", "Xuất khẩu (tỷ USD)", True),
    ("labor_million", "Việc làm (tr người)", True),
    ("ai_readiness_0_100", "AI Readiness", True),
    ("automation_risk_pct", "Rủi ro tự động hóa", False),  # cost
]

def wsm_rank(df, criteria_info, weights):
    """Tính điểm WSM và xếp hạng với chuẩn hóa Min-Max."""
    scores = np.zeros(len(df))
    norm_matrix = []
    
    for i, (col, label, is_benefit) in enumerate(criteria_info):
        vals = df[col].values.astype(float)
        vmax, vmin = vals.max(), vals.min()
        if vmax > vmin:
            norm = (vals - vmin) / (vmax - vmin)
        else:
            norm = np.ones(len(vals))
            
        if not is_benefit:
            norm = 1 - norm  # Cost criterion inversion
            
        norm_matrix.append(norm)
        scores += weights[i] * norm
        
    return scores, np.array(norm_matrix).T

def run():
    st.header("🎯 Bài 3: MCDM – Đánh Giá Mức Độ Ưu Tiên Chuyển Đổi Số Của 10 Ngành")
    st.markdown("""
    **Mô hình toán học**:
    Sử dụng phương pháp Tổng có trọng số (WSM) kết hợp chuẩn hóa **Min-Max**.
    $Priority_i = \\sum_{j} w_j \\cdot \\tilde{x}_{ij}$
    """)

    sectors = load_sectors()
    n_crit = len(CRITERIA)

    # ── SIDEBAR PARAMS ───────────────────────────────────────────────────────
    st.sidebar.markdown("### ⚙️ Chọn Kịch Bản Trọng Số")
    strategy = st.sidebar.radio(
        "Định hướng ưu tiên:",
        ["Tùy chỉnh (WSM)", "Định hướng Tăng trưởng", "Định hướng Bao trùm"]
    )

    if strategy == "Tùy chỉnh (WSM)":
        st.sidebar.markdown("**Điều chỉnh trọng số (%)**")
        raw_w = []
        default_w = [15, 15, 20, 15, 10, 20, 15] # Gần giống context2.md (tổng 110)
        for i, (col, label, is_benefit) in enumerate(CRITERIA):
            w = st.sidebar.slider(label, 0, 100, default_w[i], 5, key=f"w_{col}")
            raw_w.append(w)
        raw_w = np.array(raw_w)
        if raw_w.sum() == 0:
            weights = np.ones(n_crit) / n_crit
        else:
            weights = raw_w / raw_w.sum()
    elif strategy == "Định hướng Tăng trưởng":
        # Ưu tiên tăng trưởng, năng suất, xuất khẩu
        raw_w = np.array([30, 25, 5, 30, 0, 10, 0])
        weights = raw_w / raw_w.sum()
        st.sidebar.info("Tập trung vào: Tăng trưởng (30%), Năng suất (25%), Xuất khẩu (30%).")
    else:
        # Định hướng Bao trùm
        # Ưu tiên việc làm, lan tỏa, giảm rủi ro
        raw_w = np.array([5, 5, 30, 0, 30, 0, 30])
        weights = raw_w / raw_w.sum()
        st.sidebar.success("Tập trung vào: Lan tỏa (30%), Việc làm (30%), Giảm rủi ro (30%).")

    # ── COMPUTE ───────────────────────────────────────────────────────
    scores, norm_mat = wsm_rank(sectors, CRITERIA, weights)
    ranks = pd.Series(scores).rank(ascending=False).astype(int)

    result_df = pd.DataFrame({
        "Xếp hạng": ranks,
        "Ngành": sectors["sector_name_vi"],
        "Điểm Ưu Tiên (Priority)": scores.round(4),
    }).sort_values("Xếp hạng").reset_index(drop=True)

    for col, label, _ in CRITERIA:
        result_df[label] = sectors[col].values

    tabs = st.tabs(["📊 Xếp hạng WSM", "🕸️ Đa tiêu chí (Radar)", "🔥 Ma trận Chuẩn hóa (Heatmap)", "🔀 Tọa độ Song song (Parallel)"])

    # ── TAB 1: Ranking ───────────────────────────────────────────────────────
    with tabs[0]:
        st.markdown(f"### Bảng xếp hạng theo kịch bản: **{strategy}**")
        st.dataframe(
            result_df[["Xếp hạng", "Ngành", "Điểm Ưu Tiên (Priority)"]].style
            .background_gradient(subset=["Điểm Ưu Tiên (Priority)"], cmap="Blues"),
            use_container_width=True, hide_index=True
        )
        
        fig = bar_chart(
            result_df["Ngành"].tolist(), result_df["Điểm Ưu Tiên (Priority)"].tolist(),
            title="Điểm Ưu Tiên Tổng Hợp WSM",
            xlabel="Ngành", ylabel="Điểm Ưu Tiên"
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── TAB 2: Radar ───────────────────────────────────────────────────────
    with tabs[1]:
        st.markdown("### So sánh Profile đa tiêu chí (Top 3 ngành)")
        top3_names = result_df.head(3)["Ngành"].tolist()
        radar_data = {}
        for name in top3_names:
            idx = sectors[sectors["sector_name_vi"] == name].index[0]
            radar_data[name] = norm_mat[idx].round(3).tolist()

        fig_r = radar_chart(
            [c[1] for c in CRITERIA], radar_data,
            title=f"Top 3 ngành ({strategy})"
        )
        st.plotly_chart(fig_r, use_container_width=True)

    # ── TAB 3: Heatmap ───────────────────────────────────────────────────────
    with tabs[2]:
        st.markdown("### Ma trận giá trị chuẩn hóa Min-Max (0-1)")
        st.caption("Màu sáng (vàng) thể hiện giá trị tốt (lợi ích cao hoặc rủi ro thấp).")
        
        fig_h = heatmap(
            norm_mat.tolist(),
            [c[1] for c in CRITERIA],
            sectors["sector_name_vi"].tolist(),
            title="Heatmap chuẩn hóa – Ngành × Tiêu chí"
        )
        st.plotly_chart(fig_h, use_container_width=True)

    # ── TAB 4: Parallel Coordinates ───────────────────────────────────────────────────────
    with tabs[3]:
        st.markdown("### 🔀 Tọa độ Song song (Parallel Coordinates)")
        st.caption("Trực quan hóa đa chiều cho Top 5 ngành. Mỗi đường gấp khúc đại diện cho một ngành chạy qua 5 tiêu chí đã chuẩn hóa (0-1).")
        
        top5_df = result_df.head(5).copy()
        
        # Build dimensions
        dims = []
        for i, c in enumerate(CRITERIA):
            dims.append(dict(
                range=[0, 1],
                label=c[1][:15] + "...", # Viết tắt cho gọn
                values=[norm_mat[sectors[sectors["sector_name_vi"] == row["Ngành"]].index[0]][i] for _, row in top5_df.iterrows()]
            ))
            
        fig_pc = go.Figure(data=
            go.Parcoords(
                line=dict(color=top5_df["Điểm Ưu Tiên (Priority)"], colorscale='Viridis', showscale=True),
                dimensions=dims,
                labelangle=-45
            )
        )
        
        fig_pc.update_layout(
            title="Parallel Coordinates: Đánh giá Trade-offs của Top 5 Ngành",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e2e8f0"),
            height=450
        )
        st.plotly_chart(fig_pc, use_container_width=True)

    # ── DISCUSSION & AI AGENT ─────────────────────────────────────────
    st.divider()
    with st.expander("💬 Câu hỏi thảo luận chính sách", expanded=True):
        st.markdown("""
        **Thảo luận nhóm:**
        1. Theo kết quả xếp hạng hiện tại, 3 ngành nào nên được ưu tiên đẩy mạnh chuyển đổi số và AI trước? Kết quả này có phù hợp với Nghị quyết 57-NQ/TW không?
        2. Tại sao ngành Khai khoáng có năng suất (GDP/người) rất cao nhưng thường không nằm trong nhóm ưu tiên khi xét đa tiêu chí?
        3. Phân tích sự khác biệt Top 3 giữa kịch bản "Định hướng Tăng trưởng" và "Định hướng Bao trùm". Bộ trọng số nên do ai quyết định: chuyên gia kỹ thuật, hội đồng chính sách, hay quy trình đối thoại công khai?
        """)

        
    top3 = result_df.head(3)["Ngành"].tolist()
    bot3 = result_df.tail(3)["Ngành"].tolist()
        
    prompt = f"""
    Dựa trên kết quả MCDM đánh giá mức độ ưu tiên CĐS của 10 ngành kinh tế:
    - Kịch bản đang chọn: {strategy}
    - Trọng số sử dụng: {dict(zip([c[1] for c in CRITERIA], weights.round(3).tolist()))}
    - Top 3 ngành ưu tiên nhất: {top3}
    - Bottom 3 ngành ưu tiên thấp nhất: {bot3}
        
    Hãy trả lời 3 câu hỏi thảo luận trên. Liên hệ trực tiếp với NQ 57-NQ/TW và thảo luận tính chính danh trong việc ấn định trọng số chính sách.
    """
    render_ai_panel("MCDM Ưu tiên Chuyển đổi số", prompt)
