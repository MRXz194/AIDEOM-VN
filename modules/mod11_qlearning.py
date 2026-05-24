"""
modules/mod11_qlearning.py
Bài 11: Học tăng cường (Q-learning) cho chính sách kinh tế thích nghi
"""
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from core import render_ai_panel, COLORS

class VietnamEconomyEnv:
    def __init__(self):
        self.T = 10
        self.action_space_n = 5
        self.observation_space_n = (3, 3, 3, 3) # GDP, Digital, AI, Unemployment
        
        self.allocation = {
            0: np.array([0.70, 0.10, 0.10, 0.10]), # Truyền thống
            1: np.array([0.40, 0.25, 0.15, 0.20]), # Cân bằng
            2: np.array([0.25, 0.45, 0.15, 0.15]), # Số hóa nhanh
            3: np.array([0.20, 0.20, 0.45, 0.15]), # AI dẫn dắt
            4: np.array([0.30, 0.20, 0.10, 0.40])  # Bao trùm
        }
        self.w = np.array([0.40, 0.25, 0.20, 0.15])
        self.budget = 1000 # Nghìn tỷ/năm

    def reset(self):
        # Initial State: GDP_growth=medium(1), D=medium(1), AI=low(0), U=medium(1)
        self.state = [1, 1, 0, 1]
        self.t = 0
        self.K = 27500; self.D = 20.3; self.AI = 86; self.H = 30
        self.Y = self._calc_Y()
        return tuple(self.state)

    def _calc_Y(self):
        # Simple Cobb-Douglas evaluation
        return (self.K**0.33) * (54.0**0.42) * (self.D**0.10) * (self.AI**0.08) * (self.H**0.07)

    def step(self, action):
        a = self.allocation[action]
        
        # Cập nhật vốn
        self.K += a[0] * self.budget
        self.D += a[1] * (self.budget / 100)
        self.AI += a[2] * (self.budget / 20)
        self.H += a[3] * (self.budget / 200)
        
        # Tính Y mới
        new_Y = self._calc_Y()
        d_GDP = (new_Y - self.Y) / self.Y * 100
        self.Y = new_Y
        
        # Tính toán các chỉ số khác
        d_unemploy = max(-2.0, (self.AI * 0.05 - self.H * 0.1)) # U tăng nếu AI tăng nhanh hơn H
        cyber_risk = self.D * 0.02
        emission = self.K * 0.01 - self.D * 0.005
        
        # Reward
        reward = self.w[0]*d_GDP - self.w[1]*d_unemploy - self.w[2]*cyber_risk - self.w[3]*emission
        
        # Cập nhật trạng thái
        self.state[0] = 0 if d_GDP < 5.5 else (2 if d_GDP > 7.0 else 1)
        self.state[1] = 0 if self.D < 30 else (2 if self.D > 50 else 1)
        self.state[2] = 0 if self.AI < 150 else (2 if self.AI > 300 else 1)
        self.state[3] = 0 if d_unemploy < 0 else (2 if d_unemploy > 1.5 else 1)
        
        self.t += 1
        done = self.t >= self.T
        return tuple(self.state), reward, done

def q_learning(env, lr=0.1, gamma=0.95, n_episodes=5000):
    Q = np.zeros(env.observation_space_n + (env.action_space_n,))
    ep_rewards = []
    
    for ep in range(n_episodes):
        s = env.reset()
        total_r = 0
        eps = max(0.05, 1.0 - ep / (n_episodes * 0.5)) # Giảm dần epsilon nửa đầu
        
        while True:
            if np.random.rand() < eps:
                a = np.random.randint(env.action_space_n)
            else:
                a = int(np.argmax(Q[s]))
                
            s2, r, done = env.step(a)
            Q[s + (a,)] += lr * (r + gamma * np.max(Q[s2]) - Q[s + (a,)])
            
            s = s2
            total_r += r
            if done: break
            
        ep_rewards.append(total_r)
        
    return Q, ep_rewards

def evaluate_policy(env, Q=None, fixed_action=None):
    s = env.reset()
    total_r = 0
    history = []
    
    while True:
        if fixed_action is not None:
            a = fixed_action if fixed_action != 'random' else np.random.randint(env.action_space_n)
        else:
            a = int(np.argmax(Q[s]))
            
        s2, r, done = env.step(a)
        history.append(a)
        total_r += r
        s = s2
        if done: break
        
    return total_r, history

def run():
    st.header("🤖 Bài 11: Học tăng cường (Q-learning) cho chính sách kinh tế")
    st.markdown("""
    **Mô hình hóa nền kinh tế Việt Nam như một Markov Decision Process (MDP):**
    - **Trạng thái (State):** 4 chiều x 3 mức độ (Thấp, TB, Cao): Tăng trưởng GDP, Mức độ số hóa, Năng lực AI, Rủi ro thất nghiệp. Tổng 81 trạng thái.
    - **Hành động (Action):** 5 chiến lược phân bổ (Truyền thống, Cân bằng, Số hóa nhanh, AI dẫn dắt, Bao trùm).
    - **Phần thưởng (Reward):** Tối đa hóa Phúc lợi Xã hội ($W = 0.4 \Delta GDP - 0.25 \Delta U - 0.2 CyberRisk - 0.15 Emission$).
    """)

    col1, col2 = st.columns([1, 2])
    with col1:
        st.markdown("### ⚙️ Tham số Huấn luyện")
        n_episodes = st.number_input("Số Episodes", 1000, 20000, 5000, 1000)
        lr = st.slider("Learning Rate (α)", 0.01, 0.50, 0.10, 0.01)
        gamma = st.slider("Discount Factor (γ)", 0.50, 0.99, 0.95, 0.01)
        
        run_btn = st.button("▶ Huấn luyện Q-Learning", type="primary")

    if run_btn or "q_table" not in st.session_state:
        with st.spinner(f"Đang huấn luyện Agent {n_episodes} episodes..."):
            env = VietnamEconomyEnv()
            Q, rewards = q_learning(env, lr, gamma, n_episodes)
            st.session_state["q_table"] = Q
            st.session_state["q_rewards"] = rewards
            st.session_state["q_env"] = env
        st.success("✅ Huấn luyện hoàn tất!")

    if "q_table" not in st.session_state:
        return

    Q = st.session_state["q_table"]
    rewards = st.session_state["q_rewards"]
    env = st.session_state["q_env"]

    # Đánh giá các chính sách
    reward_q, path_q = evaluate_policy(env, Q=Q)
    reward_a1, path_a1 = evaluate_policy(env, fixed_action=1) # Cân bằng
    reward_a3, path_a3 = evaluate_policy(env, fixed_action=3) # AI dẫn dắt
    reward_rand, path_rand = evaluate_policy(env, fixed_action='random')
    
    action_names = ["Truyền thống", "Cân bằng", "Số hóa nhanh", "AI dẫn dắt", "Bao trùm"]

    tabs = st.tabs(["📈 Đường Học (Learning Curve)", "🏆 So sánh Chính sách", "🔍 Phân tích Trạng thái"])

    with tabs[0]:
        st.markdown("### Sự tiến hóa của Phần thưởng trong quá trình huấn luyện")
        
        # Moving average
        window = max(10, n_episodes // 100)
        moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(y=moving_avg, mode='lines', name=f'MA ({window} ep)', line=dict(color=COLORS["primary"])))
        fig.update_layout(
            title="Đường học tập của AI Agent",
            xaxis_title="Episodes", yaxis_title="Phần thưởng (Welfare)",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e2e8f0"), height=400
        )
        st.plotly_chart(fig, use_container_width=True)

    with tabs[1]:
        st.markdown("### So sánh Q-Learning Policy (π*) và Rule-based")
        
        fig2 = go.Figure(go.Bar(
            x=["Q-Learning (π*)", "Luôn chọn Cân bằng", "Luôn chọn AI dẫn dắt", "Ngẫu nhiên"],
            y=[reward_q, reward_a1, reward_a3, reward_rand],
            marker_color=[COLORS["success"], COLORS["accent"], COLORS["warning"], COLORS["danger"]],
            text=[f"{reward_q:.2f}", f"{reward_a1:.2f}", f"{reward_a3:.2f}", f"{reward_rand:.2f}"],
            textposition='auto'
        ))
        fig2.update_layout(
            title="Tổng phần thưởng tích lũy trong 10 năm",
            yaxis_title="Tổng Welfare", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e2e8f0"), height=400
        )
        st.plotly_chart(fig2, use_container_width=True)
        
        # NÂNG CẤP SÁNG TẠO: SƠ ĐỒ LỘ TRÌNH QUYẾT ĐỊNH (POLICY TRAJECTORY)
        st.markdown("#### 🗺️ Sơ đồ Lộ trình Quyết định (Policy Trajectory)")
        st.caption("Mô phỏng đường đi của AI qua 10 năm. Trục Y thể hiện Mức độ Ưu tiên Công nghệ mới (AI) so với Truyền thống.")
        
        # Gán "độ ưu tiên công nghệ" cho các action để vẽ trục Y
        act_y_map = {0: 1, 1: 2, 2: 4, 3: 3} # Cơ sở=1, Bao trùm=2, AI=4, Chuyển đổi số=3
        
        traj_y = [act_y_map[a] for a in path_q]
        traj_text = [action_names[a] for a in path_q]
        
        fig_traj = go.Figure()
        fig_traj.add_trace(go.Scatter(
            x=list(range(2026, 2036)),
            y=traj_y,
            mode='lines+markers+text',
            text=traj_text,
            textposition="top center",
            marker=dict(size=15, color=traj_y, colorscale='Viridis', line=dict(width=2, color='white')),
            line=dict(width=3, color=COLORS["accent"], dash='dot')
        ))
        
        fig_traj.update_layout(
            title="Lộ trình Chính sách 10 năm của Q-Learning Agent",
            xaxis=dict(title="Năm", tickmode='linear', dtick=1),
            yaxis=dict(title="Mức độ tập trung vào Công nghệ (AI/Dữ liệu)", showticklabels=False, range=[0, 5]),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e2e8f0"), height=450
        )
        st.plotly_chart(fig_traj, use_container_width=True)

    with tabs[2]:
        st.markdown("### Hành vi của Agent tại các trạng thái đặc biệt")
        
        test_states = [
            ([0, 0, 0, 2], "Khủng hoảng (GDP thấp, D thấp, AI thấp, U cao)"),
            ([2, 2, 2, 0], "Thời kỳ vàng (GDP cao, D cao, AI cao, U thấp)"),
            ([1, 2, 0, 1], "Mất cân đối (D cao nhưng AI thấp)"),
            ([1, 1, 2, 2], "Cú sốc AI (AI cao dẫn tới U cao)")
        ]
        
        state_results = []
        for s_tuple, desc in test_states:
            act_idx = int(np.argmax(Q[tuple(s_tuple)]))
            state_results.append({
                "Trạng thái": desc,
                "Quyết định của AI": action_names[act_idx]
            })
            
        st.table(pd.DataFrame(state_results))
        st.info("💡 Lưu ý: AI hỗ trợ ra quyết định không thay thế trách nhiệm chính trị. Bài tập này minh họa kỹ thuật hệ thống học thích nghi (Adaptive systems).")

    # ── DISCUSSION & AI AGENT ─────────────────────────────────────────
    st.divider()
    with st.expander("💬 Câu hỏi thảo luận chính sách", expanded=True):
        st.markdown("""
        **Thảo luận nhóm:**
        1. Khi nền kinh tế ở trạng thái GDP growth thấp, D thấp, U cao - chính sách π*(s) thường chọn hành động gì? Có khớp với chiến lược "Bao trùm" (Quick win, an sinh xã hội) không?
        2. Khi GDP growth cao, AI cao, U thấp - chính sách chọn gì?
        3. Mục 11 của bài báo nhấn mạnh “AI không thay thế quyết định chính trị - xã hội”. Em sẽ tích hợp Agent này vào quy trình hoạch định chính sách Việt Nam như thế nào?
        """)

        
    prompt = f"""
    Dựa trên kết quả huấn luyện mô hình RL (Q-learning) phân bổ ngân sách:
    - Tổng phần thưởng tích lũy (Welfare): Q-learning: {reward_q:.2f}, Luôn Cân bằng: {reward_a1:.2f}, Luôn AI: {reward_a3:.2f}.
    - Chuỗi hành động mà AI chọn trong 10 năm khởi đầu từ năm 2026: {', '.join([action_names[a] for a in path_q])}.
    - Tại trạng thái Khủng hoảng (GDP thấp, U cao), AI chọn: {action_names[int(np.argmax(Q[tuple([0, 0, 0, 2])]))]}.
    - Tại trạng thái Vàng (GDP cao, U thấp), AI chọn: {action_names[int(np.argmax(Q[tuple([2, 2, 2, 0])]))]}.
        
    Hãy trả lời 3 câu hỏi thảo luận trên. Nhấn mạnh việc kết hợp AI (Data-driven) và Con người (Human-in-the-loop) để bảo vệ các giá trị chính trị - xã hội mà AI không thể đo đạc hết.
    """
    render_ai_panel("Học tăng cường Q-learning", prompt)
