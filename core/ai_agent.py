"""
core/ai_agent.py
Gemini API wrapper cho phân tích kết quả tối ưu.
"""
import os
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

_POLICY_CONTEXT = """
Bối cảnh chính sách Việt Nam:
- Nghị quyết 57-NQ/TW (12/2024): Đột phá KH-CN, đổi mới sáng tạo, chuyển đổi số quốc gia.
  Mục tiêu 2030: Top 3 ĐNA về AI, kinh tế số đóng góp >30% GDP.
- Quyết định 749/QĐ-TTg (06/2020): Chương trình Chuyển đổi số quốc gia đến 2025-2030.
  Mục tiêu: Chính phủ số, Kinh tế số, Xã hội số.
- Quyết định 127/QĐ-TTg (01/2021): Chiến lược quốc gia về nghiên cứu, phát triển và ứng dụng Trí tuệ nhân tạo (AI) đến năm 2030.
- Quyết định 411/QĐ-TTg (03/2022): Chiến lược quốc gia phát triển kinh tế số và xã hội số.
- Nghị quyết 81/2023/QH15: Quy hoạch tổng thể quốc gia 2021-2030 (Phát triển vùng, giảm bất bình đẳng, tăng trưởng xanh).
"""


def get_gemini_client():
    api_key = os.getenv("GEMINI_API_KEY", "")
    if not api_key or api_key == "your_gemini_api_key_here":
        return None
    if not GEMINI_AVAILABLE:
        return None
    genai.configure(api_key=api_key)
    return genai.GenerativeModel("gemini-2.5-flash")


def analyze_result(module_name: str, results_summary: str, extra_context: str = "") -> str:
    """
    Gọi Gemini API phân tích kết quả tối ưu.
    Trả về chuỗi Markdown.
    """
    client = get_gemini_client()
    if client is None:
        return (
            "⚠️ **AI Agent chưa được cấu hình.** "
            "Vui lòng thêm `GEMINI_API_KEY` vào file `.env` để kích hoạt phân tích tự động."
        )

    prompt = f"""
Bạn là chuyên gia kinh tế và tối ưu hóa, chuyên về kinh tế Việt Nam.

{_POLICY_CONTEXT}

## Module đang phân tích: {module_name}

## Kết quả tối ưu:
{results_summary}

{f"## Thông tin bổ sung:{extra_context}" if extra_context else ""}

Hãy phân tích ngắn gọn, súc tích (3-5 đoạn) theo cấu trúc:
1. **Nhận xét kết quả**: Kết quả có hợp lý không? Đáng chú ý điều gì?
2. **Hàm ý chính sách**: Liên hệ Nghị quyết 57-NQ/TW hoặc QĐ 749 nếu phù hợp.
3. **Đánh đổi & khuyến nghị**: Các trade-off quan trọng và gợi ý tiếp theo.

Trả lời bằng **tiếng Việt**, dùng Markdown.
"""

    try:
        response = client.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"❌ Lỗi Gemini API: {str(e)}"


def render_ai_panel(module_name: str, results_summary: str, extra_context: str = ""):
    """Render AI analysis expander trong Streamlit."""
    with st.expander("🤖 Phân tích bằng AI (Gemini)", expanded=False):
        if st.button("▶ Chạy phân tích AI", key=f"ai_btn_{module_name}"):
            with st.spinner("Gemini đang phân tích..."):
                analysis = analyze_result(module_name, results_summary, extra_context)
            st.session_state[f"ai_result_{module_name}"] = analysis

        result_key = f"ai_result_{module_name}"
        if result_key in st.session_state:
            st.markdown(st.session_state[result_key])
