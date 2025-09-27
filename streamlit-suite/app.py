import streamlit as st

st.set_page_config(
    page_title="AI App Suite",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🧠 AI & Data Science App Suite")
st.markdown("""Welcome! This multi-page Streamlit suite bundles several mini-apps:
- Customer Segmentation
- Student Segmentation
- Loan Approval (Classifier)
- Sales Forecasting (Time Series)
- Movie Recommendation (Collaborative Filtering)
- Traffic Sign Recognition (CNN Inference)
- Forest Cover Type Classifier (runs your uploaded script, if present)
""")

st.info("Use the left sidebar (Pages) to switch between apps.")
st.link_button("📖 Quick Start (GitHub-style)", "https://docs.streamlit.io/library/get-started", help="Open Streamlit docs in a new tab.")
