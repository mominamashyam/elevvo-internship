import streamlit as st, os, runpy, textwrap

st.title("🌲 Forest Cover Type Classifier (External Script)")
path = "/mnt/data/forest_cover_app.py"
if os.path.exists(path):
    st.info("Found `forest_cover_app.py`. Running it below ⬇️")
    with st.spinner("Loading..."):
        runpy.run_path(path, run_name="__main__")
else:
    st.warning(textwrap.dedent("""Place your existing Streamlit app file at `/mnt/data/forest_cover_app.py`
(or edit this page to point to your path)."""))
