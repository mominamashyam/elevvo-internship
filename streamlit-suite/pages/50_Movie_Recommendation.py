
import streamlit as st
import pandas as pd
import numpy as np

st.title("🎬 Movie Recommendation (Item-Item Cosine)")
st.write("Upload ratings CSV with **userId, movieId, rating** (and optional movies CSV with **movieId, title**).")

ratings_file = st.file_uploader("Upload ratings.csv", type=["csv"], key="ratings")
movies_file = st.file_uploader("Upload movies.csv (optional for titles)", type=["csv"], key="movies")

if ratings_file is not None:
    R = pd.read_csv(ratings_file)
    if not set(["userId","movieId","rating"]).issubset(R.columns):
        st.error("ratings.csv must contain columns: userId, movieId, rating")
    else:
        titles = {}
        if movies_file is not None:
            M = pd.read_csv(movies_file)
            if set(["movieId","title"]).issubset(M.columns):
                titles = dict(zip(M["movieId"], M["title"]))

        st.dataframe(R.head(50), use_container_width=True)
        method = st.radio("Recommend for", ["By Movie", "For User"], horizontal=True)

        if method == "By Movie":
            movie_ids = sorted(R["movieId"].unique().tolist())
            mid = st.selectbox("Pick a movieId", movie_ids)
            user_item = R.pivot_table(index="userId", columns="movieId", values="rating")
            v = user_item[mid]
            sims = user_item.corrwith(v).drop(index=mid).sort_values(ascending=False).head(20)
            out = sims.reset_index()
            out.columns = ["movieId", "similarity"]
            out["title"] = out["movieId"].map(titles).fillna("")
            st.subheader("Similar Movies")
            st.dataframe(out, use_container_width=True)
        else:
            uid = st.selectbox("Pick a userId", sorted(R["userId"].unique().tolist()))
            user_item = R.pivot_table(index="userId", columns="movieId", values="rating")
            user_vec = user_item.loc[uid]
            sims = user_item.corrwith(user_vec, axis=1).drop(index=uid).dropna()
            top_users = sims.nlargest(50)
            scores = (user_item.loc[top_users.index].T @ top_users).dropna()
            already = set(user_item.columns[user_vec.notna()])
            recs = scores.drop(labels=list(already), errors="ignore").sort_values(ascending=False).head(20)
            out = pd.DataFrame({"movieId": recs.index, "score": recs.values})
            out["title"] = out["movieId"].map(titles).fillna("")
            st.subheader("Top Recommendations")
            st.dataframe(out, use_container_width=True)
else:
    st.info("Upload ratings to start.")
