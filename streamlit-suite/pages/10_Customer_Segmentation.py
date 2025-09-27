
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import plotly.express as px

st.title("👥 Customer Segmentation")
st.write("Upload a CSV, pick numeric columns, choose k, and explore clusters.")

df_file = st.file_uploader("Upload CSV", type=["csv"])
if df_file is not None:
    df = pd.read_csv(df_file)
    st.dataframe(df.head(100), use_container_width=True)

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    with st.sidebar:
        st.header("Settings")
        features = st.multiselect("Numeric features", num_cols, default=num_cols[: min(6, len(num_cols))])
        k = st.slider("Clusters (k)", 2, 10, 4, 1)

    if len(features) >= 2:
        X = df[features].dropna()
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)
        kmeans = KMeans(n_clusters=k, n_init="auto", random_state=42)
        labels = kmeans.fit_predict(Xs)

        pca = PCA(n_components=2, random_state=42)
        Xp = pca.fit_transform(Xs)
        plot_df = pd.DataFrame({"PC1": Xp[:,0], "PC2": Xp[:,1], "cluster": labels.astype(str)})
        fig = px.scatter(plot_df, x="PC1", y="PC2", color="cluster", title="Clusters in PCA Space")
        st.plotly_chart(fig, use_container_width=True)

        prof = pd.DataFrame(X.assign(cluster=labels)).groupby("cluster").mean()
        st.subheader("Cluster Profiles (feature means)")
        st.dataframe(prof, use_container_width=True)
    else:
        st.warning("Pick at least two numeric features to proceed.")
else:
    st.info("Upload a CSV to get started.")
