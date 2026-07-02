import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
#title
st.set_page_config(page_title="KMeans",layout="centered")
#page styling
st.title("Kmeans clustering project")
st.write("Hello priyanshu")

#data load
df = pd.read_csv("StudentData.csv")
#data preview
with st.expander("📈Data Preview"):
    st.dataframe(df)

x = df[["Study_Hours","Attendance"]]

k = st.slider("enter ur cluster",min_value=2,max_value=5,value=3)
model = KMeans(n_clusters = k, random_state=42, n_init=10)

df["Cluster"]=model.fit_predict(x)

st.subheader("Cluster data")
st.dataframe(df)

st.subheader("cluster center")

centers =pd.DataFrame(model.cluster_centers_,columns=["Study_Hours","Attendance"])
st.dataframe(df)

st.subheader("Student Cluster")

fig,ax =plt.subplots(figsize=(6,3))
scatter = ax.scatter(df["Study_Hours"],df["Attendance"],c=df["Cluster"],cmap="viridis")
ax.scatter(model.cluster_centers_[:,0],model.cluster_centers_[:,1],marker="*",color="red",s=100,label=
"Centroids")
ax.set_title("K-Means Clustering")
ax.set_xlabel("Study Hours")
ax.set_ylabel("Attendance")
ax.grid(True)
ax.legend()
st.pyplot(fig)