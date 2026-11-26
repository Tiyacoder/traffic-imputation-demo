from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

FIRST_DAY = pd.Timestamp("2016-08-01")
METHODS = {"daily": "Daily average", "bgcp": "BGCP (paper)", "transformer": "Transformer (ours)"}

st.set_page_config(page_title="Traffic imputation demo")


@st.cache_data
def load():
    data = np.load(Path(__file__).parent / "demo_data.npz")
    return {k: data[k] for k in data.files}


data = load()

st.title("Traffic speed imputation demo")
st.write("Guangzhou road speed data. 30% of road-days are hidden, as if those sensors were off "
         "for the whole day. Pick a road and one of its hidden days to see how each method fills it in.")

col1, col2 = st.columns(2)
road = col1.selectbox("Road", sorted(set(data["road"].tolist())))
rows_for_road = np.nonzero(data["road"] == road)[0]
idx = col2.selectbox("Day", rows_for_road,
                     format_func=lambda i: (FIRST_DAY + pd.Timedelta(days=int(data["day"][i]))).strftime("%a %d %b %Y"))

truth = data["truth"][idx]
valid = truth > 0
hours = np.arange(len(truth)) / 6

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(hours, np.where(valid, truth, np.nan), color="black", lw=1.2, label="Real speed (hidden)")
for key, name in METHODS.items():
    ax.plot(hours, data[key][idx], lw=1.4, label=name)
ax.set_xticks(range(0, 25, 2))
ax.set_xlabel("Hour")
ax.set_ylabel("Speed (km/h)")
ax.grid(alpha=0.3)
ax.legend(fontsize=9)
fig.tight_layout()
st.pyplot(fig)

rows = []
for key, name in METHODS.items():
    err = data[key][idx][valid] - truth[valid]
    rows.append({"Method": name,
                 "MAPE (%)": round(100 * np.mean(np.abs(err) / truth[valid]), 2),
                 "RMSE (km/h)": round(float(np.sqrt(np.mean(err ** 2))), 2),
                 "MAE (km/h)": round(float(np.mean(np.abs(err))), 2)})
st.dataframe(pd.DataFrame(rows), hide_index=True)

st.caption("Data: Urban Traffic Speed Dataset of Guangzhou, China (Zenodo, doi:10.5281/zenodo.1205229).")
