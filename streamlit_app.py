"""Urdu podcast emotion app (Task 5).

Upload a CSV of a transcribed podcast episode (needs columns start_s and transcript).
The app embeds each clip with the same text encoder used in training, runs the trained
MLP head (model/emotion_head.pt) and shows predictions, 5-minute emotion trends and a timeline.
"""
import io
import os

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn

st.set_page_config(page_title="Urdu Podcast Emotion Analyzer", layout="wide")
HEAD_PATH = os.path.join(os.path.dirname(__file__), "model", "emotion_head.pt")
REQUIRED = ["start_s", "transcript"]
BATCH = 16


class MLP(nn.Module):          # must match the class used in the training notebook
    def __init__(self, d_in, n_out, hidden=(512, 256), p=0.3):
        super().__init__()
        layers, d = [], d_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.ReLU(), nn.Dropout(p)]
            d = h
        layers.append(nn.Linear(d, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


@st.cache_resource(show_spinner="Loading model (first time only)...")
def load_models():
    ck = torch.load(HEAD_PATH, map_location="cpu", weights_only=False)
    head = MLP(ck["d_in"], len(ck["labels"]), tuple(ck["hidden"]))
    head.load_state_dict(ck["state_dict"])
    head.eval()
    if os.environ.get("APP_OFFLINE_TEST"):      # only for testing without internet
        return ck, head, None, None
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ck["encoder"])
    enc = AutoModel.from_pretrained(ck["encoder"]).eval()
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    return ck, head, tok, enc


@torch.no_grad()
def embed(texts, ck, tok, enc, progress):
    out = []
    for i in range(0, len(texts), BATCH):
        batch = [ck["prefix"] + (t if t else " ") for t in texts[i:i + BATCH]]
        if enc is None:      # offline test stub
            rs = np.random.RandomState(i)
            out.append(rs.normal(size=(len(batch), ck["d_in"])).astype(np.float32))
        else:
            x = tok(batch, padding=True, truncation=True, max_length=ck["max_len"], return_tensors="pt")
            h = enc(**x).last_hidden_state
            if ck["pooling"] == "cls":
                v = h[:, 0]
            else:
                m = x["attention_mask"].unsqueeze(-1).float()
                v = (h * m).sum(1) / m.sum(1).clamp(min=1)
            out.append(v.numpy())
        progress.progress(min(1.0, (i + BATCH) / len(texts)), text=f"Embedding clips {min(i + BATCH, len(texts))}/{len(texts)}")
    return np.vstack(out)


@torch.no_grad()
def predict(X, ck, head):
    Xs = (X - ck["mu"]) / ck["sd"]
    return torch.softmax(head(torch.tensor(Xs, dtype=torch.float32)), 1).numpy()


st.title("🎙️ Urdu Podcast Emotion Analyzer")
st.caption("Upload a transcribed episode CSV (one row per clip, columns `start_s` and `transcript`). "
           "Predicts one of 12 emotions per clip and shows how emotions change over the episode.")

ck, head, tok, enc = load_models()
with st.sidebar:
    st.subheader("Model")
    st.write(f"Encoder: `{ck['encoder']}` ({ck['pooling']} pooling)")
    st.write(f"Head: MLP trained on human labels, val macro-F1 {ck.get('val_macro_f1', float('nan')):.3f}")
    st.write("Emotions:", ", ".join(ck["labels"]))

file = st.file_uploader("Episode CSV", type=["csv"])
if file is None:
    st.info("Waiting for a CSV file.")
    st.stop()

try:
    df = pd.read_csv(io.BytesIO(file.getvalue()), encoding="utf-8-sig")
except Exception as e:
    st.error(f"Could not read the file as CSV: {e}")
    st.stop()
df.columns = [c.strip() for c in df.columns]
missing = [c for c in REQUIRED if c not in df.columns]
if missing:
    st.error(f"Missing required column(s): {', '.join(missing)}. Found columns: {', '.join(df.columns)}")
    st.stop()
df["start_s"] = pd.to_numeric(df["start_s"], errors="coerce")
bad = df["start_s"].isna().sum()
if bad:
    st.warning(f"{bad} row(s) have no valid start_s and were skipped.")
    df = df[df["start_s"].notna()]
if df.empty:
    st.error("No usable rows in the file.")
    st.stop()
df = df.sort_values("start_s").reset_index(drop=True)
texts = df["transcript"].fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip().tolist()

progress = st.progress(0.0, text="Starting...")
P = predict(embed(texts, ck, tok, enc, progress), ck, head)
progress.progress(1.0, text=f"Done: {len(df)} clips")
labels = ck["labels"]
df["predicted_emotion"] = [labels[i] for i in P.argmax(1)]
df["confidence"] = P.max(1).round(3)
df["minute"] = (df["start_s"] / 60).round(2)
df["bin_5min"] = (df["start_s"] // 300).astype(int)

c1, c2, c3 = st.columns(3)
c1.metric("Clips", len(df))
c2.metric("Episode length", f"{df['minute'].max():.0f} min")
c3.metric("Non-neutral clips", f"{(df['predicted_emotion'] != 'neutral').mean() * 100:.0f}%")

st.subheader("Predicted emotion per clip")
show = [c for c in ["segment_id", "minute", "transcript", "predicted_emotion", "confidence", "human_label"] if c in df.columns]
st.dataframe(df[show], width="stretch", height=320)
st.download_button("Download predictions (CSV)", df.drop(columns=["bin_5min"]).to_csv(index=False).encode("utf-8-sig"),
                   file_name="emotion_predictions.csv", mime="text/csv")

st.subheader("Emotion trends (share of clips per 5-minute bin)")
include_neutral = st.checkbox("Include neutral", value=False)
trend = (df.groupby("bin_5min")["predicted_emotion"].value_counts(normalize=True)
         .rename("share").reset_index())
trend["minutes"] = trend["bin_5min"] * 5
if not include_neutral:
    trend = trend[trend["predicted_emotion"] != "neutral"]
st.altair_chart(alt.Chart(trend).mark_line(point=True).encode(
    x=alt.X("minutes:Q", title="minutes from start (bin start)"),
    y=alt.Y("share:Q", title="share of clips", axis=alt.Axis(format="%")),
    color=alt.Color("predicted_emotion:N", title="emotion", sort=labels),
    tooltip=["minutes", "predicted_emotion", alt.Tooltip("share:Q", format=".0%")]).properties(height=360),
    width="stretch")

st.subheader("Per-clip emotion timeline")
st.altair_chart(alt.Chart(df).mark_circle(size=70).encode(
    x=alt.X("minute:Q", title="minutes from start"),
    y=alt.Y("predicted_emotion:N", title=None, sort=labels),
    color=alt.Color("predicted_emotion:N", legend=None, sort=labels),
    opacity=alt.Opacity("confidence:Q", legend=None),
    tooltip=["minute", "predicted_emotion", "confidence", alt.Tooltip("transcript:N")]).properties(height=380),
    width="stretch")
