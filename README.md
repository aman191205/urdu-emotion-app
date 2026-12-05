
# 🎙️ Urdu Podcast Emotion Analyzer

**Emotion, Genre and Time Trends in Urdu Podcasts: Human Labels vs. LLM Weak Labels**

*Deep Learning Course Project — Phase 2*

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://urdu-emotion-app-uty2cfztliznyqlvmrbohw.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5-ee4c2c)
![Transformers](https://img.shields.io/badge/🤗%20Transformers-multilingual--e5--base-yellow)

## 📖 Project Overview

In this project, we investigate emotion recognition, genre classification, and temporal emotion trends in Urdu podcasts using human-annotated labels and LLM-generated weak labels.

We compare multilingual text encoders, evaluate machine learning and deep learning classifiers, investigate the limitations of Qwen-generated emotion labels, and explore learning from noisy labels.

We also developed and deployed a Streamlit application that predicts the emotion of each podcast clip across 12 emotion classes, visualizes emotion trends in 5-minute intervals, and generates a per-clip emotion timeline.

**🔗 Live Application:**  
https://urdu-emotion-app-uty2cfztliznyqlvmrbohw.streamlit.app/

![Application Screenshot](<img width="1918" height="895" alt="image" src="https://github.com/user-attachments/assets/73a21d8e-605e-4acd-8800-c128a4fbcca8" />
)

---

## ✨ Features

- 📤 **CSV Upload:** Upload a transcribed podcast episode containing one row per clip. The application validates required columns and displays clear error messages for missing fields.
- ⏳ **Progress Tracking:** Displays a progress bar during clip processing and caches the encoder using `st.cache_resource`.
- 📊 **Episode Summary:** Displays the total number of clips, episode duration, and percentage of non-neutral clips.
- 🗂️ **Emotion Predictions:** Generates per-clip emotion predictions and confidence scores, downloadable as a CSV file.
- 📈 **Emotion Trends:** Visualizes the proportion of each emotion across 5-minute intervals, with an option to include or exclude neutral emotions.
- 🕒 **Emotion Timeline:** Displays each clip on the episode timeline, color-coded by predicted emotion.

### Supported Emotion Classes

The application supports 12 emotion classes:

| | | |
|---|---|---|
| Neutral | Anger | Happy |
| Sad | Fear | Surprise |
| Disgust | Contempt | Sarcastic |
| Excited | Sympathetic | Hopeful |

---

## 🎯 Project Objectives

Our project consists of five primary tasks and one advanced component:

1. **Text Embeddings:** Generate and compare multilingual text embeddings using XLM-RoBERTa and multilingual-E5, with autoencoder-based visualization.
2. **Emotion Classification:** Train logistic regression and neural network classifiers using human and Qwen labels, compare the 7-class and 12-class settings, and analyze label agreement.
3. **Genre Classification:** Predict podcast genres at both clip and episode levels.
4. **Emotion Trends Over Time:** Analyze temporal emotion distributions, emotion transitions, confidence intervals, and statistical differences between genres.
5. **Streamlit Application:** Deploy the best text-only emotion classification model through an interactive web application.

**Advanced Component — Learning from Noisy Labels:** Estimate a human-to-Qwen noise-transition matrix and investigate forward loss correction for learning human emotion classes from weak labels.

---

## 🚀 Quick Start

### Use the Hosted Application

Open the [Live Application](https://urdu-emotion-app-uty2cfztliznyqlvmrbohw.streamlit.app/) and upload a compatible CSV file.

If the application has been inactive, Streamlit Community Cloud may require a short initialization period.

### Run Locally

Clone the repository using its GitHub clone URL, then execute:

```bash
cd urdu-emotion-app
pip install -r requirements.txt
streamlit run streamlit_app.py
```

The first execution downloads the `intfloat/multilingual-e5-base` encoder (approximately 1.1 GB) from Hugging Face.

### Input Format

| Column | Required | Description |
|---|---|---|
| `start_s` | Yes | Clip start time in seconds |
| `transcript` | Yes | Urdu transcript of the clip |
| `segment_id` | Optional | Unique clip identifier |
| `human_label` | Optional | Human-annotated emotion label |
| `end_s` | Optional | Clip end time in seconds |

### Example CSV Structure

```csv
segment_id,start_s,end_s,transcript
1,0.0,24.1,<Urdu transcript>
2,19.2,43.5,<Urdu transcript>
```

The example above uses placeholders rather than actual project transcripts to maintain dataset privacy.

---

## 🧠 Model Architecture

Our deployed model uses a frozen multilingual-E5-base encoder followed by a trained multilayer perceptron (MLP).

```text
Urdu Transcript
       │
       ▼
Multilingual-E5-base
(Frozen Encoder, Mean Pooling)
       │
       ▼
768-Dimensional Text Embedding
       │
       ▼
Feature Standardization
       │
       ▼
MLP Classifier
768 → 512 → 256 → 12
(LayerNorm, ReLU, Dropout 0.3)
       │
       ▼
Softmax
       │
       ▼
Predicted Emotion + Confidence
```

### Training Configuration

- **Text encoder:** multilingual-E5-base
- **Embedding dimension:** 768
- **Pooling strategy:** Mean pooling
- **Classifier:** Multilayer perceptron implemented in PyTorch
- **Activation function:** ReLU
- **Regularization:** Layer normalization and dropout (0.3)
- **Training labels:** Human-annotated emotion labels
- **Class weighting:** Square-root class weights
- **Model selection:** Validation macro-F1
- **Evaluation:** Held-out human-labeled episodes
- **Random seeds:** Three independent runs

We freeze the encoder during training and train only the MLP classification head.

The exported `model/emotion_head.pt` file (approximately 2 MB) contains the trained model weights, input normalization parameters, emotion label list, and encoder configuration.

---

## 📊 Experimental Results

We evaluate our models on human-labeled, held-out test episodes using an episode-level split to prevent data leakage.

Macro-F1 results are reported as mean ± standard deviation over three random seeds. UAR values are shown where available.

| Task | Model | Macro-F1 | UAR |
|---|---|---|---|
| Emotion classification (12 classes) | E5 + audio features, MLP | **0.215 ± 0.003** | 0.223 |
| Emotion classification (12 classes, deployed text-only model) | E5, MLP | 0.208 ± 0.006 | 0.225 |
| Emotion classification (7 classes) | E5 + audio features, MLP | 0.289 ± 0.011 | — |
| Genre classification (clip level) | E5, MLP | 0.326 ± 0.005 | 0.326 |
| Genre classification (episode level) | XLM-R, MLP (mean probability) | 0.484 ± 0.022 | 0.549 |

The majority-class baseline, which always predicts neutral, achieves a 12-class macro-F1 of approximately 0.06.

Our best 12-class emotion classifier achieves a macro-F1 of 0.215, approximately 3.6 times the majority-class baseline.

We deploy the best text-only model because the application receives transcribed text without requiring additional audio features.

---

## 🔍 Key Findings

### 1. Human Labels vs. Qwen Weak Labels

We observe substantial disagreement between Qwen-generated weak labels and human annotations.

- Cohen's kappa: **0.175**
- Qwen exhibits a strong bias toward the neutral emotion.
- Qwen classifies approximately 82–96% of human-emotional clips as neutral.

These findings highlight the limitations of using LLM-generated weak labels as substitutes for human emotion annotations.

### 2. Advanced Component: Learning from Noisy Labels

We estimate a human-to-Qwen noise-transition matrix and apply forward loss correction to investigate whether a model trained on Qwen labels can recover the 12 human emotion classes.

| Metric | Naive Qwen Model | Forward Loss Correction |
|---|---|---|
| Macro-F1 | 0.265 | 0.170 |
| UAR | 0.297 | 0.331 |

Although forward loss correction improves UAR, it substantially reduces macro-F1.

Our hypothesis is therefore not supported by the experimental results. The seven-class Qwen label space does not provide sufficient information to reliably distinguish all twelve human emotion classes through this correction method.

### 3. Genre Classification

We observe improved genre classification performance when aggregating clip-level predictions into episode-level predictions.

- Best clip-level macro-F1: **0.326 ± 0.005**
- Best episode-level macro-F1: **0.484 ± 0.022**

Episode-level aggregation helps reduce errors caused by individual clips discussing topics that differ from the overall podcast genre.

### 4. Temporal Emotion Trends

We analyze emotion distributions across 5-minute intervals and construct emotion-transition matrices for different podcast genres.

Our permutation test identifies statistically significant differences in human-labeled emotion trajectories across genres:

**p = 0.014**

However, Qwen labels indicate approximately 2–5 times fewer emotional clips than human labels across genres.

This disagreement demonstrates the importance of validating LLM-generated annotations before using them for temporal emotion analysis.

---

## 📁 Repository Structure

```text
urdu-emotion-app/
├── streamlit_app.py
├── requirements.txt
├── model/
│   └── emotion_head.pt
├── screenshot.png
└── README.md
```

| File | Description |
|---|---|
| `streamlit_app.py` | Streamlit application and inference pipeline |
| `requirements.txt` | Required dependencies, including CPU-only PyTorch |
| `model/emotion_head.pt` | Trained MLP weights and model configuration |
| `screenshot.png` | Screenshot of the deployed application |
| `README.md` | Project documentation |

---

## 🔒 Dataset Privacy

The repository does not distribute the original project dataset, audio files, transcript files, or annotation files.

It contains the application source code, trained model weights, and supporting documentation for deployment.

---

## ☁️ Deployment

We deployed our application on **Streamlit Community Cloud** using the free CPU tier and Python 3.11.

### Deployment Steps

1. Push the application repository to GitHub.
2. Open [Streamlit Community Cloud](https://share.streamlit.io).
3. Select **Create app**.
4. Select the GitHub repository and `streamlit_app.py`.
5. Under Advanced Settings, select Python 3.11.
6. Click **Deploy**.

### Deployment Evaluation

We tested the application on a held-out podcast episode that was not used during model training.

| Parameter | Result |
|---|---|
| Number of clips | 145 |
| Episode duration | 54 minutes |
| Processing time | Under 2 minutes |
| Predicted non-neutral clips | 26% |
| Deployment environment | Free CPU tier |

The application supports cached model loading, input validation, progress tracking, downloadable predictions, emotion-trend visualization, and a per-clip timeline.

---

## 👥 Authors and Contributions

**Deep Learning Course Project — Phase 2**  
**BS Computer Science**  
**FAST National University of Computer and Emerging Sciences**

| Team Member | Assigned Tasks | Contributions |
|---|---|---|
| **Aman Imran** | Tasks 1, 2 and 3 | Data preparation, multilingual text embeddings, autoencoder-based visualization, emotion classification, Qwen–human agreement analysis, and clip-level and episode-level genre classification. |
| **Aliza Salman** | Tasks 4, 5 and Advanced Component | Temporal emotion-trend analysis, emotion-transition matrices, confidence intervals, permutation testing, Streamlit application development and deployment, noise-transition matrix estimation, and forward loss correction experiments. |

### Contribution Statement

Aman Imran was responsible for data preparation, text embedding generation and visualization (Task 1), emotion classification and Qwen–human label agreement analysis (Task 2), and genre classification at both clip and episode levels (Task 3). Aliza Salman was responsible for temporal emotion-trend analysis, emotion-transition matrices and statistical testing (Task 4), Streamlit application development and deployment (Task 5), and the advanced noisy-label learning component, including noise-transition matrix estimation and forward loss correction. Both members contributed to report preparation, experimental interpretation, and project review.

---

## 🛠️ Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- Scikit-learn
- NumPy
- Pandas
- Streamlit
- Kaggle GPU

---

## 📚 References

1. A. Conneau et al., "Unsupervised Cross-lingual Representation Learning at Scale," ACL, 2020.
2. L. Wang et al., "Text Embeddings by Weakly-Supervised Contrastive Pre-training," arXiv:2212.03533, 2022.
3. G. Patrini et al., "Making Deep Neural Networks Robust to Label Noise: A Loss Correction Approach," CVPR, 2017.
4. J. Cohen, "A Coefficient of Agreement for Nominal Scales," Educational and Psychological Measurement, 1960.

---

## 🙏 Acknowledgements

- Course Instructor: Ali Raza
- [Multilingual-E5-base](https://huggingface.co/intfloat/multilingual-e5-base)
- [XLM-RoBERTa-base](https://huggingface.co/FacebookAI/xlm-roberta-base)
- [PyTorch](https://pytorch.org)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [Streamlit](https://streamlit.io)

---

*Developed as part of the Deep Learning Course Project, Fall 2026.*
