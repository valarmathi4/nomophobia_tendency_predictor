# Nomophobia Tendency Detector — Live Dashboard

A deployable Streamlit dashboard for the research project *"Early Detection
of Nomophobia Tendencies from Smartphone Usage Patterns: A Comparative
Evaluation of Machine Learning and Deep Learning Models."*

Live prediction + model comparison charts + SHAP explainability, backed by
your actual trained XGBoost model.

---

## What's in this folder

```
nomophobia_dashboard/
├── app.py                      # the Streamlit dashboard (4 tabs)
├── requirements.txt            # exact package versions
├── colab_export_bundle.py      # run in Colab to produce model_bundle.pkl
├── assets/
│   └── final_results.csv       # your model comparison numbers (already filled in)
└── model/
    └── model_bundle.pkl        # YOU generate this -- see Step 1 below
```

## Step 1 — Export your trained model from Colab

The dashboard needs your actual trained model, scaler, and label encoders —
not just numbers. Since your earlier code overwrote the label encoder
variable each loop (so both columns' encoders weren't kept), this script
rebuilds everything cleanly in one pass, using the **same random_state=42**
as your original notebook, so results match exactly.

1. Open a new Colab cell
2. Upload your `teen_phone_addiction_dataset.csv` if not already in the session
3. Copy-paste the full contents of `colab_export_bundle.py` and run it
4. It will download `model_bundle.pkl` to your computer automatically
5. Move that file into this project's `model/` folder (replacing the empty placeholder)

## Step 2 — Test locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Opens at `http://localhost:8501`. Try the Predict tab first — if
`model_bundle.pkl` is missing, that tab and the Feature Importance tab will
show a clear warning instead of crashing (Model Comparison works either way,
since it only needs the CSV).

## Step 3 — Put it on GitHub

```bash
git init
git add .
git commit -m "Nomophobia tendency detection dashboard"
```

Create a new **public** repo on GitHub (call it something like
`nomophobia-detector`), then:

```bash
git remote add origin https://github.com/<your-username>/nomophobia-detector.git
git branch -M main
git push -u origin main
```

**Important:** `model_bundle.pkl` is usually small (a few MB) and fine to
commit directly. If GitHub rejects it for being too large, use
[Git LFS](https://git-lfs.github.com/) — but for this model size, plain git
should work fine.

## Step 4 — Deploy for free (Streamlit Community Cloud)

This is the natural fit for a Streamlit app — built specifically for this,
free, and gives you a public URL to put on your resume.

1. Go to **share.streamlit.io** and sign in with GitHub
2. Click **New app**
3. Pick your `nomophobia-detector` repo, branch `main`, main file `app.py`
4. Click **Deploy**

You'll get a URL like `https://nomophobia-detector.streamlit.app` — that's
your live link.

## Step 5 — Add it to your resume

Something like:

> **Nomophobia Tendency Detection Dashboard** | Python, XGBoost, SHAP, Streamlit
> Deployed a full-stack ML dashboard predicting smartphone-addiction severity
> from behavioral usage data, with live SHAP explainability and a 7-model
> comparison view (5-fold cross-validated, statistically significance-tested).
> [Live demo] · [GitHub]

---

## A note on honesty (matches your paper's framing)

The About tab and Model Comparison tab both state plainly that Gradient
Boosting/XGBoost outperformed the TabTransformer and hybrid deep-learning
models under rigorous testing — the same honest finding from your paper.
Don't be tempted to quietly change this for the demo; a live site that
matches your paper's actual claims is more credible in an interview than
one that oversells.
