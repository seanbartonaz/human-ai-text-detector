import os, json, random, gc
from pathlib import Path
import streamlit as st
import torch
import joblib
import numpy as np
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, AutoModelForSequenceClassification

st.set_page_config(page_title="Human or AI?", page_icon="🔎")
MODELS = ["DistilBERT", "RoBERTa", "DeBERTa"]

def setting(key):
    # Read deployment secrets without putting tokens in source code.
    try:
        return st.secrets.get(key, os.getenv(key))
    except FileNotFoundError:
        return os.getenv(key)

@st.cache_data
def metadata(repo, revision):
    # Download only small metadata files at startup.
    folder = Path(snapshot_download(repo, revision=revision, token=setting("HF_TOKEN"), allow_patterns=["questions.json", "deployment.json"]))
    def read(name, default):
        p = folder/name
        return json.loads(p.read_text()) if p.exists() else default
    return read("deployment.json", {}), read("questions.json", [])

@st.cache_resource(max_entries=1)
def load_model(repo, revision, name):

    # Download the selected model files from Hugging Face
    folder = Path(snapshot_download(
        repo,
        revision=revision,
        token=setting("HF_TOKEN"),
        allow_patterns=[f"{name}/**"],
        ignore_patterns=[
            "*/checkpoints/*",
            "*/training_args.bin"
        ]
    )) / name

    # Support models with or without a best subfolder
    if (folder / "best" / "config.json").exists():
        model_folder = folder / "best"
    elif (folder / "config.json").exists():
        model_folder = folder
    else:
        raise FileNotFoundError(
            f"Cannot find model files for {name}. "
            "Check the Hugging Face folder structure."
        )

    # Load the tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_folder,
        local_files_only=True
    )

    # Load the trained model
    model = AutoModelForSequenceClassification.from_pretrained(
        model_folder,
        local_files_only=True
    ).eval()

    # Load the probability calibrator if available
    cal = folder / "calibrator.joblib"

    return tokenizer, model, joblib.load(cal) if cal.exists() else None
@torch.inference_mode()

def predict(repo, revision, name, text, manifest):
    tokenizer, model, cal = load_model(repo, revision, name)
    limit = int(manifest.get("max_length", 256))
    inputs = tokenizer(text, truncation=True, max_length=limit, return_tensors="pt")
    logits = model(**inputs).logits.float()
    score = float((logits[0,1]-logits[0,0]).item())
    p = float(cal.predict_proba([[score]])[0, list(cal.classes_).index(1)]) if cal is not None else float(torch.softmax(logits, dim=1)[0,1])
    return p, cal is not None

def decision(p, name, calibrated, manifest):
    # Apply the training notebook's tuned threshold only to its calibrated winner.
    tuned = calibrated and name == manifest.get("selected_model")
    high = float(manifest.get("ai_threshold", .8)) if tuned else .8
    low = float(manifest.get("human_threshold", .2)) if tuned else .2
    return "AI-generated" if p >= high else "Human-written" if p <= low else "Uncertain"

st.title("Human or AI?")
st.caption("Compare three fine-tuned text classifiers. Scores are estimates, not proof of authorship.")
repo = setting("HF_REPO")
revision = setting("HF_REVISION") or "main"
if not repo:
    st.error("Set HF_REPO in Streamlit Secrets.")
    st.stop()
try:
    manifest, questions = metadata(repo, revision)
except Exception as e:
    st.error(f"Cannot access model repository: {e}")
    st.stop()
if not questions:
    questions = ["What is a skill you would like to learn and why?", "How can cities improve public transportation?", "What makes a good teammate?", "Why is sleep important?"]
    st.caption("Using demonstration questions; held-out question bank unavailable.")
mode = st.radio("Activity", ["Random question", "Free text"], horizontal=True)
if "question" not in st.session_state:
    st.session_state.question = random.choice(questions)
if mode == "Random question":
    if st.button("New question"):
        st.session_state.question = random.choice([q for q in questions if q != st.session_state.question] or questions)
        st.session_state.answer = ""
        st.session_state.pop("results", None)
    st.subheader(st.session_state.question)
text = st.text_area("Your answer" if mode == "Random question" else "Text to analyze", key="answer", height=180, max_chars=20000)
choice = st.selectbox("Model", MODELS + ["Compare all three"])
st.caption(f"Only the first {manifest.get('max_length',256)} tokens are analyzed. Short or unfamiliar text may be unreliable.")
if st.button("Analyze text", type="primary"):
    if not text.strip():
        st.warning("Enter some text first.")
    else:
        rows = []
        try:
            for name in MODELS if choice == "Compare all three" else [choice]:
                with st.spinner(f"Running {name}…"):
                    # Release the previous cached model before loading the next.
                    if choice == "Compare all three":
                        load_model.clear(); gc.collect()
                    p, calibrated = predict(repo, revision, name, text, manifest)
                    rows.append((name,p,calibrated))
            if len(rows)==3:
                rows.append(("Transformer Ensemble", float(np.mean([r[1] for r in rows])), all(r[2] for r in rows)))
            st.session_state.results = (mode, text, choice, rows)
        except Exception as e:
            st.session_state.pop("results", None)
            st.error(f"Inference failed: {e}")
result = st.session_state.get("results")
if result and result[:3] == (mode,text,choice):
    for name,p,calibrated in result[3]:
        st.subheader(name)
        st.write("**Prediction:**", decision(p,name,calibrated,manifest))
        a,b = st.columns(2)
        a.metric("Human score", f"{1-p:.1%}")
        b.metric("AI score", f"{p:.1%}")
        st.progress(p, text="AI score")
        st.caption("Calibrated member scores" if calibrated else "Uncalibrated or mixed scores; thresholds are illustrative.")
st.warning("Do not use this detector alone for academic, employment or disciplinary decisions. Human and AI writing can overlap.")
