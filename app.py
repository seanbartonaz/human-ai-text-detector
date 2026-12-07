
import os
import json
import random
import gc
from pathlib import Path

import streamlit as st
import torch
import joblib
import numpy as np

from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# ==================================================
# 1. APPLICATION CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Human or AI?",
    page_icon="🔎"
)

MODELS = ["DistilBERT", "RoBERTa", "DeBERTa"]

EQUAL = "Equal-Weight Ensemble"
WEIGHTED = "Weighted Ensemble"
COMPARE = "Compare all five"

MODEL_OPTIONS = MODELS + [EQUAL, WEIGHTED, COMPARE]


# ==================================================
# 2. STREAMLIT SECRETS
# ==================================================

def setting(key):
    try:
        return st.secrets.get(key, os.getenv(key))
    except FileNotFoundError:
        return os.getenv(key)


# ==================================================
# 3. DOWNLOAD MODEL AND ENSEMBLE METADATA
# ==================================================

@st.cache_data
def metadata(repo, revision):

    folder = Path(snapshot_download(
        repo_id=repo,
        revision=revision,
        token=setting("HF_TOKEN"),
        allow_patterns=[
            "questions.json",
            "deployment.json",
            "ensemble/ensemble_config.json"
        ]
    ))

    def read(name, default):
        p = folder / name

        return (
            json.loads(p.read_text())
            if p.exists()
            else default
        )

    return (
        read("deployment.json", {}),
        read("questions.json", []),
        read("ensemble/ensemble_config.json", {})
    )


# ==================================================
# 4. LOAD INDIVIDUAL TRANSFORMER MODELS
# ==================================================

@st.cache_resource(max_entries=1)
def load_model(repo, revision, name):

    folder = Path(snapshot_download(
        repo_id=repo,
        revision=revision,
        token=setting("HF_TOKEN"),
        allow_patterns=[
            f"{name}/best/*",
            f"{name}/calibrator.joblib"
        ]
    )) / name

    tokenizer = AutoTokenizer.from_pretrained(
        folder / "best",
        local_files_only=True
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        folder / "best",
        local_files_only=True
    ).eval()

    # Verify the model's classification labels.
    mapping = {
        int(k): str(v).lower()
        for k, v in model.config.id2label.items()
    }

    if model.config.num_labels != 2 or mapping != {
        0: "human",
        1: "ai-generated"
    }:
        raise ValueError(
            f"{name}: unexpected class mapping {mapping}"
        )

    cal_path = folder / "calibrator.joblib"

    calibrator = (
        joblib.load(cal_path)
        if cal_path.exists()
        else None
    )

    return tokenizer, model, calibrator


# ==================================================
# 5. LOAD ENSEMBLE-SPECIFIC CALIBRATORS
# ==================================================

@st.cache_resource
def load_ensemble_calibrators(repo, revision, names):

    folder = Path(snapshot_download(
        repo_id=repo,
        revision=revision,
        token=setting("HF_TOKEN"),
        allow_patterns=[
            "ensemble/*_calibrator.joblib"
        ]
    )) / "ensemble"

    calibrators = {}

    for name in names:

        path = folder / f"{name}_calibrator.joblib"

        if not path.exists():
            raise FileNotFoundError(
                f"Missing ensemble calibrator: {path.name}"
            )

        calibrators[name] = joblib.load(path)

    return calibrators


# ==================================================
# 6. GENERATE RAW MODEL PREDICTIONS
# ==================================================

@torch.inference_mode()
def raw_prediction(repo, revision, name, text, max_len):

    tokenizer, model, calibrator = load_model(
        repo, revision, name
    )

    inputs = tokenizer(
        text,
        truncation=True,
        max_length=max_len,
        return_tensors="pt"
    )

    logits = model(**inputs).logits.float()

    # Difference between AI and human logits.
    score = float(
        (logits[0, 1] - logits[0, 0]).item()
    )

    # Original uncalibrated AI probability.
    probability = float(
        torch.softmax(logits, dim=1)[0, 1]
    )

    return score, probability, calibrator


# ==================================================
# 7. PROBABILITY CALIBRATION
# ==================================================

def calibrated_probability(score, calibrator):

    class_index = list(calibrator.classes_).index(1)

    return float(
        calibrator.predict_proba(
            [[score]]
        )[0, class_index]
    )


# ==================================================
# 8. INDIVIDUAL MODEL PREDICTIONS
# ==================================================

def predict(repo, revision, name, text, manifest):

    max_len = int(manifest.get("max_length", 256))

    score, probability, calibrator = raw_prediction(
        repo,
        revision,
        name,
        text,
        max_len
    )

    if calibrator is not None:

        probability = calibrated_probability(
            score,
            calibrator
        )

    return probability, calibrator is not None


# ==================================================
# 9. ENSEMBLE PREDICTIONS
# ==================================================

def predict_ensembles(
    repo,
    revision,
    text,
    ensemble_config
):

    if not ensemble_config:
        raise ValueError(
            "ensemble_config.json was not found."
        )

    # Preserve the exact model order from Colab.
    names = ensemble_config["models"]

    if len(names) < 2 or len(set(names)) != len(names):
        raise ValueError("Invalid ensemble model list.")

    if not all(name in MODELS for name in names):
        raise ValueError("Unknown model in ensemble.")

    max_len = int(
        ensemble_config.get("max_len", 256)
    )

    weights = np.asarray(
        ensemble_config["weights"]["Weighted ensemble"],
        dtype=float
    )

    if (
        weights.shape != (len(names),)
        or not np.all(np.isfinite(weights))
        or np.any(weights < 0)
        or not np.isclose(weights.sum(), 1.0)
    ):
        raise ValueError("Invalid ensemble weights.")

    calibrators = load_ensemble_calibrators(
        repo,
        revision,
        tuple(names)
    )

    probabilities = {}
    rows = []

    # Load models sequentially to reduce RAM usage.
    for name in names:

        with st.spinner(f"Running {name}..."):

            load_model.clear()
            gc.collect()

            score, _, _ = raw_prediction(
                repo,
                revision,
                name,
                text,
                max_len
            )

            probability = calibrated_probability(
                score,
                calibrators[name]
            )

            probabilities[name] = probability

            rows.append(
                (name, probability, True)
            )

    load_model.clear()
    gc.collect()

    # Arrange probabilities in the same order
    # as the saved ensemble weights.
    values = np.asarray([
        probabilities[name]
        for name in names
    ])

    # Equal-weight soft voting.
    equal_probability = float(
        np.mean(values)
    )

    # Optimized weighted soft voting.
    weighted_probability = float(
        np.average(values, weights=weights)
    )

    rows.append(
        (EQUAL, equal_probability, True)
    )

    rows.append(
        (WEIGHTED, weighted_probability, True)
    )

    return rows


# ==================================================
# 10. CLASSIFICATION THRESHOLDS
# ==================================================

def decision(p, name, calibrated, manifest):

    tuned = (
        calibrated
        and name == manifest.get("selected_model")
        and name in MODELS
    )

    high = (
        float(manifest.get("ai_threshold", 0.8))
        if tuned else 0.8
    )

    low = (
        float(manifest.get("human_threshold", 0.2))
        if tuned else 0.2
    )

    if p >= high:
        return "AI-generated"

    elif p <= low:
        return "Human-written"

    return "Uncertain"


# ==================================================
# 11. DISPLAY PREDICTION RESULTS
# ==================================================

def display_result(
    name,
    p,
    calibrated,
    manifest
):

    st.subheader(name)

    st.write(
        "**Prediction:**",
        decision(p, name, calibrated, manifest)
    )

    a, b = st.columns(2)

    a.metric("Human score", f"{1-p:.1%}")
    b.metric("AI score", f"{p:.1%}")

    st.progress(
        float(p),
        text="AI score"
    )

    if calibrated:
        st.caption("Uses calibrated model probabilities.")
    else:
        st.caption("Uncalibrated or previously saved score.")


# ==================================================
# 12. APPLICATION INTERFACE
# ==================================================

st.title("Human or AI?")

st.caption(
    "Compare three fine-tuned transformer classifiers "
    "and two ensemble models. Scores are estimates, "
    "not proof of authorship."
)

mode = st.radio(
    "Activity",
    ["Random question", "Free text", "Quick Demo"],
    horizontal=True
)


# ==================================================
# 13. QUICK DEMO MODE
# ==================================================

# Quick Demo uses previously saved predictions
# without loading the transformer models.

if mode == "Quick Demo":

    st.caption(
        "Quick Demo: previously saved predictions, "
        "not live inference."
    )

    try:

        demos = json.loads(
            Path(__file__).with_name(
                "demo_results.json"
            ).read_text(encoding="utf-8")
        )

        demo = demos[0]

        st.subheader(demo["question"])

        examples = {
            f"Human-written answer {i+1}": item
            for i, item in enumerate(
                demo["human_written"]
            )
        }

        examples["AI-generated answer"] = (
            demo["ai_generated"]
        )

        selected = st.selectbox(
            "Example answer",
            list(examples)
        )

        example = examples[selected]

        st.text_area(
            "Answer",
            value=example["answer"],
            disabled=True,
            height=180,
            key=f"demo_{selected}"
        )

        choice = st.selectbox(
            "Model",
            MODEL_OPTIONS,
            key="demo_model"
        )

        if st.button(
            "Analyze text",
            type="primary",
            key="demo_analyze"
        ):

            if not example["answer"].strip():

                st.warning(
                    "Fill in this answer in "
                    "demo_results.json first."
                )

            else:

                names = (
                    MODELS + [EQUAL, WEIGHTED]
                    if choice == COMPARE
                    else [choice]
                )

                for name in names:

                    p = example["predictions"].get(name)

                    if p is None:

                        st.warning(
                            f"No saved prediction for "
                            f"{name} yet."
                        )

                        continue

                    if (
                        not isinstance(p, (int, float))
                        or not 0 <= p <= 1
                    ):

                        st.error(
                            "Saved score must be "
                            "between 0 and 1."
                        )

                        continue

                    display_result(
                        name,
                        p,
                        False,
                        {}
                    )

    except (
        OSError,
        ValueError,
        KeyError,
        IndexError,
        TypeError
    ) as e:

        st.error(
            f"Cannot read demo_results.json: {e}"
        )

    st.warning(
        "Do not use this detector alone for academic, "
        "employment or disciplinary decisions."
    )

    st.stop()


# ==================================================
# 14. CONNECT TO HUGGING FACE
# ==================================================

repo = (
    setting("HF_REPO")
    or "seanbarton3/human-ai-detector-models"
)

revision = setting("HF_REVISION") or "main"

try:

    manifest, questions, ensemble_config = metadata(
        repo,
        revision
    )

except Exception as e:

    st.error(
        f"Cannot access model repository: {e}"
    )

    st.stop()


# ==================================================
# 15. RANDOM QUESTION MODE
# ==================================================

if not questions:

    questions = [
        "What is a skill you would like to learn and why?",
        "How can cities improve public transportation?",
        "What makes a good teammate?",
        "Why is sleep important?"
    ]

    st.caption(
        "Using demonstration questions; "
        "held-out question bank unavailable."
    )

if "question" not in st.session_state:

    st.session_state.question = random.choice(
        questions
    )

if mode == "Random question":

    if st.button("New question"):

        st.session_state.question = random.choice(
            [
                q for q in questions
                if q != st.session_state.question
            ] or questions
        )

        st.session_state.answer = ""

        st.session_state.pop("results", None)

    st.subheader(st.session_state.question)


# ==================================================
# 16. TEXT INPUT AND MODEL SELECTION
# ==================================================

text = st.text_area(
    "Your answer"
    if mode == "Random question"
    else "Text to analyze",
    key="answer",
    height=180,
    max_chars=20000
)

choice = st.selectbox(
    "Model",
    MODEL_OPTIONS
)

is_ensemble = choice in [
    EQUAL,
    WEIGHTED,
    COMPARE
]

max_len = (
    ensemble_config.get("max_len", 256)
    if is_ensemble
    else manifest.get("max_length", 256)
)

st.caption(
    f"Only the first {max_len} tokens are analyzed. "
    "Short or unfamiliar text may be unreliable."
)

if is_ensemble and not ensemble_config:

    st.warning(
        "The ensemble configuration is not available. "
        "Upload the ensemble files to Hugging Face."
    )


# ==================================================
# 17. RUN MODEL INFERENCE
# ==================================================

if st.button("Analyze text", type="primary"):

    if not text.strip():

        st.warning("Enter some text first.")

    else:

        try:

            # Run all ensemble member models.
            if is_ensemble:

                rows = predict_ensembles(
                    repo,
                    revision,
                    text,
                    ensemble_config
                )

                # Display only the selected ensemble
                # unless Compare all five was chosen.
                if choice != COMPARE:

                    rows = [
                        row for row in rows
                        if row[0] == choice
                    ]

            # Run an individual model.
            else:

                with st.spinner(
                    f"Running {choice}..."
                ):

                    p, calibrated = predict(
                        repo,
                        revision,
                        choice,
                        text,
                        manifest
                    )

                    rows = [
                        (choice, p, calibrated)
                    ]

            st.session_state.results = (
                mode,
                text,
                choice,
                rows
            )

        except Exception as e:

            st.session_state.pop(
                "results",
                None
            )

            st.error(f"Inference failed: {e}")


# ==================================================
# 18. DISPLAY RESULTS
# ==================================================

result = st.session_state.get("results")

if result and result[:3] == (
    mode, text, choice
):

    for name, p, calibrated in result[3]:

        # Ensemble comparisons use the new notebook's
        # calibrators and default decision thresholds.
        result_manifest = (
            {} if is_ensemble else manifest
        )

        display_result(
            name,
            p,
            calibrated,
            result_manifest
        )

    # Display a comparison chart.
    if len(result[3]) > 1:

        st.subheader("Model Comparison")

        chart_data = {
            name: p
            for name, p, _ in result[3]
        }

        st.bar_chart({
            "AI probability": chart_data
        })

    # Display optimized ensemble weights.
    if choice in [WEIGHTED, COMPARE]:

        with st.expander("View Ensemble Weights"):

            names = ensemble_config["models"]

            weights = ensemble_config[
                "weights"
            ]["Weighted ensemble"]

            for name, weight in zip(names, weights):

                st.write(
                    f"**{name}:** {weight:.2%}"
                )

                st.progress(float(weight))


# ==================================================
# 19. RESPONSIBLE USE DISCLAIMER
# ==================================================

st.warning(
    "Do not use this detector alone for academic, "
    "employment or disciplinary decisions. "
    "Human and AI writing can overlap."
)
