"""
Streamlit app: drag-and-drop OCT images, get biomarker predictions with details.

Setup (one-time):
    pip install streamlit

Run:
    streamlit run app.py

Then a browser tab opens automatically (usually http://localhost:8501).
Drag and drop one or more OCT images onto the uploader.
"""
from pathlib import Path

import streamlit as st
import torch
from PIL import Image
from torchvision import transforms

import config as config
from experimental_models import ExperimentalHybridNet, EfficientNetHybridNet

st.set_page_config(page_title="OCT Biomarker Detector", layout="wide")


# ---------------------------------------------------------------------------
# Model loading (cached so it only loads once per session, not per image)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model(checkpoint_path, model_name, sequence, backbone, num_labels):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if model_name == "AttentionUNet":
        model = ExperimentalHybridNet(num_labels=num_labels, backbone=backbone,
                                       segmentation="attention", sequence=sequence,
                                       pretrained=False)
    else:
        model = EfficientNetHybridNet(num_labels=num_labels, sequence=sequence, pretrained=False)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, device, checkpoint.get("val_macro_f1", None), checkpoint.get("epoch", None)


def preprocess_image(pil_image, image_size=config.IMAGE_SIZE):
    tfms = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])
    gray = pil_image.convert("L")
    tensor = tfms(gray)
    return tensor.unsqueeze(0)


@torch.no_grad()
def predict(model, device, pil_image, label_cols, threshold):
    image_tensor = preprocess_image(pil_image).to(device)
    logits, _ = model(image_tensor)
    probs = torch.sigmoid(logits).cpu().squeeze(0).numpy()
    results = [
        {"biomarker": name, "probability": float(p), "positive": bool(p >= threshold)}
        for name, p in zip(label_cols, probs)
    ]
    results.sort(key=lambda r: r["probability"], reverse=True)
    return results


# ---------------------------------------------------------------------------
# Sidebar: model + threshold controls
# ---------------------------------------------------------------------------
st.sidebar.header("Model settings")

default_checkpoint_dir = config.CHECKPOINT_DIR
available_checkpoints = sorted(default_checkpoint_dir.glob("**/*.pt")) if default_checkpoint_dir.exists() else []

if available_checkpoints:
    checkpoint_choice = st.sidebar.selectbox(
        "Checkpoint",
        options=available_checkpoints,
        format_func=lambda p: str(p.relative_to(config.PROJECT_ROOT)),
    )
else:
    st.sidebar.warning(
        f"No checkpoints found under {default_checkpoint_dir}. "
        "Run experimental_runner.py first, or paste a path below."
    )
    manual_path = st.sidebar.text_input("Checkpoint path")
    checkpoint_choice = Path(manual_path) if manual_path else None

model_name = st.sidebar.selectbox(
    "Model architecture (must match the checkpoint)",
    ["EfficientNetBiLSTM", "EfficientNetTransformer", "AttentionUNet", "CalibratedEfficientNetEnsemble"],
)
sequence = "lstm" if "BiLSTM" in model_name or model_name == "AttentionUNet" else "transformer"
backbone = st.sidebar.selectbox("Backbone", ["efficientnet_b0", "resnet18", "densenet121"])
threshold = st.sidebar.slider("Positive threshold", 0.0, 1.0, 0.5, 0.05)

st.sidebar.caption(
    "Low-AUC labels from your ROC evaluation (VMT, Preretinal tissue/hemorrhage, "
    "Vitreous debris, Disruption of EZ) have very few positive examples -- treat "
    "their predictions with more caution than the high-AUC ones."
)

label_cols = config.LABEL_COLUMNS_OVERRIDE

# ---------------------------------------------------------------------------
# Main area: drag-and-drop uploader + results
# ---------------------------------------------------------------------------
st.title("OCT Biomarker Detector")
st.write("Drop one or more OCT B-scan images below to run them through the trained model.")

if checkpoint_choice is None or not Path(checkpoint_choice).exists():
    st.error("Select or provide a valid checkpoint path in the sidebar before uploading images.")
    st.stop()

model, device, val_f1, epoch = load_model(
    str(checkpoint_choice), model_name, sequence, backbone, len(label_cols)
)
st.success(
    f"Loaded `{model_name}` from `{Path(checkpoint_choice).name}` "
    f"(epoch {epoch}, val macro-F1 {val_f1:.4f}) on **{device}**"
)

uploaded_files = st.file_uploader(
    "Drag and drop OCT images here",
    type=["png", "jpg", "jpeg"],
    accept_multiple_files=True,
)

if uploaded_files:
    for uploaded_file in uploaded_files:
        pil_image = Image.open(uploaded_file)
        results = predict(model, device, pil_image, label_cols, threshold)
        positives = [r for r in results if r["positive"]]

        st.markdown("---")
        col_img, col_results = st.columns([1, 2])

        with col_img:
            st.image(pil_image, caption=uploaded_file.name, use_container_width=True)
            if positives:
                st.warning(f"{len(positives)} biomarker(s) flagged above threshold {threshold:.2f}")
            else:
                st.info(f"No biomarkers above threshold {threshold:.2f}")

        with col_results:
            st.subheader("Predicted biomarker probabilities")
            for r in results:
                label = f"**{r['biomarker']}**" if r["positive"] else r["biomarker"]
                bar_color = "red" if r["positive"] else "gray"
                st.write(f"{'🔴' if r['positive'] else '⚪'} {label} — {r['probability']:.3f}")
                st.progress(min(max(r["probability"], 0.0), 1.0))
else:
    st.info("Waiting for images... drag and drop files onto the uploader above.")