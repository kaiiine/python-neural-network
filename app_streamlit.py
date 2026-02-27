import json
import numpy as np
import streamlit as st
from streamlit_drawable_canvas import st_canvas
from PIL import Image

# =========================
#  Ton modèle (minimal)
# =========================

def relu(Z):
    return np.maximum(0, Z)

def softmax(Z):
    Z = Z - np.max(Z, axis=0, keepdims=True)
    expZ = np.exp(Z)
    return expZ / (np.sum(expZ, axis=0, keepdims=True) + 1e-15)

def forward_propagation(X, parameters):
    activations = {'A0': X}
    C = len(parameters) // 2

    # couches cachées (ReLU)
    for c in range(1, C):
        Z = parameters[f'W{c}'] @ activations[f'A{c-1}'] + parameters[f'b{c}']
        activations[f'Z{c}'] = Z
        activations[f'A{c}'] = relu(Z)

    # dernière couche: sigmoid (binaire) OU softmax (multi-classes)
    ZL = parameters[f'W{C}'] @ activations[f'A{C-1}'] + parameters[f'b{C}']
    activations[f'Z{C}'] = ZL

    out_dim = parameters[f'W{C}'].shape[0]
    if out_dim == 1:
        activations[f'A{C}'] = 1 / (1 + np.exp(-ZL))   # sigmoid
    else:
        activations[f'A{C}'] = softmax(ZL)            # softmax

    return activations

def load_parameters(filename="weight-backup.json"):
    with open(filename, "r") as f:
        raw = json.load(f)
    return {k: np.array(v) for k, v in raw.items()}

def predict_from_X(X, parameters):
    acts = forward_propagation(X, parameters)
    C = len(parameters) // 2
    AL = acts[f"A{C}"]

    if AL.shape[0] == 1:
        proba = float(AL[0, 0])
        pred = int(proba >= 0.5)
        return pred, np.array([1 - proba, proba])  # pseudo-probas 2 classes
    else:
        probs = AL[:, 0]
        pred = int(np.argmax(probs))
        return pred, probs

# =========================
#  Preprocess dessin -> (784,1)
# =========================

def preprocess_canvas_image(img_rgba, size=28, invert=True):
    """
    img_rgba: numpy array (H,W,4) venant du canvas (fond blanc, trait noir)
    """
    # RGBA -> PIL -> L (grayscale)
    pil = Image.fromarray(img_rgba.astype("uint8"), mode="RGBA").convert("L")

    # resize 28x28
    pil = pil.resize((size, size), Image.Resampling.LANCZOS)

    x = np.array(pil).astype(np.float32)

    # invert si besoin (sou remind: MNIST = chiffre clair sur fond sombre,
    # mais beaucoup de datasets maison = l'inverse)
    if invert:
        x = 255.0 - x

    # normalisation [0,1]
    x = x / 255.0

    # aplatir -> (784,1)
    X = x.reshape(-1, 1)

    return X, pil

# =========================
#  UI
# =========================

st.set_page_config(page_title="Digit Canvas Predictor", layout="centered")
st.title("🖊️ Canvas → Prédiction")

st.write("Dessine un chiffre, puis clique **Prédire**.")

col1, col2 = st.columns([2, 1])

with col2:
    stroke_width = st.slider("Épaisseur du trait", 4, 30, 14)
    invert = st.checkbox("Inverser (noir↔blanc)", value=True)
    size = st.selectbox("Taille modèle", [28], index=0)
    do_predict = st.button("Prédire")
    clear = st.button("Effacer")

with col1:
    canvas = st_canvas(
        fill_color="rgba(0, 0, 0, 0)",
        stroke_width=stroke_width,
        stroke_color="#000000",
        background_color="#FFFFFF",
        width=280,
        height=280,
        drawing_mode="freedraw",
        key="canvas",
    )

# Effacer: hack simple -> reset key (recharge page)
if clear:
    st.rerun()

# Charger les poids
try:
    parameters = load_parameters("weight-backup.json")
except FileNotFoundError:
    st.error("Je ne trouve pas `weight-backup.json` dans ce dossier.")
    st.stop()

if do_predict:
    if canvas.image_data is None:
        st.warning("Dessine quelque chose d’abord 🙂")
        st.stop()

    X, pil28 = preprocess_canvas_image(canvas.image_data, size=size, invert=invert)

    pred, probs = predict_from_X(X, parameters)

    st.subheader("Résultat")
    st.write(f"**Prédiction : {pred}**")

    st.write("Image 28×28 envoyée au modèle :")
    st.image(pil28.resize((140, 140), Image.Resampling.NEAREST), caption="Préprocess", clamp=True)

    st.write("Scores/probas :")
    st.write(probs)
