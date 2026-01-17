from flask import Flask, render_template, request, jsonify
import tensorflow as tf
import numpy as np
import cv2
import os

# ==============================
# PARAMÈTRES
# ==============================
IMG_SIZE = 256

app = Flask(__name__)

# ==============================
# CHARGEMENT DU MODÈLE
# ==============================
MODEL_PATH = "model/unet_multiclass_rdd.h5"
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Le fichier modèle n'a pas été trouvé : {MODEL_PATH}")

model = tf.keras.models.load_model(MODEL_PATH, compile=False)

# ==============================
# DÉFINITION DES CLASSES
# ==============================
CLASS_NAMES = {
    0: "Background",
    1: "Fissures longitudinales",
    2: "Fissures transversales",
    3: "Fissures crocodiles",
    5: "Nids-de-poule"
}

# ==============================
# FONCTION DE PRÉTRAITEMENT
# ==============================
def preprocess_image(img_path_or_bytes, target_size=(256, 256)):
    """
    img_path_or_bytes : chemin de l'image (str) ou bytes (upload via Flask)
    """
    if isinstance(img_path_or_bytes, bytes):
        # Lecture depuis l'upload
        img_array = np.frombuffer(img_path_or_bytes, np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    else:
        # Lecture depuis fichier
        img = cv2.imread(img_path_or_bytes)

    if img is None:
        return None

    # Convertir en grayscale
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Redimensionner
    img = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)
    # Normaliser
    img = img.astype(np.float32) / 255.0

    return img

# ==============================
# ROUTES
# ==============================
@app.route("/")
def index():
    return render_template("index.html")

# @app.route("/predict", methods=["POST"])
# def predict():
#     # Récupération de l'image envoyée
#     file = request.files["image"]
#     img = preprocess_image(file.read(), target_size=(IMG_SIZE, IMG_SIZE))

#     if img is None:
#         return jsonify({"error": "Impossible de lire l'image"}), 400

#     # Préparation du tenseur
#     input_tensor = np.expand_dims(img, axis=(0, -1))  # (1, 256, 256, 1)

#     # Prédiction
#     pred = model.predict(input_tensor)
#     mask = np.argmax(pred[0], axis=-1)

#     # Classe dominante
#     dominant_class = int(np.bincount(mask.flatten()).argmax())
#     class_name = CLASS_NAMES.get(dominant_class, "Inconnu")

#     return jsonify({
#         "class_id": dominant_class,
#         "class_name": class_name
#     })

import base64

@app.route("/predict", methods=["POST"])
def predict():
    file = request.files["image"]
    img_bytes = file.read()

    img = preprocess_image(img_bytes, target_size=(IMG_SIZE, IMG_SIZE))
    if img is None:
        return jsonify({"error": "Impossible de lire l'image"}), 400

    # Tenseur pour le modèle
    input_tensor = np.expand_dims(img, axis=(0, -1))

    # Prédiction
    pred = model.predict(input_tensor)
    mask = np.argmax(pred[0], axis=-1)

    # Classe dominante
    dominant_class = int(np.bincount(mask.flatten()).argmax())
    class_name = CLASS_NAMES.get(dominant_class, "Inconnu")

    # ===== CRÉATION DU MASQUE COLORÉ =====
    color_mask = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)

    if dominant_class == 1:
        color_mask[mask == 1] = (255, 0, 0)
    elif dominant_class == 2:
        color_mask[mask == 2] = (0, 255, 0)
    elif dominant_class == 3:
        color_mask[mask == 3] = (0, 0, 255)
    elif dominant_class == 5:
        color_mask[mask == 5] = (255, 255, 0)

    # Image originale
    original = (img * 255).astype(np.uint8)
    original_rgb = cv2.cvtColor(original, cv2.COLOR_GRAY2BGR)

    # Overlay
    overlay = cv2.addWeighted(original_rgb, 0.6, color_mask, 0.4, 0)

    # Conversion base64
    _, buffer1 = cv2.imencode(".png", original_rgb)
    _, buffer2 = cv2.imencode(".png", overlay)

    original_b64 = base64.b64encode(buffer1).decode("utf-8")
    overlay_b64 = base64.b64encode(buffer2).decode("utf-8")

    return jsonify({
        "class_name": class_name,
        "original": original_b64,
        "overlay": overlay_b64
    })


# ==============================
# LANCEMENT DU SERVEUR
# ==============================
if __name__ == "__main__":
    app.run(debug=True)
