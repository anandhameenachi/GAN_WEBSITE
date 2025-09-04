import io
import os
import base64
import numpy as np
import cv2
from PIL import Image
from flask import Flask, request, jsonify, render_template
from keras.models import load_model
import gdown
from Crypto.PublicKey import RSA
from Crypto.Signature import pkcs1_15
from Crypto.Hash import SHA256

app = Flask(__name__, template_folder="templates", static_folder="static")

# ==================== CONFIG ====================
GENERATOR_ID = "1HADjFS6_WkT58npP7ryBEMpqAP04s8_k"
DISCRIMINATOR_ID = "1Gh6V3bVN8MSAvTs_EBk6JlL_Wy57tOq2"

GENERATOR_PATH = "generator_epoch_final.h5"
DISCRIMINATOR_PATH = "discriminator_epoch_final.h5"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PRIVATE_KEY_PATH = os.path.join(BASE_DIR, "private_key.pem")
PUBLIC_KEY_PATH = os.path.join(BASE_DIR, "public_key.pem")

LATENT_DIM = 100
IMG_SIZE = (64, 64)
# =================================================


# --------- Download models if missing ----------
if not os.path.exists(GENERATOR_PATH):
    print("Downloading generator model...")
    gdown.download(f"https://drive.google.com/uc?id={GENERATOR_ID}", GENERATOR_PATH, quiet=False)

if not os.path.exists(DISCRIMINATOR_PATH):
    print("Downloading discriminator model...")
    gdown.download(f"https://drive.google.com/uc?id={DISCRIMINATOR_ID}", DISCRIMINATOR_PATH, quiet=False)

# --------- Load models ----------
print("Loading models...")
generator = load_model(GENERATOR_PATH, compile=False)
discriminator = load_model(DISCRIMINATOR_PATH, compile=False)
print("Models loaded.")

# --------- Load or generate RSA key pair ----------
if not os.path.exists(PRIVATE_KEY_PATH):
    print("Generating RSA key pair...")
    key = RSA.generate(2048)
    with open(PRIVATE_KEY_PATH, "wb") as f:
        f.write(key.export_key())
    with open(PUBLIC_KEY_PATH, "wb") as f:
        f.write(key.publickey().export_key())
    private_key = key
    public_key = key.publickey()
else:
    with open(PRIVATE_KEY_PATH, "rb") as f:
        private_key = RSA.import_key(f.read())
    with open(PUBLIC_KEY_PATH, "rb") as f:
        public_key = RSA.import_key(f.read())


# ==================== HELPER FUNCTIONS ====================
def sign_bytes(data_bytes, private_key):
    h = SHA256.new(data_bytes)
    return pkcs1_15.new(private_key).sign(h)

def verify_bytes(data_bytes, signature, public_key):
    h = SHA256.new(data_bytes)
    try:
        pkcs1_15.new(public_key).verify(h, signature)
        return True
    except (ValueError, TypeError):
        return False

def array_to_png_bytes(arr):
    img = Image.fromarray(arr)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=False)
    return buf.getvalue()

def png_bytes_to_base64(png_bytes):
    return base64.b64encode(png_bytes).decode("ascii")

def base64_to_numpy_img(b64str):
    b = base64.b64decode(b64str)
    img = Image.open(io.BytesIO(b)).convert("RGB")
    return np.array(img)

def prepare_for_discriminator(img_uint8):
    arr = cv2.resize(img_uint8, IMG_SIZE)
    arrf = arr.astype("float32") / 255.0
    return np.expand_dims(arrf, axis=0)
# ==========================================================


# ==================== ROUTES ====================
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/process", methods=["POST"])
def api_process():
    if "image" in request.files:
        file = request.files["image"]
        pil = Image.open(file.stream).convert("RGB")
        img_uint8 = np.array(pil)
    else:
        data = request.get_json(force=True)
        if data is None or "image_b64" not in data:
            return jsonify({"error": "No image provided"}), 400
        img_uint8 = base64_to_numpy_img(data["image_b64"])

    img_resized = cv2.resize(img_uint8, IMG_SIZE)
    arr_for_disc = prepare_for_discriminator(img_resized)

    # ---- Discriminator on real image ----
    decision_score = float(discriminator.predict(arr_for_disc)[0][0])
    img_std = float(np.std(img_resized))
    min_std, max_std = 15.0, 60.0
    if decision_score > 0.5 and min_std <= img_std <= max_std:
        decision_real = f"✅ Real Image (Score={decision_score:.4f}, Std={img_std:.1f}) → ALLOW"
    else:
        decision_real = f"❌ Fake/Noisy Image (Score={decision_score:.4f}, Std={img_std:.1f}) → DENY"

    # ---- Sign image ----
    png_bytes = array_to_png_bytes(img_resized)
    signature = sign_bytes(png_bytes, private_key)
    verified = verify_bytes(png_bytes, signature, public_key)
    sign_status = "🔐 Signature Verified" if verified else "❌ Signature Failed"

    # ---- Generate fake image ----
    noise = np.random.normal(0, 1, (1, LATENT_DIM))
    fake_img = generator.predict(noise)[0]  # [-1,1]
    fake_disp = ((fake_img + 1) * 127.5).astype(np.uint8)
    fake_png_bytes = array_to_png_bytes(fake_disp)

    # ---- Discriminator on fake ----
    fake_arr_for_disc = np.expand_dims((fake_img + 1) / 2.0, axis=0)
    decision_score_fake = float(discriminator.predict(fake_arr_for_disc)[0][0])
    fake_std = float(np.std(fake_disp))
    if decision_score_fake > 0.5 and min_std <= fake_std <= max_std:
        decision_fake = f"⚠️ Generated Image (Score={decision_score_fake:.4f}, Std={fake_std:.1f}) → ALLOW "
    else:
        decision_fake = f"❌ Generated Image (Score={decision_score_fake:.4f}, Std={fake_std:.1f}) → DENY "

    return jsonify({
        "input_image_png_b64": png_bytes_to_base64(png_bytes),
        "signature_hex": signature.hex(),
        "sign_status": sign_status,
        "decision_real": decision_real,
        "generated_image_png_b64": png_bytes_to_base64(fake_png_bytes),
        "decision_fake": decision_fake
    })

@app.route("/api/public_key", methods=["GET"])
def api_pubkey():
    return jsonify({"public_key_pem": public_key.export_key().decode("utf-8")})
# ==========================================================


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860, debug=True)
