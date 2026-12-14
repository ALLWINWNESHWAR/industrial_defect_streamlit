import json
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

APP_DIR = Path(__file__).resolve().parent
MODELS_DIR = APP_DIR / "models"
CONFIG_PATH = APP_DIR / "config.json"

st.set_page_config(
    page_title="Industrial Defect Classifier",
    page_icon="🔍",
    layout="wide",
)

DEFAULT_CONFIG = {
    "class_names": ["Class 1", "Class 2", "Class 3"],
    "models": {
        "Custom CNN": {
            "file": "industrial_defect_cnn.keras",
            "image_size": [224, 224],
            "preprocessing": "rescale_1_255"
        },
        "MobileNetV2": {
            "file": "industrial_defect_mobilenet.keras",
            "image_size": [224, 224],
            "preprocessing": "mobilenet_v2"
        },
        "ResNet50": {
            "file": "industrial_defect_resnet50.keras",
            "image_size": [224, 224],
            "preprocessing": "resnet50"
        }
    }
}

PREPROCESSING_OPTIONS = {
    "rescale_1_255": "Divide pixel values by 255 (0–1)",
    "mobilenet_v2": "MobileNetV2 preprocess_input (-1 to 1)",
    "resnet50": "ResNet50 preprocess_input (Caffe)",
    "none": "No preprocessing (0–255)"
}


def load_config():
    if not CONFIG_PATH.exists():
        CONFIG_PATH.write_text(json.dumps(DEFAULT_CONFIG, indent=4), encoding="utf-8")
    try:
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        st.error(f"Could not read config.json: {exc}")
        st.stop()


@st.cache_resource(show_spinner="Loading selected model...")
def load_model_cached(model_path_string, file_mtime):
    # TensorFlow is imported lazily so the app can show setup errors clearly.
    import tensorflow as tf
    return tf.keras.models.load_model(model_path_string, compile=False)


def preprocess_image(image, image_size, preprocessing):
    import tensorflow as tf

    width, height = int(image_size[0]), int(image_size[1])
    image = image.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
    array = np.asarray(image, dtype=np.float32)

    if preprocessing == "rescale_1_255":
        array = array / 255.0
    elif preprocessing == "mobilenet_v2":
        array = tf.keras.applications.mobilenet_v2.preprocess_input(array)
    elif preprocessing == "resnet50":
        array = tf.keras.applications.resnet50.preprocess_input(array)
    elif preprocessing == "none":
        pass
    else:
        raise ValueError(f"Unknown preprocessing option: {preprocessing}")

    return np.expand_dims(array, axis=0)


def to_probabilities(raw_output):
    values = np.asarray(raw_output).squeeze()
    if values.ndim == 0:
        values = np.array([float(values)])
    values = values.astype(float).reshape(-1)

    # Preserve already-normalized probabilities; otherwise apply softmax.
    if np.all(values >= 0) and np.all(values <= 1) and np.isclose(values.sum(), 1.0, atol=1e-3):
        return values
    shifted = values - np.max(values)
    exp_values = np.exp(shifted)
    return exp_values / exp_values.sum()


def make_result_image(image, label, confidence):
    result = image.convert("RGB").copy()
    draw = ImageDraw.Draw(result)
    banner_height = max(58, result.height // 8)
    draw.rectangle((0, 0, result.width, banner_height), fill=(15, 23, 42))
    text = f"{label}  |  {confidence:.1%}"
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", max(16, result.width // 28))
    except OSError:
        font = ImageFont.load_default()
    draw.text((16, 12), text, fill=(255, 255, 255), font=font)
    return result


def main():
    config = load_config()
    model_config = config.get("models", {})
    class_names = config.get("class_names", DEFAULT_CONFIG["class_names"])

    st.title("Industrial Parts Defect Detection")
    st.caption("Capture or upload an image, choose a trained model, and run image classification.")

    with st.sidebar:
        st.header("Inference settings")
        model_name = st.selectbox("Select model", list(model_config.keys()))
        selected_config = model_config[model_name]
        model_path = MODELS_DIR / selected_config["file"]

        default_preprocess = selected_config.get("preprocessing", "rescale_1_255")
        preprocess_options = list(PREPROCESSING_OPTIONS.keys())
        if default_preprocess not in preprocess_options:
            default_preprocess = "rescale_1_255"
        preprocessing = st.selectbox(
            "Image preprocessing",
            preprocess_options,
            index=preprocess_options.index(default_preprocess),
            format_func=lambda key: PREPROCESSING_OPTIONS[key],
            help="This must match the preprocessing used when the selected model was trained."
        )

        configured_size = selected_config.get("image_size", [224, 224])
        image_width = st.number_input("Model input width", min_value=32, max_value=1024,
                                      value=int(configured_size[0]), step=32)
        image_height = st.number_input("Model input height", min_value=32, max_value=1024,
                                       value=int(configured_size[1]), step=32)
        st.divider()
        st.caption("Change the model at any time using the model selector above.")

    if not model_path.exists():
        st.warning(f"Model file not found: `models/{selected_config['file']}`")
        st.info("Copy your three .keras files into the project's `models` folder. See README.md.")
        st.stop()

    camera_col, upload_col = st.columns(2)
    with camera_col:
        st.subheader("Take a picture")
        camera_image = st.camera_input("Use your phone or computer camera", key="camera_capture")
    with upload_col:
        st.subheader("Or upload an image")
        uploaded_image = st.file_uploader(
            "Choose an image", type=["jpg", "jpeg", "png", "bmp", "webp"],
            key="image_upload"
        )

    selected_file = camera_image if camera_image is not None else uploaded_image
    if selected_file is None:
        st.info("Take a picture with the camera or upload an image to begin.")
        st.markdown(
            "**Mobile tip:** Open this app's network URL in your phone browser. "
            "Allow camera permission when prompted."
        )
        return

    try:
        original_image = Image.open(selected_file).convert("RGB")
    except Exception as exc:
        st.error(f"Could not open this image: {exc}")
        return

    try:
        mtime = model_path.stat().st_mtime
        model = load_model_cached(str(model_path), mtime)
        input_array = preprocess_image(
            original_image, (image_width, image_height), preprocessing
        )
        with st.spinner(f"Running {model_name} inference..."):
            prediction = model.predict(input_array, verbose=0)
        probabilities = to_probabilities(prediction)

        if len(probabilities) != len(class_names):
            st.error(
                f"The model returned {len(probabilities)} outputs, but config.json contains "
                f"{len(class_names)} class names. Update class_names in config.json so the "
                "number and order match the model's training labels."
            )
            st.write("Raw output:", probabilities.tolist())
            return

        best_index = int(np.argmax(probabilities))
        predicted_label = class_names[best_index]
        confidence = float(probabilities[best_index])
        inference_image = make_result_image(original_image, predicted_label, confidence)

        st.divider()
        st.subheader("Input image and inference result")
        left, right = st.columns(2)
        with left:
            st.markdown("**Input image**")
            st.image(original_image, use_container_width=True)
        with right:
            st.markdown("**Inference image**")
            st.image(inference_image, use_container_width=True)

        st.success(f"Prediction: **{predicted_label}**")
        st.metric("Confidence", f"{confidence:.2%}")
        st.subheader("Class probabilities")
        probability_table = {
            "Class": class_names,
            "Probability": [float(x) for x in probabilities],
            "Confidence": [f"{float(x):.2%}" for x in probabilities],
        }
        st.bar_chart(
            {class_names[i]: float(probabilities[i]) for i in range(len(class_names))}
        )
        st.dataframe(probability_table, hide_index=True, use_container_width=True)

        with st.expander("Inference details"):
            st.write(f"**Model:** {model_name}")
            st.write(f"**Model file:** `models/{selected_config['file']}`")
            st.write(f"**Input tensor shape:** `{input_array.shape}`")
            st.write(f"**Preprocessing:** `{preprocessing}`")
            st.write(f"**Raw model output:** `{np.asarray(prediction).tolist()}`")

    except ImportError:
        st.error("TensorFlow is not installed. Install dependencies with: `pip install -r requirements.txt`")
    except Exception as exc:
        st.exception(exc)


if __name__ == "__main__":
    main()
