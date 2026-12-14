
# Industrial Defect Detection — Streamlit App

A mobile-friendly Streamlit interface for running image classification inference with your three saved Keras models:

- Custom CNN — `industrial_defect_cnn.keras`
- MobileNetV2 — `industrial_defect_mobilenet.keras`
- ResNet50 — `industrial_defect_resnet50.keras`

Features:
- Capture a photo directly from a phone or computer camera.
- Upload an existing image as an alternative.
- Switch between the three models at any time.
- View the original image and an inference-result image side by side.
- View predicted class, confidence, and per-class probabilities.

## 1. Project structure

```text
industrial_defect_streamlit/
├── app.py
├── config.json
├── requirements.txt
├── README.md
└── models/
    ├── industrial_defect_cnn.keras
    ├── industrial_defect_mobilenet.keras
    └── industrial_defect_resnet50.keras
```

Copy your actual `.keras` files into `models/`. The ZIP contains an empty `models/` folder placeholder because the trained model files were not attached to this request.

## 2. Important: set the correct class names

The three models were previously reported to return three outputs (`(1, 3)`). Edit `config.json` and replace the sample class names with the exact three class names used during training, in the exact same label order.

For example only:

```json
"class_names": ["Good", "Scratch", "Dent"]
```

Do not use this example unless it matches your training labels and their order.

## 3. Match preprocessing to training

The app provides a preprocessing selector for the currently selected model:

- `rescale_1_255`: divide RGB pixel values by 255.
- `mobilenet_v2`: TensorFlow MobileNetV2 `preprocess_input`.
- `resnet50`: TensorFlow ResNet50 `preprocess_input`.
- `none`: keep RGB values in the 0–255 range.

The defaults in `config.json` are sensible architecture-based starting points, **not verified training settings**. The preprocessing must exactly match what you used while training each model. You can change it in the sidebar for each inference session. Also set the model input width and height to the dimensions used during training.

If all models were trained with the same preprocessing, select that same option for each model.

## 4. Install and run on Windows

Open Command Prompt or PowerShell in this project folder.

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Streamlit will print a local URL, normally `http://localhost:8501`.

## 5. Use it from a mobile phone

1. Connect the phone and computer to the same Wi-Fi network.
2. Find your computer's local IPv4 address by running `ipconfig` in Command Prompt.
3. Start Streamlit so it listens on your network:

```bash
streamlit run app.py --server.address 0.0.0.0
```

4. On your phone, open `http://YOUR_COMPUTER_IP:8501` (replace the example with your computer's IPv4 address).
5. Allow camera access and tap **Take a picture**.

If Windows Firewall asks, allow Python/Streamlit on your private network. Camera access generally requires localhost or a secure HTTPS context in modern mobile browsers; if the phone browser blocks camera access over a plain local-network HTTP address, use a trusted HTTPS tunnel or deploy the app to a host with HTTPS.

## 6. Notes

- This app loads the selected model only; switching the selector loads the other model.
- The app uses `compile=False` because training/optimizer state is not needed for inference.
- If your model contains custom layers or custom loss/metric objects, add their definitions and pass them through `custom_objects` in `load_model_cached`.
- The displayed inference image is the original photo with the predicted class and confidence overlaid. It is not a segmentation/heatmap. If you need a defect-location heatmap, the models must expose localization output or a separate explainability method must be added.
- The model outputs are interpreted as probabilities when they are non-negative and sum to approximately 1; otherwise softmax is applied to logits.
