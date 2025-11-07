from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
from torchvision import models, transforms
from PIL import Image
import io
import joblib

app = Flask(__name__)
CORS(app)

# Load model + labels
class_labels = joblib.load("class_labels.pkl")
model = models.mobilenet_v2(pretrained=False)
model.classifier[1] = torch.nn.Linear(model.last_channel, len(class_labels))
model.load_state_dict(torch.load("flower_model.pth", map_location="cpu"))
model.eval()

# Image transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

@app.route("/")
def home():
    return "🌸 Flower Classifier API is running!"

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    image_file = request.files["image"]
    image = Image.open(io.BytesIO(image_file.read())).convert("RGB")
    image = transform(image).unsqueeze(0)

    with torch.no_grad():
        outputs = model(image)
        _, pred = outputs.max(1)
    
    flower_name = class_labels[pred.item()]
    return jsonify({"prediction": flower_name})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
