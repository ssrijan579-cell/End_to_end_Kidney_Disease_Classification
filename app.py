
import os
import subprocess
import sys

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS

from cnnClassifier.utils.common import decodeImage
from cnnClassifier.pipeline.prediction import PredictionPipeline


# =====================================================
# ENVIRONMENT CONFIGURATION
# =====================================================

os.environ["LANG"] = "en_US.UTF-8"
os.environ["LC_ALL"] = "en_US.UTF-8"


# =====================================================
# FLASK APPLICATION
# =====================================================

app = Flask(__name__)
CORS(app)


# =====================================================
# CLIENT APPLICATION
# =====================================================

class ClientApp:

    def __init__(self):
        self.filename = "inputImage.jpg"
        self.classifier = PredictionPipeline(self.filename)


# Initialize classifier once when application loads
clApp = ClientApp()


# =====================================================
# HOME ROUTE
# =====================================================

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")


# =====================================================
# TRAIN ROUTE
# =====================================================

@app.route("/train", methods=["POST"])
def trainRoute():

    try:
        result = subprocess.run(
            [sys.executable, "main.py"],
            capture_output=True,
            text=True,
            check=True
        )

        return jsonify({
            "message": "Training completed successfully!",
            "output": result.stdout
        }), 200

    except subprocess.CalledProcessError as e:

        return jsonify({
            "error": "Training failed",
            "details": e.stderr
        }), 500

    except Exception as e:

        return jsonify({
            "error": str(e)
        }), 500


# =====================================================
# PREDICTION ROUTE
# =====================================================

@app.route("/predict", methods=["POST"])
def predictRoute():

    try:

        # Check JSON request
        if not request.is_json:
            return jsonify({
                "error": "Request must contain JSON data"
            }), 400

        data = request.get_json(silent=True)

        if not data or "image" not in data:
            return jsonify({
                "error": "Image data is missing"
            }), 400

        image = data["image"]

        if not isinstance(image, str) or not image.strip():
            return jsonify({
                "error": "Invalid image data"
            }), 400

        # Decode Base64 image and save it
        decodeImage(image, clApp.filename)

        # Run prediction
        result = clApp.classifier.predict()

        return jsonify(result), 200

    except Exception as e:

        app.logger.exception("Prediction failed")

        return jsonify({
            "error": "Prediction failed",
            "details": str(e)
        }), 500


# =====================================================
# RUN APPLICATION
# =====================================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=8080,
        debug=False
    )
