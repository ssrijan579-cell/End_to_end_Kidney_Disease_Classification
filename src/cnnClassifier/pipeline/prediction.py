
import os
import numpy as np
import tensorflow as tf


class PredictionPipeline:

    def __init__(self, filename):

        self.filename = filename

        self.model_path = os.path.join(
            "artifacts",
            "training",
            "model.h5"
        )

        self.model = None

        self.class_names = [
            "Cyst",
            "Normal",
            "Stone",
            "Tumor"
        ]

    def predict(self):

        # Load the trained model only once
        if self.model is None:

            if not os.path.exists(self.model_path):
                raise FileNotFoundError(
                    f"Model not found: {self.model_path}"
                )

            self.model = tf.keras.models.load_model(
                self.model_path,
                compile=False
            )

        # Check uploaded image
        if not os.path.exists(self.filename):
            raise FileNotFoundError(
                f"Image not found: {self.filename}"
            )

        # Load image using TensorFlow
        test_image = tf.keras.utils.load_img(
            self.filename,
            target_size=(224, 224),
            color_mode="rgb"
        )

        # Convert image into NumPy array
        test_image = tf.keras.utils.img_to_array(
            test_image
        )

        # Normalize exactly as training generator
        test_image = test_image / 255.0

        # Add batch dimension
        test_image = np.expand_dims(
            test_image,
            axis=0
        )

        # Predict
        predictions = self.model.predict(
            test_image,
            verbose=0
        )

        probabilities = predictions[0]

        if len(probabilities) != len(self.class_names):
            raise ValueError(
                f"Expected 4 outputs, got {len(probabilities)}"
            )

        predicted_index = int(
            np.argmax(probabilities)
        )

        predicted_class = self.class_names[predicted_index]

        confidence = float(
            probabilities[predicted_index]
        )

        return {
            "predicted_class": predicted_class,
            "confidence": confidence,
            "probabilities": {
                name: float(probability)
                for name, probability in zip(
                    self.class_names,
                    probabilities
                )
            }
        }
