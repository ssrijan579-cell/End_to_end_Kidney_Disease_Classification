
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from urllib.parse import urlparse

import mlflow
import mlflow.keras

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

from cnnClassifier.entity.config_entity import EvaluationConfig
from cnnClassifier.utils.common import save_json


class Evaluation:

    def __init__(self, config: EvaluationConfig):
        self.config = config
        self.output_dir = Path("artifacts/evaluation")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _valid_generator(self):

        datagenerator_kwargs = dict(
            rescale=1.0 / 255,
            validation_split=0.20
        )

        dataflow_kwargs = dict(
            target_size=self.config.params_image_size[:-1],
            batch_size=self.config.params_batch_size,
            interpolation="bilinear"
        )

        valid_datagenerator = tf.keras.preprocessing.image.ImageDataGenerator(
            **datagenerator_kwargs
        )

        self.valid_generator = valid_datagenerator.flow_from_directory(
            directory=self.config.training_data,
            subset="validation",
            shuffle=False,
            class_mode="categorical",
            **dataflow_kwargs
        )

    @staticmethod
    def load_model(path: Path) -> tf.keras.Model:
        return tf.keras.models.load_model(path)

    def evaluation(self):

        print("\nLoading trained model...")

        self.model = self.load_model(self.config.path_of_model)

        print("Loading validation images...")

        self._valid_generator()

        print("\nEvaluating model...")

        self.valid_generator.reset()

        self.score = self.model.evaluate(
            self.valid_generator,
            verbose=1
        )

        self.valid_generator.reset()

        predictions = self.model.predict(
            self.valid_generator,
            verbose=1
        )

        y_pred = np.argmax(predictions, axis=1)
        y_true = self.valid_generator.classes

        class_indices = self.valid_generator.class_indices

        class_names = [
            name for name, index in sorted(
                class_indices.items(),
                key=lambda item: item[1]
            )
        ]

        print("\nClass mapping:")
        print(class_indices)

        print("\nClassification Report:")

        report = classification_report(
            y_true,
            y_pred,
            labels=list(range(len(class_names))),
            target_names=class_names,
            zero_division=0
        )

        print(report)

        report_path = self.output_dir / "classification_report.txt"

        with open(report_path, "w") as file:
            file.write(report)

        print(f"Classification report saved: {report_path}")

        print("\nConfusion Matrix:")

        cm = confusion_matrix(
            y_true,
            y_pred,
            labels=list(range(len(class_names)))
        )

        print(cm)

        display = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=class_names
        )

        fig, ax = plt.subplots(figsize=(8, 6))

        display.plot(
            cmap="Blues",
            values_format="d",
            ax=ax,
            colorbar=False
        )

        plt.title("Kidney Disease Classification - Confusion Matrix")
        plt.tight_layout()

        matrix_path = self.output_dir / "confusion_matrix.png"

        plt.savefig(matrix_path, dpi=300)
        plt.close(fig)

        print(f"Confusion matrix saved: {matrix_path}")

        self.save_score()

    def save_score(self):

        scores = {
            "loss": float(self.score[0]),
            "accuracy": float(self.score[1])
        }

        save_json(
            path=self.output_dir / "scores.json",
            data=scores
        )

        print("\nEvaluation scores:")
        print(scores)

    def log_into_mlflow(self):

        mlflow.set_registry_uri(self.config.mlflow_uri)

        tracking_url_type_store = urlparse(
            mlflow.get_tracking_uri()
        ).scheme

        with mlflow.start_run():

            mlflow.log_params(self.config.all_params)

            mlflow.log_metrics({
                "loss": float(self.score[0]),
                "accuracy": float(self.score[1])
            })

            if tracking_url_type_store != "file":

                mlflow.keras.log_model(
                    self.model,
                    "model",
                    registered_model_name="VGG16Model"
                )

            else:

                mlflow.keras.log_model(
                    self.model,
                    "model"
                )
