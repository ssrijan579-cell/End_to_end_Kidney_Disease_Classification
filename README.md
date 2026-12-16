# 🩺 Kidney Disease Classification Using Deep Learning

An end-to-end Deep Learning project that classifies kidney CT scan images into four categories using a **VGG16-based Convolutional Neural Network (CNN)**. The project provides an interactive web interface built with Streamlit, allowing users to upload medical images and view model predictions with class probabilities.

<p align="center">
  <b>Deep Learning | Computer Vision | CNN | VGG16 | TensorFlow | Streamlit</b>
</p>

---

## 🌐 Live Demo

**Try the application:**  
https://kidneydiseaseclassification-dgepfvsxk3jhnrywbedecv.streamlit.app/

**GitHub Repository:**  
https://github.com/ssrijan579-cell/End_to_end_Kidney_Disease_Classification

---

## 📌 Project Overview

Kidney diseases can present different abnormalities in medical imaging. This project explores the application of deep learning and computer vision to classify kidney CT scan images into four categories.

A pretrained VGG16 architecture is used as the foundation for image classification. The trained model processes uploaded images and predicts the most likely category.

### 🎯 Classification Categories

| Class | Description |
|---|---|
| Cyst | Kidney cyst images |
| Normal | Normal kidney images |
| Stone | Kidney stone images |
| Tumor | Kidney tumor images |

### ✨ Key Features

- Upload kidney CT scan images through a web interface.
- Automated image preprocessing.
- VGG16-based deep learning classification.
- Four-class prediction.
- Display predicted class and probability scores.
- Visualize class probabilities using a bar chart.
- Interactive Streamlit application.
- Cloud deployment using Streamlit Community Cloud.

---

## 🧠 Model Architecture

This project uses **VGG16**, a convolutional neural network architecture commonly used for image classification tasks.

The model accepts RGB images resized to 224 × 224 pixels.

### Model Workflow

1. Input CT scan image.
2. Convert image to RGB format.
3. Resize image to 224 × 224 pixels.
4. Normalize pixel values to the range 0–1.
5. Pass the processed image into the trained VGG16-based model.
6. Generate predictions for four output classes.
7. Identify the class with the highest predicted probability.
8. Display the result through the Streamlit interface.

### Architecture Flow

```text
          Input CT Scan Image
                   |
                   v
           Image Preprocessing
                   |
                   v
             RGB Conversion
                   |
                   v
             Resize 224x224
                   |
                   v
           Pixel Normalization
                   |
                   v
             VGG16 Model
                   |
                   v
           Softmax Classification
                   |
                   v
       Four-Class Probability Output
                   |
                   v
           Predicted Category
                   |
                   v
          Streamlit Dashboard
```

### Model Specifications

| Parameter | Value |
|---|---|
| Model Architecture | VGG16-based CNN |
| Framework | TensorFlow / Keras |
| Input Shape | 224 × 224 × 3 |
| Input Format | RGB |
| Normalization | Pixel values divided by 255 |
| Output Classes | 4 |
| Output Activation | Softmax |
| Model Format | HDF5 (`.h5`) |

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| TensorFlow | Deep learning framework |
| Keras | Neural network model interface |
| VGG16 | CNN architecture |
| NumPy | Numerical computations |
| Pillow | Image processing |
| Streamlit | Web application development |
| Altair | Chart visualization |
| PyArrow | Data serialization and chart support |
| Git & GitHub | Version control and source code management |
| Streamlit Community Cloud | Application deployment |

---

## 📂 Project Structure

```text
End_to_end_Kidney_Disease_Classification/
│
├── artifacts/
│   └── training/
│       └── model.h5
│
├── config/
│
├── research/
│
├── src/
│
├── streamlit_app.py
│
├── requirements.txt
│
├── requirements-dev.txt
│
├── .gitignore
│
└── README.md
```

---

## ⚙️ Installation and Setup

Follow these steps to run the project locally.

### 1. Clone the Repository

```bash
git clone https://github.com/ssrijan579-cell/End_to_end_Kidney_Disease_Classification.git
```

### 2. Navigate to the Project Directory

```bash
cd End_to_end_Kidney_Disease_Classification
```

### 3. Create a Conda Environment

```bash
conda create -n kidney python=3.10 -y
```

### 4. Activate the Environment

```bash
conda activate kidney
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit Application

```bash
streamlit run streamlit_app.py
```

The application will open in your browser, usually at:

```text
http://localhost:8501
```

---

## 📦 Model File

The trained model is stored at:

```text
artifacts/training/model.h5
```

The Streamlit application loads the saved model and uses it for image classification.

**Note:** Model training is not required when running the deployed prediction application.

---

## 🚀 Deployment

The application is deployed using **Streamlit Community Cloud**.

Deployment configuration:

- Repository: `ssrijan579-cell/End_to_end_Kidney_Disease_Classification`
- Branch: `main`
- Main application file: `streamlit_app.py`
- Python version: 3.11

The deployed application automatically installs dependencies from `requirements.txt`.

---

## 📊 Application Workflow

1. Open the deployed application.
2. Upload a kidney CT scan image.
3. The application preprocesses the image.
4. The trained model generates class probabilities.
5. The class with the highest probability is selected.
6. The application displays the prediction and probability visualization.

---

## 📸 Application Screenshots

Add screenshots of your actual deployed application here.

Suggested screenshots:

- Application homepage
- Image upload interface
- Prediction result
- Class probability visualization

Example Markdown:

```markdown
![Application Homepage](screenshots/homepage.png)

![Prediction Result](screenshots/prediction.png)
```

---

## ⚠️ Important Medical Disclaimer

This project is developed for **educational, academic, and research purposes only**.

It is not a clinically validated diagnostic system and must not be used to diagnose kidney diseases, make treatment decisions, or replace professional medical advice.

Predictions may be incorrect. Always consult qualified healthcare professionals for medical evaluation.

---

## 🔮 Future Improvements

- Improve classification performance through further model experimentation.
- Evaluate transfer learning and fine-tuning strategies.
- Add model evaluation metrics such as precision, recall, F1-score and confusion matrix.
- Improve model generalization using data augmentation.
- Add Grad-CAM visualizations for model interpretability.
- Improve deployment performance and inference speed.
- Add a more comprehensive prediction history and reporting interface.

---

## 👨‍💻 Author

**Srijan Srivastava**

- GitHub: https://github.com/ssrijan579-cell
- LinkedIn: https://www.linkedin.com/in/srijan-srivastava-1408762a5/

---

## ⭐ Support

If you find this project interesting, consider giving the repository a star ⭐ on GitHub.

**Built with Python, Deep Learning, TensorFlow, and Streamlit.**
