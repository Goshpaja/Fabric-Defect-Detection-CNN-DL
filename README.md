🧵 Fabric Defect Detection Using CNN and Deep Learning

📌 Project Overview

Fabric Defect Detection is a deep learning-based image classification project that uses a Convolutional Neural Network (CNN) to automatically identify defects in fabric images.

The system classifies uploaded fabric images into two categories:

Defect – Fabric images containing defects.

No Defect – Fabric images without defects.

A Streamlit web application is developed to allow users to upload fabric images and receive predictions using the trained CNN model.

🎯 Project Objectives

Develop a CNN-based fabric defect classification system.

Preprocess and analyse fabric images.

Build and compare multiple CNN architectures.

Evaluate model performance using classification metrics.

Integrate the trained model into a Streamlit application.

Provide an easy-to-use interface for fabric defect prediction.

🛠️ Technologies Used

Python

TensorFlow and Keras

Convolutional Neural Networks (CNN)

NumPy

Pandas

Matplotlib

Scikit-learn

Pillow (PIL)

Streamlit

Google Colab

Git and GitHub

📂 Dataset Information

The fabric image dataset contains 247 images belonging to two classes.

Class

Number of Images

Defect

106

No Defect

141

Total

247

Dataset Split

Dataset

Number of Images

Training

197

Validation

25

Testing

25

Total

247

Images were resized to 128 × 128 pixels and normalised before being provided to the CNN models.

🧠 CNN Model Implementation

Four CNN architectures were developed and evaluated.

The models explored convolutional layers, max pooling, batch normalisation, dropout, data augmentation and different training configurations.

Model Comparison

Model

Validation Accuracy

Test Accuracy

CNN Model 1

72%

68%

CNN Model 2

60%

60%

CNN Model 3

60%

60%

CNN Model 4

84%

88%

CNN Model 4 was selected based on its validation performance.

📊 Final Model Performance

The final CNN Model 4 achieved the following results on the test dataset:

Metric

Score

Accuracy

88%

Defect Precision

100%

Defect Recall

70%

Defect F1-Score

82.35%

Confusion Matrix

[[15  0]
 [ 3  7]]

The model correctly classified 22 out of 25 test images.

Note: The test dataset is relatively small. Further evaluation on a larger and more diverse dataset is required before real-world deployment.

🌐 Streamlit Web Application

A Streamlit application was developed using the trained CNN Model 4.

Application Features

Upload fabric images in JPG, JPEG and PNG formats.

Preview uploaded fabric images.

Predict whether fabric contains a defect.

Display defect probability.

Display Defect or No Defect classification.

View prediction history during the current session.

Download prediction history as a CSV file.

View prediction analytics dashboard.

Display project information and model performance.

📁 Project Structure

Fabric_defect_detection_CNN_DeepLearning/
│
├── app.py
├── fabric_cnn_final_model.keras
├── requirements.txt
├── README.md
└── .gitignore

⚙️ Installation and Execution

1. Clone the repository

git clone https://github.com/YOUR_USERNAME/Fabric-Defect-Detection-CNN.git

2. Navigate to the project directory

cd Fabric-Defect-Detection-CNN

3. Install the required dependencies

pip install -r requirements.txt

4. Run the Streamlit application

streamlit run app.py

The application will open in your web browser.

🔍 How to Use the Application

Open the Streamlit application.

Upload a fabric image.

Preview the uploaded image.

Click the Detect Fabric Defect button.

View the predicted classification.

Check the defect probability.

View prediction history and download the CSV report.

🚀 Future Enhancements

Increase the size and diversity of the training dataset.

Improve defect recall to reduce missed defects.

Experiment with transfer learning architectures.

Extend the system to identify and localise individual defects using object detection.

Deploy the application online.

Add support for additional fabric defect categories.

📝 Conclusion

This project demonstrates the application of deep learning and CNN architectures for automated fabric defect classification.

Four CNN models were implemented and compared, with CNN Model 4 achieving the best validation and test accuracy among the evaluated models.

The trained model was integrated into a Streamlit application, allowing users to upload fabric images and receive automated defect predictions.

The project demonstrates how computer vision and deep learning can support automated textile quality inspection.

Project: Fabric Defect Detection Using CNN
Domain: Deep Learning / Computer Vision
Application: Streamlit
Model: CNN Model 4
