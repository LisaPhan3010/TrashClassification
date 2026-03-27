# GARBAGE CLASSIFICATION SYSTEM

> A deep-learning model that classifies waste images into 12 categories and tells you exactly which bin it belongs in (recycle, compost, trash)

## 🚀 Features
- Image classification using **MobileNetV2**
- Predicts fine-grained classes (e.g., plastic, paper, glass)
- Maps predictions into:
  - ♻️ Recycle
  - 🌱 Compost
  - 🗑️ Trash
- Interactive web app using **Streamlit**


## Model
- Architecture: MobileNetV2 (pretrained on ImageNet)
- Fine-tuned on garbage classification dataset
- Input size: 128 × 128
- Output: 12 classes

## 📊 Results
- Validation Accuracy: XX%  ← (put your actual number)
- Includes:
  - Classification report
  - Confusion matrix

## Setup
### 1. Clone the repo
```bash
git clone https://github.com/LisaPhan3010/TrashClassification.git
cd TrashClassification
pip install -r requirements.txt
```

## Training
1. Open `notebooks/trainData.ipynb` in Google Colab
2. Upload your dataset to Google Drive and update `data_dir` in the notebook
3. Run all cells — the best model is saved automatically as `best_model.h5`
4. Download `best_model.h5` and place it in the `model/` folder:

## Dataset
 - This project use the dataset from Kaggle
 https://www.kaggle.com/datasets/mostafaabla/garbage-classification

## Running the App
 
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`, upload a waste image, and get an instant prediction.

## Demo
![Demo](demo_image/trash_classification.png)