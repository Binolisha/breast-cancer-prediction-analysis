# 🩺 Breast Cancer Prediction

A machine learning project that predicts whether a breast tumor is **benign** or **malignant** based on measurements from a digitized image of a fine needle aspirate (FNA), using the Wisconsin Diagnostic Breast Cancer dataset. Includes an interactive **Streamlit** app for live predictions.

🔗 **Live demo:** [Add your Streamlit Cloud link here once deployed]

## 📌 Project overview

- **Goal:** Classify tumors as benign or malignant from 30 numeric cell-nuclei features.
- **Dataset:** [Wisconsin Diagnostic Breast Cancer dataset](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) (569 samples, 30 features).
- **Models tried:** Logistic Regression, Random Forest, SVM (see `notebooks/model_training.ipynb` for comparison).
- **Best model:** *[fill in — e.g. "Random Forest, 97% accuracy, 0.98 recall on malignant class"]*

## 🗂️ Project structure

```
cancer-prediction/
├── data/                     # Raw dataset
├── notebooks/
│   └── model_training.ipynb  # EDA, preprocessing, training, evaluation
├── models/
│   ├── model.pkl              # Trained model
│   └── scaler.pkl             # Fitted feature scaler
├── app.py                    # Streamlit app
├── requirements.txt
└── README.md
```

## ⚙️ How it works

1. **Data preprocessing** — feature scaling with `StandardScaler`, train/test split.
2. **Model training** — trained and compared multiple classifiers using cross-validation.
3. **Evaluation** — assessed with accuracy, precision, recall, F1-score, and ROC-AUC, prioritizing recall on the malignant class (minimizing false negatives matters most in a medical context).
4. **Deployment** — the trained model and scaler are saved with `joblib` and loaded into a Streamlit app where users can input measurements and get a live prediction with confidence scores.

## 🚀 Running locally

```bash
# Clone the repo
git clone https://github.com/<your-username>/cancer-prediction.git
cd cancer-prediction

# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the Streamlit app
streamlit run app.py
```

## 📊 Results

| Model               | Accuracy | Precision | Recall | F1-score |
|---------------------|----------|-----------|--------|----------|
| Logistic Regression | ...      | ...       | ...    | ...      |
| Random Forest       | ...      | ...       | ...    | ...      |
| SVM                 | ...      | ...       | ...    | ...      |

*(Fill in with your actual notebook results.)*

## 🖥️ Streamlit app preview

*(Add a screenshot of your app here once running: `![app screenshot](assets/screenshot.png)`)*

## ⚠️ Disclaimer

This project is for educational purposes only and is **not** intended for real-world medical diagnosis.

## 📄 License

This project is licensed under the MIT License.
