# AI-Driven Phishing Email Detection Using NLP

A simple, professional Final Year Project web application that detects whether
an email is **Phishing** or **Legitimate** using Natural Language Processing
(NLP) and Machine Learning.

---

## Project Description

Phishing emails remain one of the most common cyber-attack vectors, tricking
users into revealing sensitive information such as passwords and banking
details. This project uses classical NLP preprocessing (HTML/punctuation
removal, lowercasing, stopword removal, tokenization) combined with TF-IDF
feature extraction and three machine learning classifiers — **Logistic
Regression**, **Naive Bayes**, and **Random Forest** — to automatically
classify emails as phishing or legitimate, complete with a confidence score,
suspicious-keyword detection, and a downloadable PDF report.

---

## Features

- 🔍 Paste any email text and instantly get a Phishing / Legitimate prediction
- 📊 Confidence score for every prediction
- 🚩 Suspicious keyword highlighting (e.g. "verify", "urgent", "click here")
- 📄 Automatic PDF report generation for every analyzed email
- 📈 Model Performance page with Accuracy, Precision, Recall, F1 Score,
  Confusion Matrix and comparison chart
- 🎨 Clean, responsive Bootstrap 5 interface with simple animations
- 🧠 Trains and compares 3 ML models, automatically keeping the best one

---

## Tech Stack

**Frontend:** HTML5, CSS3, Bootstrap 5, JavaScript
**Backend:** Python, Flask
**Machine Learning:** Scikit-learn, Pandas, NumPy, NLTK
**Visualization:** Matplotlib, Seaborn
**Reports:** ReportLab (PDF generation)

---

## Folder Structure

```
AI_Phishing_Detection/
│
├── app.py                     # Flask application (routes/backend)
├── train_models.py            # Trains & compares ML models, saves best one
├── requirements.txt           # Python dependencies
├── README.md                  # This file
├── model.pkl                  # Saved best-performing trained model
├── vectorizer.pkl             # Saved TF-IDF vectorizer
│
├── dataset/
│   ├── generate_dataset.py      # Generates the sample email dataset
│   ├── phishing_email_dataset.csv
│   └── cleaned_dataset.csv      # Dataset after NLP cleaning
│
├── notebooks/
│   └── phishing_detection.ipynb # Full EDA + training walkthrough
│
├── templates/                 # Jinja2 HTML templates
│   ├── base.html
│   ├── home.html
│   ├── about.html
│   ├── detector.html
│   └── performance.html
│
├── static/
│   ├── css/style.css
│   ├── js/script.js
│   └── images/                # Confusion matrix & comparison chart images
│
├── models/                    # Copy of model, vectorizer & metrics.json
├── reports/                   # Auto-generated PDF reports
└── utils/
    ├── preprocessing.py        # Text cleaning / NLP pipeline
    └── report_generator.py     # PDF report generator
```

---

## Installation & Setup

1. **Clone / extract the project folder**

2. **Create a virtual environment (recommended)**
   ```bash
   python -m venv venv
   venv\Scripts\activate      # Windows
   source venv/bin/activate   # macOS/Linux
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **(First time only) Generate the dataset**
   ```bash
   cd dataset
   python generate_dataset.py
   cd ..
   ```
   > 💡 For a stronger real-world model, replace `phishing_email_dataset.csv`
   > with a real Kaggle phishing email dataset (keep the `text` and `label`
   > columns) before training.

5. **Train the models**
   ```bash
   python train_models.py
   ```
   This cleans the data, extracts TF-IDF features, trains Logistic
   Regression / Naive Bayes / Random Forest, saves comparison charts to
   `static/images/`, and stores the best model as `model.pkl`.

6. **Run the web application**
   ```bash
   python app.py
   ```

7. Open your browser at **http://127.0.0.1:5000**

---

## Requirements

- Python 3.9+
- pip

All Python package requirements are listed in `requirements.txt`.

---

## Pages Overview

| Page              | Description                                             |
|-------------------|----------------------------------------------------------|
| Home              | Project introduction, features, tech stack              |
| About             | Detailed explanation of objective and working            |
| Email Detector    | Paste an email, get prediction + confidence + PDF report |
| Model Performance | Accuracy/Precision/Recall/F1, confusion matrix, chart     |

---

## Notes for Viva / Submission

- The bundled dataset (`dataset/generate_dataset.py`) is a synthetic but
  realistic dataset used so the project runs end-to-end without needing an
  internet connection. Swapping in a real Kaggle dataset is recommended for
  a stronger academic submission and is a two-line change (see step 4 above).
- Only TF-IDF is used for feature extraction (no embeddings/deep learning),
  keeping the project simple and easy to explain.
- The best model is chosen automatically based on F1 Score after training.

---

## License

This project is created for academic / educational purposes.
