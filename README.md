# 🩺 MedAssist Pro — Disease Prediction & Analytics

**Capstone Project 2 (CP2) | PGA 44.0 | By Krunal Jadhav**

A full end-to-end Machine Learning project that predicts diseases from symptoms using a tuned Random Forest classifier, complete with EDA visualizations, model evaluation, and a Flask web deployment.

---

## 📋 Problem Statement

Develop an intelligent medical symptom-checker that:
1. Takes patient symptoms as input
2. Predicts the most likely disease using an ML model
3. Provides confidence scores and health guidance

This addresses the real-world challenge of preliminary disease screening, especially in areas with limited healthcare access.

---

## 🗄️ Dataset

- **Source**: Synthetically generated dataset based on published medical symptom profiles
- **Size**: 2,180 raw samples → 1,301 after cleaning
- **Diseases**: 12 (Flu, Common Cold, COVID-19, Pneumonia, Dengue, Typhoid, Gastroenteritis, Migraine, Anemia, Hypertension, Diabetes, Malaria)
- **Features**: 15 binary symptoms + 2 engineered features = 17 total

---

## 🔬 Project Pipeline

### 1. Data Cleaning
- Injected 50 null values (mode imputation used to fill)
- Injected 20 duplicate rows (removed via `drop_duplicates()`)
- Final clean dataset: 1,301 samples, 0 nulls, 0 duplicates

### 2. EDA (Exploratory Data Analysis)
- Disease distribution bar chart
- Symptom frequency analysis
- Symptom-disease heatmap (occurrence rates)
- Symptom correlation matrix

### 3. Data Transformation
- Label encoding for target variable
- Feature engineering: `symptom_count` and `high_risk_score`
- 80/20 train-test split with stratification

### 4. Model Building
Three models compared:
| Model | Accuracy | F1 Score | CV Score |
|-------|----------|----------|----------|
| Decision Tree | 41.0% | 40.6% | 45.7% |
| Random Forest | 54.0% | 53.4% | 55.6% |
| Gradient Boosting | 60.2% | 60.0% | 60.0% |

### 5. Model Tuning (GridSearchCV)
- Parameter grid: n_estimators × max_depth × min_samples_split = 18 combinations
- 5-fold cross-validation
- Best Random Forest: **59.4% accuracy, 58.7% F1**

### 6. Deployment
- Flask web application with 4 pages:
  - **Disease Predictor**: symptom selector with ML prediction
  - **EDA Dashboard**: all visualizations
  - **Model Performance**: metrics, confusion matrix, feature importance, GridSearch
  - **AI Chat**: persistent multi-session health Q&A

---

## 🚀 Setup & Running

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train the model (generates charts + model files)
python generate_dataset_and_train.py

# 3. Run the app
python app.py

# 4. Open browser at http://localhost:5000
```

---

## 📁 Project Structure

```
MedAssistPro/
├── app.py                          # Flask application
├── generate_dataset_and_train.py   # ML pipeline (data → model)
├── requirements.txt
├── .env.example
├── data/
│   ├── raw_symptoms.csv            # Raw dataset
│   └── cleaned_symptoms.csv        # Cleaned dataset
├── model/
│   ├── rf_model.pkl                # Trained Random Forest
│   ├── label_encoder.pkl
│   ├── feature_names.json
│   ├── class_names.json
│   └── report_data.json            # Metrics & insights
├── static/images/                  # All EDA & model charts
└── templates/
    └── index.html                  # Full frontend
```

---

## 💡 Business Insights

1. **Pneumonia and Dengue** have the highest misclassification risk due to symptom overlap with Flu and Malaria
2. **Rash** is the single most predictive symptom (unique to Dengue)
3. **Gastroenteritis** achieves near-perfect classification due to unique vomiting+diarrhea signature
4. **Engineered features** (symptom_count, high_risk_score) improved accuracy by ~4%
5. **Random Forest outperforms Decision Tree** by 18 percentage points

---

## ⚕️ Disclaimer

This tool is for educational purposes only and is NOT a substitute for professional medical advice.

---

## 📚 Data Sources

- Symptom profiles based on: WHO Disease Fact Sheets, CDC Disease information
- Dataset: Synthetically generated for CP2 demonstration
- Reference: UCI Medical datasets, Kaggle symptom datasets (https://www.kaggle.com/datasets/itachi9604/disease-symptom-description-dataset)
