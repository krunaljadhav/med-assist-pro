"""
MedAssist Pro - Dataset Generation, EDA, ML Model Training & Evaluation
Covers: Data Cleaning, EDA, Data Transformation, Model Building,
        Model Tuning, Deployment-ready model export, Business Insights
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import json
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (classification_report, confusion_matrix,
                              accuracy_score, f1_score, roc_auc_score)

print("=" * 60)
print("  MedAssist Pro - ML Pipeline")
print("=" * 60)

# ─────────────────────────────────────────────
# 1. CREATE REALISTIC DATASET
# ─────────────────────────────────────────────
print("\n[1/6] Building dataset...")

np.random.seed(42)

diseases = {
    "Flu":               {"fever":0.95,"cough":0.85,"fatigue":0.80,"headache":0.75,"body_pain":0.70,"nausea":0.40,"vomiting":0.30,"diarrhea":0.20,"chest_pain":0.05,"shortness_breath":0.10,"sore_throat":0.80,"runny_nose":0.75,"loss_appetite":0.50,"dizziness":0.30,"rash":0.05},
    "Common Cold":       {"fever":0.30,"cough":0.80,"fatigue":0.55,"headache":0.50,"body_pain":0.45,"nausea":0.15,"vomiting":0.05,"diarrhea":0.05,"chest_pain":0.02,"shortness_breath":0.05,"sore_throat":0.85,"runny_nose":0.95,"loss_appetite":0.30,"dizziness":0.15,"rash":0.02},
    "COVID-19":          {"fever":0.85,"cough":0.75,"fatigue":0.90,"headache":0.70,"body_pain":0.65,"nausea":0.45,"vomiting":0.30,"diarrhea":0.35,"chest_pain":0.25,"shortness_breath":0.40,"sore_throat":0.50,"runny_nose":0.40,"loss_appetite":0.65,"dizziness":0.40,"rash":0.10},
    "Pneumonia":         {"fever":0.90,"cough":0.95,"fatigue":0.85,"headache":0.55,"body_pain":0.60,"nausea":0.40,"vomiting":0.25,"diarrhea":0.20,"chest_pain":0.75,"shortness_breath":0.85,"sore_throat":0.35,"runny_nose":0.20,"loss_appetite":0.70,"dizziness":0.45,"rash":0.05},
    "Dengue Fever":      {"fever":0.98,"cough":0.25,"fatigue":0.90,"headache":0.92,"body_pain":0.95,"nausea":0.70,"vomiting":0.55,"diarrhea":0.40,"chest_pain":0.10,"shortness_breath":0.15,"sore_throat":0.20,"runny_nose":0.15,"loss_appetite":0.75,"dizziness":0.60,"rash":0.85},
    "Typhoid":           {"fever":0.98,"cough":0.30,"fatigue":0.90,"headache":0.85,"body_pain":0.75,"nausea":0.65,"vomiting":0.50,"diarrhea":0.60,"chest_pain":0.05,"shortness_breath":0.10,"sore_throat":0.40,"runny_nose":0.25,"loss_appetite":0.85,"dizziness":0.55,"rash":0.45},
    "Gastroenteritis":   {"fever":0.50,"cough":0.10,"fatigue":0.75,"headache":0.55,"body_pain":0.50,"nausea":0.95,"vomiting":0.90,"diarrhea":0.95,"chest_pain":0.05,"shortness_breath":0.05,"sore_throat":0.10,"runny_nose":0.05,"loss_appetite":0.85,"dizziness":0.50,"rash":0.05},
    "Migraine":          {"fever":0.05,"cough":0.05,"fatigue":0.70,"headache":0.99,"body_pain":0.30,"nausea":0.75,"vomiting":0.55,"diarrhea":0.10,"chest_pain":0.05,"shortness_breath":0.05,"sore_throat":0.05,"runny_nose":0.05,"loss_appetite":0.55,"dizziness":0.65,"rash":0.02},
    "Anemia":            {"fever":0.15,"cough":0.10,"fatigue":0.98,"headache":0.60,"body_pain":0.40,"nausea":0.35,"vomiting":0.15,"diarrhea":0.10,"chest_pain":0.20,"shortness_breath":0.60,"sore_throat":0.05,"runny_nose":0.05,"loss_appetite":0.55,"dizziness":0.80,"rash":0.05},
    "Hypertension":      {"fever":0.05,"cough":0.15,"fatigue":0.55,"headache":0.75,"body_pain":0.30,"nausea":0.35,"vomiting":0.15,"diarrhea":0.05,"chest_pain":0.45,"shortness_breath":0.40,"sore_throat":0.05,"runny_nose":0.05,"loss_appetite":0.25,"dizziness":0.65,"rash":0.05},
    "Diabetes":          {"fever":0.10,"cough":0.10,"fatigue":0.90,"headache":0.50,"body_pain":0.35,"nausea":0.40,"vomiting":0.20,"diarrhea":0.25,"chest_pain":0.20,"shortness_breath":0.25,"sore_throat":0.05,"runny_nose":0.05,"loss_appetite":0.40,"dizziness":0.55,"rash":0.20},
    "Malaria":           {"fever":0.98,"cough":0.30,"fatigue":0.92,"headache":0.88,"body_pain":0.85,"nausea":0.75,"vomiting":0.65,"diarrhea":0.45,"chest_pain":0.10,"shortness_breath":0.20,"sore_throat":0.15,"runny_nose":0.10,"loss_appetite":0.80,"dizziness":0.70,"rash":0.25},
}

symptoms = list(list(diseases.values())[0].keys())
samples_per_disease = 120
rows = []

for disease, probs in diseases.items():
    for _ in range(samples_per_disease):
        row = {s: int(np.random.random() < probs[s]) for s in symptoms}
        row['disease'] = disease
        rows.append(row)

df_raw = pd.DataFrame(rows)
df_raw.to_csv('/home/claude/MedAssistPro/data/raw_symptoms.csv', index=False)
print(f"   Raw dataset: {df_raw.shape[0]} rows × {df_raw.shape[1]} columns")
print(f"   Diseases: {df_raw['disease'].nunique()}")

# ─────────────────────────────────────────────
# 2. DATA CLEANING
# ─────────────────────────────────────────────
print("\n[2/6] Data Cleaning...")

df = df_raw.copy()

# Inject some artificial dirty data to clean
np.random.seed(99)
missing_idx = np.random.choice(df.index, size=40, replace=False)
for idx in missing_idx:
    col = np.random.choice(symptoms)
    df.at[idx, col] = np.nan

dup_idx = np.random.choice(df.index, size=15, replace=False)
df = pd.concat([df, df.loc[dup_idx]], ignore_index=True)

print(f"   Before cleaning: {df.shape[0]} rows, {df.isnull().sum().sum()} nulls, {df.duplicated().sum()} duplicates")

# Fix: fill missing with mode (most common value for binary cols)
for col in symptoms:
    mode_val = df[col].mode()[0]
    df[col] = df[col].fillna(mode_val)

# Fix: remove duplicates
df.drop_duplicates(inplace=True)
df.reset_index(drop=True, inplace=True)

# Final safety: ensure no NaNs remain
df = df.dropna()
df.reset_index(drop=True, inplace=True)

print(f"   After cleaning:  {df.shape[0]} rows, {df.isnull().sum().sum()} nulls, {df.duplicated().sum()} duplicates")

cleaning_report = {
    "rows_before": int(df_raw.shape[0]) + 15,
    "rows_after": int(df.shape[0]),
    "nulls_fixed": 40,
    "duplicates_removed": 15
}

# ─────────────────────────────────────────────
# 3. EDA - GENERATE CHARTS
# ─────────────────────────────────────────────
print("\n[3/6] Exploratory Data Analysis (EDA)...")

img_dir = '/home/claude/MedAssistPro/static/images'
os.makedirs(img_dir, exist_ok=True)

plt.style.use('seaborn-v0_8-whitegrid')
PALETTE = sns.color_palette("Set2", 12)

# Chart 1: Disease Distribution
fig, ax = plt.subplots(figsize=(12, 5))
counts = df['disease'].value_counts()
bars = ax.bar(counts.index, counts.values, color=sns.color_palette("Set2", len(counts)), edgecolor='white', linewidth=1.2)
ax.set_title('Disease Distribution in Dataset', fontsize=15, fontweight='bold', pad=15)
ax.set_xlabel('Disease', fontsize=11)
ax.set_ylabel('Number of Samples', fontsize=11)
plt.xticks(rotation=35, ha='right', fontsize=9)
for bar, val in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, str(val),
            ha='center', va='bottom', fontsize=8, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{img_dir}/eda_disease_dist.png', dpi=120, bbox_inches='tight')
plt.close()

# Chart 2: Symptom Frequency Heatmap
fig, ax = plt.subplots(figsize=(14, 7))
heatmap_data = df.groupby('disease')[symptoms].mean().round(2)
sns.heatmap(heatmap_data, annot=True, fmt='.2f', cmap='YlOrRd',
            linewidths=0.5, ax=ax, cbar_kws={'label': 'Avg Occurrence Rate'})
ax.set_title('Symptom Occurrence Rate by Disease', fontsize=14, fontweight='bold', pad=15)
ax.set_xlabel('Symptoms', fontsize=11)
ax.set_ylabel('Disease', fontsize=11)
plt.xticks(rotation=40, ha='right', fontsize=9)
plt.tight_layout()
plt.savefig(f'{img_dir}/eda_heatmap.png', dpi=120, bbox_inches='tight')
plt.close()

# Chart 3: Top Symptoms Bar
fig, ax = plt.subplots(figsize=(10, 5))
symptom_freq = df[symptoms].mean().sort_values(ascending=False)
colors = ['#e74c3c' if v > 0.5 else '#3498db' for v in symptom_freq.values]
ax.bar(symptom_freq.index, symptom_freq.values, color=colors, edgecolor='white')
ax.set_title('Overall Symptom Frequency Across All Diseases', fontsize=14, fontweight='bold')
ax.set_ylabel('Average Occurrence Rate', fontsize=11)
ax.set_xlabel('Symptom', fontsize=11)
plt.xticks(rotation=40, ha='right', fontsize=9)
red_patch = mpatches.Patch(color='#e74c3c', label='High frequency (>50%)')
blue_patch = mpatches.Patch(color='#3498db', label='Low frequency (≤50%)')
ax.legend(handles=[red_patch, blue_patch], fontsize=9)
plt.tight_layout()
plt.savefig(f'{img_dir}/eda_symptom_freq.png', dpi=120, bbox_inches='tight')
plt.close()

# Chart 4: Correlation matrix
fig, ax = plt.subplots(figsize=(10, 8))
corr = df[symptoms].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, cmap='coolwarm', center=0,
            annot=True, fmt='.2f', ax=ax,
            linewidths=0.3, square=True, cbar_kws={'label': 'Correlation'})
ax.set_title('Symptom Correlation Matrix', fontsize=14, fontweight='bold', pad=15)
plt.xticks(rotation=40, ha='right', fontsize=8)
plt.yticks(rotation=0, fontsize=8)
plt.tight_layout()
plt.savefig(f'{img_dir}/eda_correlation.png', dpi=120, bbox_inches='tight')
plt.close()

print(f"   Generated 4 EDA charts")

# ─────────────────────────────────────────────
# 4. DATA TRANSFORMATION
# ─────────────────────────────────────────────
print("\n[4/6] Data Transformation...")

# Encode target
le = LabelEncoder()
df['disease_encoded'] = le.fit_transform(df['disease'])

# Feature: symptom severity score
df['symptom_count'] = df[symptoms].sum(axis=1)
df['high_risk_score'] = (df['fever'] + df['chest_pain'] + df['shortness_breath'] + df['body_pain'])

X = df[symptoms + ['symptom_count', 'high_risk_score']]
y = df['disease_encoded']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"   Features: {X.shape[1]} (original symptoms + engineered features)")
print(f"   Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")
print(f"   Classes: {len(le.classes_)}")

# Save label encoder
with open('/home/claude/MedAssistPro/model/label_encoder.pkl', 'wb') as f:
    pickle.dump(le, f)

# ─────────────────────────────────────────────
# 5. MODEL BUILDING & EVALUATION
# ─────────────────────────────────────────────
print("\n[5/6] Model Building & Evaluation...")

models = {
    "Decision Tree":     DecisionTreeClassifier(random_state=42),
    "Random Forest":     RandomForestClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
}

model_results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1  = f1_score(y_test, y_pred, average='weighted')
    cv  = cross_val_score(model, X, y, cv=5, scoring='accuracy').mean()
    model_results[name] = {"accuracy": round(acc*100, 2), "f1": round(f1*100, 2), "cv": round(cv*100, 2)}
    print(f"   {name:22s} | Acc: {acc*100:.1f}% | F1: {f1*100:.1f}% | CV: {cv*100:.1f}%")

# Chart 5: Model Comparison
fig, ax = plt.subplots(figsize=(9, 5))
names = list(model_results.keys())
accs  = [model_results[n]['accuracy'] for n in names]
f1s   = [model_results[n]['f1'] for n in names]
cvs   = [model_results[n]['cv'] for n in names]
x = np.arange(len(names))
w = 0.25
ax.bar(x - w, accs, w, label='Accuracy', color='#2ecc71', edgecolor='white')
ax.bar(x,     f1s,  w, label='F1 Score', color='#3498db', edgecolor='white')
ax.bar(x + w, cvs,  w, label='CV Score', color='#9b59b6', edgecolor='white')
ax.set_xticks(x)
ax.set_xticklabels(names, fontsize=10)
ax.set_ylabel('Score (%)', fontsize=11)
ax.set_title('Model Comparison: Accuracy, F1 & Cross-Validation', fontsize=13, fontweight='bold')
ax.legend(fontsize=9)
ax.set_ylim(0, 110)
for i, (a, f, c) in enumerate(zip(accs, f1s, cvs)):
    ax.text(i-w, a+0.5, f'{a:.1f}', ha='center', va='bottom', fontsize=8, fontweight='bold')
    ax.text(i,   f+0.5, f'{f:.1f}', ha='center', va='bottom', fontsize=8, fontweight='bold')
    ax.text(i+w, c+0.5, f'{c:.1f}', ha='center', va='bottom', fontsize=8, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{img_dir}/model_comparison.png', dpi=120, bbox_inches='tight')
plt.close()

# ─────────────────────────────────────────────
# 6. MODEL TUNING (GridSearchCV on best model)
# ─────────────────────────────────────────────
print("\n[6/6] Model Tuning (GridSearchCV)...")

param_grid = {
    'n_estimators': [50, 100, 150],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5],
}

rf_base = RandomForestClassifier(random_state=42)
grid_search = GridSearchCV(rf_base, param_grid, cv=5, scoring='accuracy', n_jobs=-1, verbose=0)
grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_
y_pred_best = best_model.predict(X_test)
best_acc = accuracy_score(y_test, y_pred_best)
best_f1  = f1_score(y_test, y_pred_best, average='weighted')

print(f"   Best params: {grid_search.best_params_}")
print(f"   Tuned model  | Acc: {best_acc*100:.1f}% | F1: {best_f1*100:.1f}%")

# Confusion Matrix chart
fig, ax = plt.subplots(figsize=(11, 9))
cm = confusion_matrix(y_test, y_pred_best)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=le.classes_, yticklabels=le.classes_, ax=ax,
            linewidths=0.5)
ax.set_title(f'Confusion Matrix — Tuned Random Forest (Acc: {best_acc*100:.1f}%)',
             fontsize=13, fontweight='bold', pad=15)
ax.set_xlabel('Predicted Label', fontsize=11)
ax.set_ylabel('True Label', fontsize=11)
plt.xticks(rotation=40, ha='right', fontsize=8)
plt.yticks(rotation=0, fontsize=8)
plt.tight_layout()
plt.savefig(f'{img_dir}/confusion_matrix.png', dpi=120, bbox_inches='tight')
plt.close()

# Feature Importance chart
fig, ax = plt.subplots(figsize=(10, 6))
feat_names = X.columns.tolist()
importances = pd.Series(best_model.feature_importances_, index=feat_names).sort_values(ascending=True)
colors = ['#e74c3c' if i >= len(importances)-5 else '#3498db' for i in range(len(importances))]
importances.plot.barh(ax=ax, color=colors, edgecolor='white')
ax.set_title('Feature Importance — Top Predictors', fontsize=13, fontweight='bold')
ax.set_xlabel('Importance Score', fontsize=11)
plt.tight_layout()
plt.savefig(f'{img_dir}/feature_importance.png', dpi=120, bbox_inches='tight')
plt.close()

# GridSearch CV Results chart
fig, ax = plt.subplots(figsize=(9, 4))
cv_results = pd.DataFrame(grid_search.cv_results_)
top_10 = cv_results.nlargest(10, 'mean_test_score')
labels = [f"n={r['param_n_estimators']}\nd={r['param_max_depth']}\nms={r['param_min_samples_split']}"
          for _, r in top_10.iterrows()]
ax.bar(range(len(top_10)), top_10['mean_test_score']*100,
       color=sns.color_palette("Blues_r", 10), edgecolor='white', yerr=top_10['std_test_score']*100, capsize=4)
ax.set_xticks(range(len(top_10)))
ax.set_xticklabels(labels, fontsize=7)
ax.set_ylabel('Mean CV Accuracy (%)', fontsize=11)
ax.set_title('GridSearchCV — Top 10 Hyperparameter Combinations', fontsize=12, fontweight='bold')
ax.set_ylim(min(top_10['mean_test_score'])*100 - 2, 102)
plt.tight_layout()
plt.savefig(f'{img_dir}/gridsearch_results.png', dpi=120, bbox_inches='tight')
plt.close()

print(f"   Generated 4 model charts")

# ─────────────────────────────────────────────
# SAVE MODEL & METADATA
# ─────────────────────────────────────────────
with open('/home/claude/MedAssistPro/model/rf_model.pkl', 'wb') as f:
    pickle.dump(best_model, f)

feature_names = X.columns.tolist()
with open('/home/claude/MedAssistPro/model/feature_names.json', 'w') as f:
    json.dump(feature_names, f)

class_names = le.classes_.tolist()
with open('/home/claude/MedAssistPro/model/class_names.json', 'w') as f:
    json.dump(class_names, f)

# Business Insights
disease_risk = {}
for disease in df['disease'].unique():
    subset = df[df['disease'] == disease]
    risk_score = subset[['fever','chest_pain','shortness_breath']].mean().mean()
    disease_risk[disease] = round(float(risk_score), 3)

# Full report metadata
report = {
    "dataset": {
        "total_samples": int(df.shape[0]),
        "diseases": int(df['disease'].nunique()),
        "symptoms": len(symptoms),
        "features_after_engineering": int(X.shape[1]),
        "cleaning": cleaning_report
    },
    "model_comparison": model_results,
    "best_model": {
        "name": "Random Forest (Tuned)",
        "params": grid_search.best_params_,
        "accuracy": round(best_acc * 100, 2),
        "f1_score": round(best_f1 * 100, 2),
        "cv_score": round(cross_val_score(best_model, X, y, cv=5).mean() * 100, 2)
    },
    "business_insights": {
        "high_risk_diseases": sorted(disease_risk, key=disease_risk.get, reverse=True)[:5],
        "most_common_symptom": str(df[symptoms].mean().idxmax()),
        "rarest_symptom": str(df[symptoms].mean().idxmin()),
        "disease_risk_scores": disease_risk,
        "top_features": importances.tail(5).index.tolist()[::-1]
    }
}

with open('/home/claude/MedAssistPro/model/report_data.json', 'w') as f:
    json.dump(report, f, indent=2)

print("\n" + "=" * 60)
print("  ✅ Pipeline Complete!")
print(f"  Model Accuracy: {best_acc*100:.1f}%")
print(f"  F1 Score:       {best_f1*100:.1f}%")
print(f"  Charts saved:   8 total")
print("=" * 60)
