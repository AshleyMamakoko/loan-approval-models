# Scenario 1: Predicting Loan Approval
# Kaggle Dataset: Home Loan Approval (loan_sanction_train.csv)
# Binary Classification | Scikit-learn ML Models

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report,
                             roc_auc_score, roc_curve)

np.random.seed(42)

print("=" * 65)
print("SCENARIO 1: Predicting Loan Approval")
print("Binary Classification | Scikit-learn ML Models")
print("=" * 65)

# ─────────────────────────────────────────────────────
# 1. LOAD AND UNDERSTAND DATA
# ─────────────────────────────────────────────────────
print("\n[Step 1] Loading dataset...")
df = pd.read_csv('loan_sanction_train.csv')
print(f"  Dataset shape : {df.shape}")
print(f"  Columns       : {list(df.columns)}")
print(f"\n  First 5 rows:")
print(df.head().to_string())
print(f"\n  Data types:")
print(df.dtypes.to_string())
print(f"\n  Missing values:")
print(df.isnull().sum().to_string())
print(f"\n  Target distribution (Loan_Status):")
print(df['Loan_Status'].value_counts().to_string())
print(f"  Approval rate: {(df['Loan_Status']=='Y').mean()*100:.1f}%")

# ─────────────────────────────────────────────────────
# 2. EXPLORATORY DATA ANALYSIS
# ─────────────────────────────────────────────────────
print("\n[Step 2] Generating EDA visualisations...")

fig, axes = plt.subplots(2, 4, figsize=(18, 9))
axes = axes.flatten()
colors = ['steelblue', 'orangered']

# Loan Status
status_counts = df['Loan_Status'].value_counts()
axes[0].bar(['Approved (Y)', 'Rejected (N)'], status_counts.values,
            color=colors, edgecolor='white', width=0.5)
axes[0].set_title('Loan Status Distribution', fontweight='bold')
axes[0].set_ylabel('Count')
for i, v in enumerate(status_counts.values):
    axes[0].text(i, v + 3, str(v), ha='center', fontweight='bold')

# Gender
gender_status = df.groupby(['Gender', 'Loan_Status']).size().unstack(fill_value=0)
gender_status.plot(kind='bar', ax=axes[1], color=colors, edgecolor='white', rot=0)
axes[1].set_title('Gender vs Loan Status', fontweight='bold')
axes[1].set_xlabel('Gender'); axes[1].set_ylabel('Count')
axes[1].legend(['Rejected', 'Approved'])

# Married
married_status = df.groupby(['Married', 'Loan_Status']).size().unstack(fill_value=0)
married_status.plot(kind='bar', ax=axes[2], color=colors, edgecolor='white', rot=0)
axes[2].set_title('Married vs Loan Status', fontweight='bold')
axes[2].set_xlabel('Married'); axes[2].set_ylabel('Count')
axes[2].legend(['Rejected', 'Approved'])

# Education
edu_status = df.groupby(['Education', 'Loan_Status']).size().unstack(fill_value=0)
edu_status.plot(kind='bar', ax=axes[3], color=colors, edgecolor='white', rot=0)
axes[3].set_title('Education vs Loan Status', fontweight='bold')
axes[3].set_xlabel('Education'); axes[3].set_ylabel('Count')
axes[3].legend(['Rejected', 'Approved'])

# Credit History
credit_status = df.groupby(['Credit_History', 'Loan_Status']).size().unstack(fill_value=0)
credit_status.plot(kind='bar', ax=axes[4], color=colors, edgecolor='white', rot=0)
axes[4].set_title('Credit History vs Loan Status', fontweight='bold')
axes[4].set_xlabel('Credit History (1=Good)'); axes[4].set_ylabel('Count')
axes[4].legend(['Rejected', 'Approved'])

# Applicant Income
for status, color in zip(['Y', 'N'], colors):
    mask = df['Loan_Status'] == status
    axes[5].hist(df.loc[mask, 'ApplicantIncome'], bins=25, alpha=0.6,
                 color=color, label='Approved' if status == 'Y' else 'Rejected')
axes[5].set_title('Applicant Income Distribution', fontweight='bold')
axes[5].set_xlabel('Income'); axes[5].set_ylabel('Count'); axes[5].legend()

# Loan Amount
for status, color in zip(['Y', 'N'], colors):
    mask = df['Loan_Status'] == status
    axes[6].hist(df.loc[mask, 'LoanAmount'].dropna(), bins=25, alpha=0.6,
                 color=color, label='Approved' if status == 'Y' else 'Rejected')
axes[6].set_title('Loan Amount Distribution', fontweight='bold')
axes[6].set_xlabel('Loan Amount ($K)'); axes[6].set_ylabel('Count'); axes[6].legend()

# Property Area
area_status = df.groupby(['Property_Area', 'Loan_Status']).size().unstack(fill_value=0)
area_status.plot(kind='bar', ax=axes[7], color=colors, edgecolor='white', rot=0)
axes[7].set_title('Property Area vs Loan Status', fontweight='bold')
axes[7].set_xlabel('Property Area'); axes[7].set_ylabel('Count')
axes[7].legend(['Rejected', 'Approved'])

plt.suptitle('Exploratory Data Analysis — Home Loan Approval Dataset',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('eda_overview.png', dpi=150, bbox_inches='tight')
plt.show()
print("  Saved: eda_overview.png")

# ─────────────────────────────────────────────────────
# 3. PREPROCESSING
# ─────────────────────────────────────────────────────
print("\n[Step 3] Preprocessing data...")

df_clean = df.copy().drop(columns=['Loan_ID'])

# Impute missing values
df_clean['Gender'].fillna('Male', inplace=True)
df_clean['Married'].fillna('Yes', inplace=True)
df_clean['Dependents'].fillna('0', inplace=True)
df_clean['Self_Employed'].fillna('No', inplace=True)
df_clean['LoanAmount'].fillna(df_clean['LoanAmount'].median(), inplace=True)
df_clean['Loan_Amount_Term'].fillna(df_clean['Loan_Amount_Term'].mode()[0], inplace=True)
df_clean['Credit_History'].fillna(df_clean['Credit_History'].mode()[0], inplace=True)

print(f"  Missing values after imputation: {df_clean.isnull().sum().sum()}")

# Fix Dependents '3+' -> 3
df_clean['Dependents'] = df_clean['Dependents'].replace('3+', '3').astype(int)

# Feature engineering
df_clean['Total_Income']      = df_clean['ApplicantIncome'] + df_clean['CoapplicantIncome']
df_clean['Income_Loan_Ratio'] = df_clean['Total_Income'] / (df_clean['LoanAmount'] + 1)
df_clean['Log_LoanAmount']    = np.log1p(df_clean['LoanAmount'])
df_clean['Log_Total_Income']  = np.log1p(df_clean['Total_Income'])
print("  Engineered: Total_Income, Income_Loan_Ratio, Log_LoanAmount, Log_Total_Income")

# Encode categoricals
le = LabelEncoder()
for col in ['Gender', 'Married', 'Education', 'Self_Employed', 'Property_Area']:
    df_clean[col] = le.fit_transform(df_clean[col])

# Encode target
df_clean['Loan_Status'] = (df_clean['Loan_Status'] == 'Y').astype(int)

feature_cols = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed',
                'ApplicantIncome', 'CoapplicantIncome', 'LoanAmount',
                'Loan_Amount_Term', 'Credit_History', 'Property_Area',
                'Total_Income', 'Income_Loan_Ratio', 'Log_LoanAmount',
                'Log_Total_Income']

X = df_clean[feature_cols].values
y = df_clean['Loan_Status'].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)
print(f"  Training samples : {X_train.shape[0]}")
print(f"  Test samples     : {X_test.shape[0]}")
print(f"  Features         : {len(feature_cols)}")

# Correlation heatmap
fig, ax = plt.subplots(figsize=(12, 9))
corr_df = pd.DataFrame(X_scaled, columns=feature_cols)
corr_df['Loan_Status'] = y
corr = corr_df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
            center=0, ax=ax, annot_kws={'size': 7}, linewidths=0.5)
ax.set_title('Feature Correlation Matrix', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.show()
print("  Saved: correlation_heatmap.png")

# ─────────────────────────────────────────────────────
# 4. TRAIN ALL ML MODELS (PA0501, PA0502, PA0503)
# ─────────────────────────────────────────────────────
print("\n[Step 4] Training and evaluating ML models...")

def evaluate_model(name, model, X_tr, y_tr, X_te, y_te, X_all, y_all):
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    y_prob = model.predict_proba(X_te)[:, 1]

    acc  = accuracy_score(y_te, y_pred)
    prec = precision_score(y_te, y_pred, zero_division=0)
    rec  = recall_score(y_te, y_pred)
    f1   = f1_score(y_te, y_pred)
    auc  = roc_auc_score(y_te, y_prob)
    cv   = cross_val_score(model, X_all, y_all, cv=5, scoring='accuracy').mean()

    print(f"\n  {name}:")
    print(f"    Accuracy  : {acc:.4f}")
    print(f"    Precision : {prec:.4f}")
    print(f"    Recall    : {rec:.4f}")
    print(f"    F1 Score  : {f1:.4f}")
    print(f"    AUC-ROC   : {auc:.4f}")
    print(f"    5-Fold CV : {cv:.4f}")

    return {'name': name, 'model': model, 'y_pred': y_pred, 'y_prob': y_prob,
            'accuracy': acc, 'precision': prec, 'recall': rec,
            'f1': f1, 'auc': auc, 'cv': cv}

models_to_train = [
    ("Logistic Regression",  LogisticRegression(max_iter=1000, random_state=42)),
    ("Decision Tree",        DecisionTreeClassifier(max_depth=5, random_state=42)),
    ("Random Forest",        RandomForestClassifier(n_estimators=100, random_state=42)),
    ("Gradient Boosting",    GradientBoostingClassifier(n_estimators=100, random_state=42)),
]

results = []
for name, model in models_to_train:
    res = evaluate_model(name, model, X_train, y_train,
                         X_test, y_test, X_scaled, y)
    results.append(res)

# ─────────────────────────────────────────────────────
# 5. RETRAIN BEST MODEL WITH TUNED PARAMS (PA0504)
# ─────────────────────────────────────────────────────
print("\n[Step 5] Retraining Random Forest v2 (tuned hyperparameters)...")

rf_v2 = RandomForestClassifier(
    n_estimators=200,       # more trees — better generalisation
    max_depth=10,           # allow deeper trees
    min_samples_split=5,    # prevent overfitting
    min_samples_leaf=2,     # smoother decision boundaries
    max_features='sqrt',    # standard for classification
    class_weight='balanced',# handles class imbalance
    random_state=42
)
res_v2 = evaluate_model("Random Forest v2", rf_v2, X_train, y_train,
                         X_test, y_test, X_scaled, y)
results.append(res_v2)

# ─────────────────────────────────────────────────────
# 6. CONFUSION MATRICES (PA0504)
# ─────────────────────────────────────────────────────
print("\n[Step 6] Plotting confusion matrices (PA0504 — testing and debugging)...")

fig, axes = plt.subplots(1, 5, figsize=(22, 4))
for ax, res in zip(axes, results):
    cm = confusion_matrix(y_test, res['y_pred'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Rejected', 'Approved'],
                yticklabels=['Rejected', 'Approved'],
                linewidths=0.5)
    ax.set_title(f"{res['name']}\nAcc={res['accuracy']:.3f}  F1={res['f1']:.3f}",
                 fontweight='bold', fontsize=9)
    ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')

plt.suptitle('Confusion Matrices — All Models (PA0504)', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('confusion_matrices.png', dpi=150, bbox_inches='tight')
plt.show()
print("  Saved: confusion_matrices.png")

# ─────────────────────────────────────────────────────
# 7. ROC CURVES (PA0505)
# ─────────────────────────────────────────────────────
print("\n[Step 7] Plotting ROC curves (PA0505 — validation)...")

fig, ax = plt.subplots(figsize=(8, 7))
roc_colors = ['steelblue', 'seagreen', 'orangered', 'purple', 'goldenrod']
for res, color in zip(results, roc_colors):
    fpr, tpr, _ = roc_curve(y_test, res['y_prob'])
    ax.plot(fpr, tpr, color=color, linewidth=2,
            label=f"{res['name']}  (AUC={res['auc']:.3f})")
ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
ax.set_title('ROC Curves — All Models', fontweight='bold', fontsize=13)
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('roc_curves.png', dpi=150, bbox_inches='tight')
plt.show()
print("  Saved: roc_curves.png")

# ─────────────────────────────────────────────────────
# 8. MODEL COMPARISON CHART (PA0505)
# ─────────────────────────────────────────────────────
print("\n[Step 8] Plotting model comparison chart...")

metric_keys   = ['accuracy', 'precision', 'recall', 'f1', 'auc', 'cv']
metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'AUC-ROC', '5-Fold CV']
bar_colors    = ['steelblue', 'seagreen', 'orangered', 'purple', 'goldenrod']

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()
for ax, key, label in zip(axes, metric_keys, metric_labels):
    vals  = [r[key] for r in results]
    names = [r['name'].replace(' ', '\n') for r in results]
    bars  = ax.bar(names, vals, color=bar_colors, edgecolor='white', alpha=0.85)
    best_i = vals.index(max(vals))
    bars[best_i].set_edgecolor('gold'); bars[best_i].set_linewidth(3)
    ax.set_title(label, fontweight='bold')
    ax.set_ylim(0, 1.15)
    ax.set_xticklabels(names, fontsize=8)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01, f'{val:.3f}',
                ha='center', fontsize=8, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')

plt.suptitle('Model Performance Comparison — All Metrics (PA0505)',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('model_comparison.png', dpi=150, bbox_inches='tight')
plt.show()
print("  Saved: model_comparison.png")

# ─────────────────────────────────────────────────────
# 9. FEATURE IMPORTANCE (PA0505)
# ─────────────────────────────────────────────────────
print("\n[Step 9] Plotting feature importance...")

rf_model    = results[2]['model']  # Random Forest v1
importances = rf_model.feature_importances_
idx = np.argsort(importances)[::-1]

fig, ax = plt.subplots(figsize=(11, 6))
bar_list = ax.bar(range(len(feature_cols)), importances[idx],
                  color='steelblue', edgecolor='white', alpha=0.85)
bar_list[0].set_color('orangered')  # highlight most important
ax.set_xticks(range(len(feature_cols)))
ax.set_xticklabels([feature_cols[i] for i in idx],
                   rotation=45, ha='right', fontsize=9)
ax.set_title('Feature Importance — Random Forest', fontweight='bold', fontsize=13)
ax.set_ylabel('Importance Score')
ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150, bbox_inches='tight')
plt.show()
print("  Saved: feature_importance.png")

# ─────────────────────────────────────────────────────
# 10. CLASSIFICATION REPORTS (PA0505)
# ─────────────────────────────────────────────────────
print("\n[Step 10] Full classification reports (PA0505 — validation)...")
for res in results:
    print(f"\n  {'='*50}")
    print(f"  {res['name']}")
    print(f"  {'='*50}")
    print(classification_report(y_test, res['y_pred'],
                                target_names=['Rejected', 'Approved']))

# ─────────────────────────────────────────────────────
# 11. FINAL SUMMARY
# ─────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("RESULTS SUMMARY")
print("=" * 65)
print(f"  Dataset  : Home Loan Approval (loan_sanction_train.csv)")
print(f"  Samples  : {len(df)} total | Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")
print(f"  Features : {len(feature_cols)} (incl. 4 engineered features)")
print(f"\n  {'Model':<22} {'Acc':>7} {'Prec':>7} {'Rec':>7} {'F1':>7} {'AUC':>7} {'CV':>7}")
print("  " + "-" * 60)
for r in results:
    print(f"  {r['name']:<22} {r['accuracy']:>7.4f} {r['precision']:>7.4f} "
          f"{r['recall']:>7.4f} {r['f1']:>7.4f} {r['auc']:>7.4f} {r['cv']:>7.4f}")

best = max(results, key=lambda x: x['f1'])
print(f"\n  Best model (F1): {best['name']}  F1={best['f1']:.4f}")
print(f"\n  Output files: eda_overview.png | correlation_heatmap.png |")
print(f"    confusion_matrices.png | roc_curves.png |")
print(f"    model_comparison.png | feature_importance.png")
print("=" * 65)
print("Programme complete!")