import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix,
)

sns.set_style("whitegrid")
RANDOM_STATE = 13


CSV_FILE = "100-perclass.csv"

df = pd.read_csv(CSV_FILE)
df = df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

df['Street'] = df['Street'].fillna('')
df['Postcode'] = df['Postcode'].fillna('').astype(str)


df = df.drop(columns=["City", "State"], axis=1)
print(df.head())

X = df[['Street', 'Postcode']]
y = df['Country']


print(df.head())
print()
print(df.info())

plt.figure(figsize=(6,4))
sns.countplot(x=y)
plt.title("Country Distribution")
plt.show()

df['street_len'] = df['Street'].str.len()
df['postcode_len'] = df['Postcode'].str.len()

plt.figure(figsize=(8,4))
sns.boxplot(x='Country', y='postcode_len', data=df)
plt.title("Postcode Length by Country")
plt.show()

df['non_ascii_ratio'] = df['Street'].apply(
    lambda x: sum(ord(c) > 127 for c in x) / max(len(x), 1)
)

plt.figure(figsize=(8,4))
sns.boxplot(x='Country', y='non_ascii_ratio', data=df)
plt.title("Non-ASCII Character Ratio by Country")
plt.show()


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)


preprocessor = ColumnTransformer(
    transformers=[
        ('addr',
         TfidfVectorizer(
             analyzer='word',
             ngram_range=(1, 3),
             min_df=2,
             max_df=0.9,
             sublinear_tf=True
         ),
         'Street'),
        ('zip',
         TfidfVectorizer(
             analyzer='char',
             ngram_range=(2, 5),
             min_df=2
         ),
         'Postcode')
    ]
)


C_VALUES = [0.01, 0.1, 1, 10, 100]

results = []

for C in C_VALUES:
    models = {
        "LinearSVM": LinearSVC(C=C, class_weight='balanced'),
        "LogReg": LogisticRegression(C=C, max_iter=2000, class_weight='balanced')
    }

    for name, clf in models.items():
        pipe = Pipeline([
            ('prep', preprocessor),
            ('clf', clf)
        ])

        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        results.append({
            "Model": name,
            "C": C,
            "Accuracy": accuracy_score(y_test, y_pred),
            "F1_weighted": f1_score(y_test, y_pred, average='weighted'),
            "F1_macro": f1_score(y_test, y_pred, average='macro'),
            "Precision": precision_score(y_test, y_pred, average='weighted', zero_division=0),
            "Recall": recall_score(y_test, y_pred, average='weighted', zero_division=0),
            "Pipeline": pipe
        })

results_df = pd.DataFrame(results)

sns.set_style("whitegrid")
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

for i, name in enumerate(['LinearSVM', 'LogReg']):
    model_data = results_df[results_df['Model'] == name].sort_values('C')
    
    axes[i].plot(model_data['C'], model_data['Accuracy'], marker='o', label='Accuracy', linewidth=2)
    axes[i].plot(model_data['C'], model_data['F1_weighted'], marker='s', label='F1-Score (Weighted)', linestyle='--')
    
    axes[i].set_xscale('log')
    axes[i].set_title(f'{name} Performance Evolution', fontsize=14)
    axes[i].set_xlabel('C Parameter')
    axes[i].set_ylabel('Score')
    axes[i].set_ylim(0, 1.05)
    axes[i].legend()

plt.tight_layout()
plt.show()

plt.figure(figsize=(10,5))
sns.lineplot(
    data=results_df,
    x='C', y='F1_macro',
    hue='Model', marker='o'
)
plt.xscale('log')
plt.title("Macro F1 vs Regularization (C)")
plt.show()


best_row = results_df.sort_values('F1_macro', ascending=False).iloc[0]
best_pipe = best_row['Pipeline']

print()
print("BEST MODEL")
print(best_row[['Model', 'C', 'Accuracy', 'F1_macro']])


y_pred = best_pipe.predict(X_test)

print()
print("\nCLASSIFICATION REPORT")
print(classification_report(y_test, y_pred))

labels = sorted(y.unique())
cm = confusion_matrix(y_test, y_pred, labels=labels, normalize='true')

plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, cmap='Blues',
            xticklabels=labels, yticklabels=labels, fmt=".2f")
plt.title("Normalized Confusion Matrix")
plt.show()

cv_scores = cross_val_score(best_pipe, X, y, cv=5, scoring='f1_macro')
print(f"CV Macro F1: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

features = {
    "Street": ['Street'],
    "Postcode Only": ['Postcode']
}

for name, cols in features.items():
    prep = ColumnTransformer([
        ('tfidf', TfidfVectorizer(min_df=2, ngram_range=(1,3)), cols[0])
    ])
    pipe = Pipeline([
        ('prep', prep),
        ('clf', LinearSVC(class_weight='balanced'))
    ])
    pipe.fit(X_train[cols], y_train)
    pred = pipe.predict(X_test[cols])
    print(f"{name} Macro F1:",
          f1_score(y_test, pred, average='macro'))


X_test_no_city = X_test.copy()
X_test_no_city['Street'] = X_test_no_city['Street'].str.split().str[:2].str.join(' ')

noise_pred = best_pipe.predict(X_test_no_city)
print("Noise Robustness Macro F1:",
      f1_score(y_test, noise_pred, average='macro'))

clf = best_pipe.named_steps['clf']
prep = best_pipe.named_steps['prep']
features = prep.get_feature_names_out()

if hasattr(clf, 'coef_'):
    for i, country in enumerate(clf.classes_):
        top_idx = np.argsort(clf.coef_[i])[-5:]
        top_feats = [features[j].split('__')[-1] for j in top_idx]
        print(f"{country}: {top_feats}")
