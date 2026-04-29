import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('drive/MyDrive/credit.csv')

print("--- Dataset Info ---")
df.info()

print("\n--- Missing Values ---")
print(df.isnull().sum())

display(df.head())

sns.set_theme(style="whitegrid")


display(df.describe())


numeric_cols = df.select_dtypes(include=[np.number]).columns
df[numeric_cols].hist(bins=15, figsize=(15, 10), layout=(len(numeric_cols)//3 + 1, 3))
plt.tight_layout()
plt.show()
plt.savefig('distributions.png')


plt.figure(figsize=(10, 8))
correlation_matrix = df[numeric_cols].corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Feature Correlation Heatmap')
plt.show()
plt.savefig('feature_correlation.png')


from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
df_processed = df.copy()
categorical_cols = df_processed.select_dtypes(include=['object', 'category']).columns

label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df_processed[col] = le.fit_transform(df_processed[col])
    label_encoders[col] = le
scaler = StandardScaler()
X = df_processed.drop('default payment next month', axis=1)
y = df_processed['default payment next month']

def evaluate_model(model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    metrics = {
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred, zero_division=0),
        'Recall': recall_score(y_test, y_pred, zero_division=0),
        'F1_Score': f1_score(y_test, y_pred, zero_division=0)
    }
    
    #confusion matrix
    conf_matrix = confusion_matrix(y_test, y_pred)
    
    return metrics, conf_matrix

test_sizes = [0.4, 0.3, 0.2]
random_seeds = [26, 79]
cv_folds = [3, 5, 10]

models = {
    'Random Forest': RandomForestClassifier(),
    'Logistic Regression': LogisticRegression(max_iter=1000)
}

print("--- Baseline Model Testing ---")

for seed in random_seeds:
    print(f"\n=== Testing with Random Seed: {seed} ===")
    
    for test_size in test_sizes:
        print(f"\n-- Train/Test Split: {int((1-test_size)*100)}/{int(test_size*100)} --")
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        for name, model in models.items():
            if hasattr(model, 'random_state'):
                model.set_params(random_state=seed)
                
            metrics, conf_matrix = evaluate_model(model, X_train_scaled, X_test_scaled, y_train, y_test)
            
            print(f"{name}: Accuracy={metrics['Accuracy']:.4f},  Precision={metrics['Precision']:.4f}, Recall={metrics['Recall']:.4f}, F1={metrics['F1_Score']:.4f}")

print("\n--- RF Cross-Validation Testing ---")
demo_model = RandomForestClassifier(random_state=26)

for k in cv_folds:
    cv_scores = cross_val_score(demo_model, X, y, cv=k, scoring='accuracy')
    print(f"Random Forest ({k}-Fold CV): Mean Accuracy = {cv_scores.mean():.4f}")

for k in cv_folds:
    cv_scores = cross_val_score(demo_model, X, y, cv=k, scoring='precision')
    print(f"Random Forest ({k}-Fold CV): Mean Precision = {cv_scores.mean():.4f}")

for k in cv_folds:
    cv_scores = cross_val_score(demo_model, X, y, cv=k, scoring='recall')
    print(f"Random Forest ({k}-Fold CV): Mean Recall = {cv_scores.mean():.4f}")

for k in cv_folds:
    cv_scores = cross_val_score(demo_model, X, y, cv=k, scoring='f1')
    print(f"Random Forest ({k}-Fold CV): Mean F1 = {cv_scores.mean():.4f}")

from sklearn.pipeline import Pipeline

print("\n--- LR Cross-Validation Testing ---")
scaler_cv = StandardScaler()
logistic_regression_model = LogisticRegression(max_iter=1000, random_state=26)

pipeline = Pipeline([
    ('scaler', scaler_cv),
    ('logistic_regression', logistic_regression_model)
])

for k in cv_folds:
    cv_scores = cross_val_score(pipeline, X, y, cv=k, scoring='accuracy')
    print(f"Logistic Regression ({k}-Fold CV): Mean Accuracy = {cv_scores.mean():.4f}")

for k in cv_folds:
    cv_scores = cross_val_score(pipeline, X, y, cv=k, scoring='precision')
    print(f"Logistic Regression ({k}-Fold CV): Mean Precision = {cv_scores.mean():.4f}")

for k in cv_folds:
    cv_scores = cross_val_score(pipeline, X, y, cv=k, scoring='recall')
    print(f"Logistic Regression ({k}-Fold CV): Mean Recall = {cv_scores.mean():.4f}")

for k in cv_folds:
    cv_scores = cross_val_score(pipeline, X, y, cv=k, scoring='f1')
    print(f"Logistic Regression ({k}-Fold CV): Mean F1 = {cv_scores.mean():.4f}")

from sklearn.model_selection import GridSearchCV
print("--- Hyperparameter Tuning: Logistic Regression ---")
param_grid_lr = {
    'C': [0.001, 0.01, 0.1, 1, 10],
    'solver': ['liblinear', 'lbfgs'],
    'class_weight': [None, 'balanced']
}
grid_search_lr = GridSearchCV(
    estimator=LogisticRegression(max_iter=1000, random_state=26), 
    param_grid=param_grid_lr, 
    cv=5, 
    scoring='f1',
)

grid_search_lr.fit(X_train_scaled, y_train)

print(f"Best Parameters Found: {grid_search_lr.best_params_}")

best_lr = grid_search_lr.best_estimator_
metrics_tuned, conf_matrix_tuned = evaluate_model(best_lr, X_train_scaled, X_test_scaled, y_train, y_test)

print(f"\nTuned Model Accuracy: {metrics_tuned['Accuracy']:.4f}")
print(f"Tuned Model Precision: {metrics_tuned['Precision']:.4f}")
print(f"Tuned Model Recall: {metrics_tuned['Recall']:.4f}")
print(f"Tuned Model F1 Score: {metrics_tuned['F1_Score']:.4f}")

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score, adjusted_mutual_info_score

print("--- Unsupervised Learning: K-Means Clustering ---")
kmeans = KMeans(n_clusters=2, random_state=26, n_init='auto')
kmeans_labels = kmeans.fit_predict(X_test_scaled)
sil_score = silhouette_score(X_test_scaled, kmeans_labels)
ari_score = adjusted_rand_score(y_test, kmeans_labels)
ami_score = adjusted_mutual_info_score(y_test, kmeans_labels)

print(f"Silhouette Score: {sil_score:.4f}")
print(f"Adjusted Rand Index (ARI): {ari_score:.4f}")
print(f"Adjusted Mutual Info (AMI): {ami_score:.4f}")

from sklearn.ensemble import GradientBoostingClassifier

print("\n--- Ensemble Learning ---")
gb_model = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, random_state=26)
metrics_gb, conf_matrix_gb = evaluate_model(gb_model, X_train_scaled, X_test_scaled, y_train, y_test)

print("1. Gradient Boosting Results:")
print(f"Accuracy: {metrics_gb['Accuracy']:.4f}, Precision: {metrics_gb['Precision']:.4f}, Recall: {metrics_gb['Recall']:.4f}, F1: {metrics_gb['F1_Score']:.4f}")