import numpy as np 
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from sklearn.metrics import RocCurveDisplay ,roc_curve, auc
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder,StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix , accuracy_score

df = pd.read_csv('C:\\VisualCode\\actuarial-data-science\\data\\cleaned_insurance_dataset.csv')

data = df.copy()

#let's encode categorical variables
le = LabelEncoder()

for col in ['Gender','Region','Policy_Type']:
    data[col] = le.fit_transform(data[col])

#Independent variables
X = data.drop(['Lapsed','Policy_ID'],axis=1)
#target variable
y = data['Lapsed']

#split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#Feature Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

#Logistic Regression Model
model = LogisticRegression(random_state=42)
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test_scaled)

#improving model evaluation
model_opt1 = LogisticRegression(random_state=42, class_weight='balanced', max_iter=1000)
model_opt1.fit(X_train, y_train)
y_pred_opt1 = model_opt1.predict(X_test_scaled)

y_proba= model_opt1.predict_proba(X_test_scaled)[:, 1]
y_pred_thresh= (y_proba >= 0.40).astype(int)

# Evaluate the model
accuracy = accuracy_score(y_test, y_pred_thresh)
print(f"Model Accuracy: {accuracy:.2f}")

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_thresh))
print("Classification Report:")
print(classification_report(y_test, y_pred_thresh))

#get coefficients from the model
coefficients = model_opt1.coef_[0]
feature_names = X.columns

sort_idx = np.argsort(coefficients)

plt.figure(figsize=(10, 6))
plt.barh(feature_names[sort_idx], coefficients[sort_idx])
plt.title('Feature Coefficients from Logistic Regression Model')
plt.xlabel('Coefficient Value (Impact on Lapsed Probability)')
plt.ylabel('Features')
plt.tight_layout()
plt.savefig('C:\\VisualCode\\actuarial-data-science\\visuals\\feature_coefficients.png')
print("Feature Coefficients done and saved.")

#confusion matrix heatmap
cm = confusion_matrix(y_test, y_pred_thresh)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Not Lapsed', 'Lapsed'], yticklabels=['Not Lapsed', 'Lapsed'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
print("plotting confusion matrix heatmap...")
plt.title('Confusion Matrix Heatmap')
plt.savefig('C:\\VisualCode\\actuarial-data-science\\visuals\\confusion_matrix_heatmap.png')
print("Confusion Matrix Heatmap done and saved.")

#roc curve & auc score
y_proba = model_opt1.predict_proba(X_test_scaled)[:, 1]
fpr, tpr, thresholds = roc_curve(y_test, y_proba)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, color='blue', label=f'AUC = {roc_auc:.2f}')
plt.plot([0, 1], [0, 1], color='gray', linestyle='--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend(loc='lower right')
plt.savefig('C:\\VisualCode\\actuarial-data-science\\visuals\\roc_curve.png')
print("ROC Curve done and saved.")
plt.show()