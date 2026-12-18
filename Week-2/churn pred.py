
# 1. Importing Required Libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# 2. Loading the Dataset

data = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')

print("Dataset Shape:", data.shape)
print(data.head())
print(data.info())


# 3. Data Cleaning

data['TotalCharges'] = pd.to_numeric(
    data['TotalCharges'], errors='coerce'
)

data = data.drop_duplicates()

data = data.dropna(
    subset=['tenure', 'MonthlyCharges', 'TotalCharges', 'Churn']
)

print("Shape after cleaning:", data.shape)


# 4. Feature Selection

features = [
    'tenure', 'MonthlyCharges', 'TotalCharges',
    'Contract', 'InternetService', 'PaymentMethod',
    'OnlineSecurity', 'TechSupport', 'PaperlessBilling'
]

X = data[features].copy()

y = data['Churn'].map({'Yes': 1, 'No': 0})

print("Input Features:")
print(X.head())

print("Target Variable:")
print(y.head())


# 5. One-Hot Encoding

X_encoded = pd.get_dummies(X, drop_first=True)

print("Encoded Features:")
print(X_encoded.head())
print("Encoded Shape:", X_encoded.shape)


# 6. Train-Test Splitting

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))


# 7. Feature Scaling

scaler = StandardScaler()

cols = ['tenure', 'MonthlyCharges', 'TotalCharges']

X_train[cols] = scaler.fit_transform(X_train[cols])
X_test[cols] = scaler.transform(X_test[cols])

print("Feature Scaling Completed Successfully")


# 8. Model Training

model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

model.fit(X_train, y_train)

print("Model Training Completed Successfully")
print("Intercept:", model.intercept_[0])
print("Coefficients:", model.coef_[0])


# 9. Predictions

y_pred = model.predict(X_test)

y_prob = model.predict_proba(X_test)[:, 1]

result = pd.DataFrame({
    'Actual Churn': y_test.values,
    'Predicted Churn': y_pred,
    'Churn Probability': np.round(y_prob, 3)
})

print("Prediction Results:")
print(result.head(10))


# 10. Model Evaluation

acc = accuracy_score(y_test, y_pred)

cm = confusion_matrix(y_test, y_pred)

print("Accuracy:", f'{acc:.2%}')

print("Confusion Matrix:")
print(cm)

print("Classification Report:")
print(classification_report(y_test, y_pred))


# 11. New Customer Prediction

new_cust = pd.DataFrame([{
    'tenure': 3,
    'MonthlyCharges': 85.0,
    'TotalCharges': 255.0,
    'Contract': 'Month-to-month',
    'InternetService': 'Fiber optic',
    'PaymentMethod': 'Electronic check',
    'OnlineSecurity': 'No',
    'TechSupport': 'No',
    'PaperlessBilling': 'Yes'
}])

new_enc = pd.get_dummies(new_cust).reindex(
    columns=X_encoded.columns,
    fill_value=0
)

new_enc[cols] = scaler.transform(new_enc[cols])

prediction = model.predict(new_enc)

probability = model.predict_proba(new_enc)[:, 1]

print("New Customer Prediction:")

if prediction[0] == 1:
    print("Customer may Churn")
else:
    print("Customer may Stay")

print("Churn Probability:", round(probability[0], 3))


# 12. Visualization - Confusion Matrix Heatmap

plt.figure(figsize=(7, 5))

plt.imshow(cm, interpolation='nearest', cmap='Blues')

plt.title('Confusion Matrix Heatmap')

plt.colorbar()

plt.xticks([0, 1], ['Predicted Stay', 'Predicted Churn'])

plt.yticks([0, 1], ['Actual Stay', 'Actual Churn'])

for i in range(2):
    for j in range(2):
        plt.text(
            j, i, cm[i, j],
            ha='center',
            va='center',
            fontsize=14
        )

plt.xlabel('Predicted Label')
plt.ylabel('Actual Label')

plt.tight_layout()
plt.show()
