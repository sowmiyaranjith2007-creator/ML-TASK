import pandas as pd

# Load dataset
data = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Display first 5 rows
print(data.head())
print("Dataset Shape:", data.shape)

print(data.info())
# Convert TotalCharges into numeric
data['TotalCharges'] = pd.to_numeric(
    data['TotalCharges'], errors='coerce'
)

# Remove duplicate rows
data = data.drop_duplicates()

# Remove missing values
data = data.dropna(
    subset=['tenure', 'MonthlyCharges', 'TotalCharges', 'Churn']
)

# Display cleaned dataset
print("Cleaned Dataset Shape:", data.shape)

print(data.isnull().sum())
# Select important features
features = [
    'tenure',
    'MonthlyCharges',
    'TotalCharges',
    'Contract',
    'InternetService',
    'PaymentMethod',
    'OnlineSecurity',
    'TechSupport',
    'PaperlessBilling'
]

# Input features
X = data[features].copy()

# Target variable
y = data['Churn'].map({'Yes': 1, 'No': 0})

# Display results
print("Input Features:")
print(X.head())

print("\nTarget Variable:")
print(y.head())

print("\nX Shape:", X.shape)
print("y Shape:", y.shape)
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# Identify numerical and categorical columns
numeric_features = X.select_dtypes(include=['int64', 'float64']).columns
categorical_features = X.select_dtypes(include=['object']).columns

# Preprocessing for numerical data
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Preprocessing for categorical data
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

# Combine preprocessing
preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer, numeric_features),
    ('cat', categorical_transformer, categorical_features)
])

print("Data preprocessing setup completed!")
# Apply preprocessing
X_processed = preprocessor.fit_transform(X)

# Display processed data
print("\nPreprocessing Applied Successfully!")

print("Processed Data Shape:", X_processed.shape)

print("\nFirst 5 Rows of Processed Data:")
print(X_processed[:5])
from sklearn.model_selection import train_test_split

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_processed,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Display the results
print("\nTraining and Testing Split Completed!")

print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)
from sklearn.linear_model import LogisticRegression

# Create Logistic Regression model
model = LogisticRegression(max_iter=1000)

# Train the model
model.fit(X_train, y_train)
print("\nModel Training Completed Successfully!")
y_pred = model.predict(X_test)
print("Predicted Values:")
print(y_pred[:20])
from sklearn.metrics import accuracy_score
accuracy = accuracy_score(y_test, y_pred)
print("Model Accuracy:", accuracy * 100, "%")
from sklearn.metrics import classification_report
print(classification_report(y_test, y_pred))
from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(cm)
import joblib
joblib.dump(model, "churn_model.pkl")
print("Model Saved Successfully!")
joblib.dump(preprocessor, "preprocessor.pkl")
print("Preprocessor Saved Successfully!")

# Load saved model
loaded_model = joblib.load("churn_model.pkl")

# Sample customer prediction
sample_customer = X_test[0:1]

prediction = loaded_model.predict(sample_customer)

if prediction[0] == 1:
    print("Customer is likely to Churn")
else:
    print("Customer is Not likely to Churn")

# Predict churn probability
probability = loaded_model.predict_proba(sample_customer)

churn_probability = probability[0][1] * 100

print("Customer Churn Probability:", round(churn_probability, 2), "%")

print("\n========== PROJECT SUMMARY ==========")

print("Project: Telco Customer Churn Prediction")
print("Algorithm: Logistic Regression")
print("Model Accuracy: ", round(accuracy * 100, 2), "%")
print("Customer Prediction:",
      "Churn" if prediction[0] == 1 else "Not Churn")
print("Churn Probability:",
      round(churn_probability, 2), "%")

print("=====================================")


