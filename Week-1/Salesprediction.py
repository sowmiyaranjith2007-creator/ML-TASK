import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
data = pd.read_csv("Sample - Superstore.csv",encoding = 'latin1')
print(data.head()) 

# 4.2 Remove Duplicate Records
data = data.drop_duplicates()
print("\nShape After Removing Duplicates:")
print(data.shape)

# 4.3 Remove Rows with Missing Values
data = data.dropna(subset=['Quantity', 'Discount', 'Sales'])

# 4.4 Convert Columns into Numeric Format
data['Quantity'] = pd.to_numeric(data['Quantity'], errors='coerce')
data['Discount'] = pd.to_numeric(data['Discount'], errors='coerce')
data['Sales'] = pd.to_numeric(data['Sales'], errors='coerce')

# Remove rows with invalid numeric values
data = data.dropna(subset=['Quantity', 'Discount', 'Sales'])

# 4.5 Remove Invalid Values
data = data[(data['Quantity'] > 0) & (data['Discount'] >= 0) & (data['Sales'] >= 0)]
print("\nDataset Shape After Cleaning:")
print(data.shape)
X = data[['Quantity', 'Discount']]
y = data['Sales']
X_train, X_test, y_train, y_test = train_test_split( X, y, test_size=0.2, random_state=42)

# STEP 7: CREATE LINEAR REGRESSION MODEL
model = LinearRegression()

# STEP 8: TRAIN THE MODEL
model.fit(X_train, y_train)
print("\nModel Training Completed!")

# STEP 9: DISPLAY MODEL PARAMETERS
print("\nIntercept:", model.intercept_)
print("Coefficients:", model.coef_)

# STEP 10: PREDICT SALES
y_pred = model.predict(X_test)
print("\nPredicted Sales:")
print(y_pred[:10])

# STEP 11: COMPARE ACTUAL AND PREDICTED VALUES
result = pd.DataFrame({ 'Actual Sales': y_test.values,'Predicted Sales': y_pred})
print("\nActual vs Predicted Sales:")
print(result.head(10))

# STEP 12: EVALUATE MODEL
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print("\nMODEL EVALUATION")
print("Mean Absolute Error:", mae)
print("R2 Score:", r2)

# STEP 13: VISUALIZE PREDICTIONS
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")
plt.show()

# STEP 14: PREDICT SALES FOR A NEW ORDER
new_order = pd.DataFrame({'Quantity': [5],'Discount': [0.10]})
predicted_sales = model.predict(new_order)
print("\nNew Order Details:")
print(new_order)

print("Predicted Sales:", predicted_sales[0])
