import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

# 1. CREATE DATA
data = {
    'gender': ['female', 'male', 'female', 'male']*50,
    'study_hours': [5, 2, 7, 3]*50,
    'attendance': [90, 60, 95, 70]*50,
    'math_score': [72, 45, 90, 55]*50
}
df = pd.DataFrame(data)

# 2. SETUP THE PIPELINE
X = df.drop('math_score', axis=1)
y = df['math_score']

# Preprocessing: Scale numbers and Encode text (gender)
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), ['study_hours', 'attendance']),
        ('cat', OneHotEncoder(), ['gender'])
    ])

# Combine Preprocessing + Model into one Pipeline
model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor())
])

# 3. TRAIN AND EVALUATE
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
model_pipeline.fit(X_train, y_train)
print(f"Model Trained! Accuracy: {r2_score(y_test, model_pipeline.predict(X_test)):.2f}")

# 4. SAVE RESULTS
joblib.dump(model_pipeline, 'student_model.pkl') # Save the "Brain"
plt.scatter(y_test, model_pipeline.predict(X_test)) # Create chart
plt.savefig('result_chart.png') # Save chart
print("Files saved: student_model.pkl and result_chart.png")