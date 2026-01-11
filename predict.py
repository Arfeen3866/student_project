import joblib
import pandas as pd

# 1. Load the saved pipeline
model = joblib.load('student_model.pkl')

# 2. Create data for a NEW student
# (Change these numbers to see different predictions!)
new_student = pd.DataFrame({
    'gender': ['female'], 
    'study_hours': [9], 
    'attendance': [98]
})

# 3. Predict!
prediction = model.predict(new_student)
print(f"Predicted Math Score: {prediction[0]:.2f}")