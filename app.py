import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# ---------------------------
# Sample Dataset
# ---------------------------

data = pd.DataFrame({
    "StudyHours": [1,2,3,4,5,6,7,8,9,10,2,4,6,8,10],
    "Attendance": [50,55,60,65,70,75,80,85,90,95,60,70,80,90,100],
    "PreviousMarks": [40,45,50,55,60,65,70,75,80,85,50,60,70,80,90],
    "FinalMarks": [42,48,55,60,66,72,78,84,90,95,52,63,75,87,98]
})

# ---------------------------
# Train Model
# ---------------------------

X = data[["StudyHours", "Attendance", "PreviousMarks"]]
y = data["FinalMarks"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
accuracy = r2_score(y_test, y_pred)

# ---------------------------
# Streamlit UI
# ---------------------------

st.set_page_config(page_title="Student Performance Analyzer")

st.title("📚 Student Performance Analyzer")

st.write("Predict student marks using AI & Machine Learning")

# ---------------------------
# Inputs
# ---------------------------

name = st.text_input("Student Name")

hours = st.slider(
    "Study Hours Per Day",
    0,
    12,
    5
)

attendance = st.slider(
    "Attendance Percentage",
    0,
    100,
    80
)

previous_marks = st.slider(
    "Previous Exam Marks",
    0,
    100,
    70
)

# ---------------------------
# Prediction
# ---------------------------

if st.button("Predict Performance"):

    input_data = np.array([
        [hours, attendance, previous_marks]
    ])

    prediction = model.predict(input_data)[0]

    st.success(
        f"Predicted Marks: {prediction:.2f}"
    )

    # Grade

    if prediction >= 90:
        grade = "A+"
    elif prediction >= 80:
        grade = "A"
    elif prediction >= 70:
        grade = "B"
    elif prediction >= 60:
        grade = "C"
    else:
        grade = "D"

    st.subheader(f"Grade: {grade}")

    # Performance

    if prediction >= 85:
        performance = "Excellent"
    elif prediction >= 70:
        performance = "Good"
    elif prediction >= 50:
        performance = "Average"
    else:
        performance = "Needs Improvement"

    st.subheader(
        f"Performance Level: {performance}"
    )

    # Progress Bar

    progress_value = min(int(prediction), 100)
    st.progress(progress_value)

    # Motivation

    if prediction >= 80:
        st.success(
            "🎉 Excellent work! Keep it up!"
        )
    elif prediction >= 60:
        st.warning(
            "👍 Good job! Study a little more."
        )
    else:
        st.error(
            "📖 You need more practice."
        )

    # Report

    report = f"""
Student Performance Report

Student Name: {name}

Study Hours: {hours}

Attendance: {attendance}%

Previous Marks: {previous_marks}

Predicted Marks: {prediction:.2f}

Grade: {grade}

Performance: {performance}
"""

    st.download_button(
        "📥 Download Report",
        report,
        file_name="student_report.txt"
    )

# ---------------------------
# Accuracy
# ---------------------------

st.subheader("Model Accuracy")

st.write(
    f"R² Score: {accuracy:.2f}"
)

# ---------------------------
# Graph 1
# ---------------------------

st.subheader("Study Hours vs Final Marks")

fig, ax = plt.subplots()

ax.scatter(
    data["StudyHours"],
    data["FinalMarks"]
)

ax.set_xlabel("Study Hours")
ax.set_ylabel("Final Marks")

st.pyplot(fig)

# ---------------------------
# Graph 2
# ---------------------------

st.subheader("Attendance Distribution")

fig2, ax2 = plt.subplots()

ax2.hist(data["Attendance"])

ax2.set_xlabel("Attendance")
ax2.set_ylabel("Frequency")

st.pyplot(fig2)

# ---------------------------
# Dataset Preview
# ---------------------------

st.subheader("Dataset Preview")

st.dataframe(data)
    