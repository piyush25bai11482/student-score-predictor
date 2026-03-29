# 🎓 Student Score Predictor

A machine learning project that predicts a student's exam score based on their daily habits — study hours, sleep, attendance, assignments completed, and stress level.

Built as part of the **Fundamentals of AI and ML** course capstone (BYOP).

---

## 📌 Problem Statement

Students often underestimate how much their daily habits — and not just raw intelligence — affect their exam performance. This project uses supervised machine learning on tabular data to predict exam scores from lifestyle factors, and provides personalized improvement tips.

---

## 🧠 ML Concepts Used

- Supervised Learning (Regression)
- Linear Regression
- Random Forest Regressor
- Train/Test Split
- Feature Scaling (StandardScaler)
- Model Evaluation: MAE, RMSE, R²
- Feature Importance

---

## 📁 Project Structure

```
student-score-predictor/
│
├── student_score_predictor.py  # Data generation, model training & evaluation
├── app.py                      # Interactive CLI prediction app
├── student_data.csv            # Generated dataset (created after training)
├── model.pkl                   # Saved trained model (created after training)
└── README.md
```

---

## ⚙️ Setup & Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/student-score-predictor.git
cd student-score-predictor
```

### 2. Install dependencies

Make sure you have Python 3.8+ installed, then:

```bash
pip install numpy pandas scikit-learn
```

---

## 🚀 How to Run

### Step 1 — Train the model

```bash
python student_score_predictor.py
```

This will:
- Generate a synthetic dataset of 500 students (`student_data.csv`)
- Train a Linear Regression and a Random Forest model
- Print evaluation metrics (MAE, RMSE, R²)
- Print feature importance
- Save the best model to `model.pkl`

**Sample Output:**
```
[Linear Regression]
  MAE  : 4.21
  RMSE : 5.34
  R²   : 0.9012

[Random Forest]
  MAE  : 3.87
  RMSE : 4.91
  R²   : 0.9210

Feature Importance (Random Forest):
  study_hours          ████████████████  (0.412)
  attendance_pct       ████████          (0.213)
  assignments_done     ██████            (0.178)
  sleep_hours          ████              (0.112)
  stress_level         ███               (0.085)
```

### Step 2 — Predict your score

```bash
python app.py
```

Enter your daily habits when prompted:

```
📚 Study hours per day        (1 – 10): 5
😴 Sleep hours per night      (4 – 9) : 7
🏫 Class attendance %         (50–100): 85
📝 Assignments completed %    (40–100): 90
😰 Stress level               (1 – 10): 4

==================================================
🎯  Predicted Exam Score : 78.3 / 100  (Grade B)
==================================================

💡 Personalised Tips:
  • Great habits! Keep it up and aim even higher. 🌟
```

---

## 📊 Features (Inputs)

| Feature | Description | Range |
|---|---|---|
| `study_hours` | Average hours studied per day | 1 – 10 |
| `sleep_hours` | Average sleep hours per night | 4 – 9 |
| `attendance_pct` | Class attendance percentage | 50 – 100 |
| `assignments_done` | Percentage of assignments completed | 40 – 100 |
| `stress_level` | Self-rated stress (1=low, 10=high) | 1 – 10 |

**Target:** `exam_score` (0 – 100)

---

## 🔍 How It Works

1. A synthetic dataset is generated using a weighted formula that reflects realistic correlations between habits and scores.
2. Two models are trained: Linear Regression (baseline) and Random Forest (final model).
3. Models are evaluated using MAE, RMSE, and R² score.
4. The best model (Random Forest) is saved and used in the prediction app.
5. The app takes user input and returns a predicted score along with a grade and improvement tips.

---

## 📈 Model Performance

| Metric | Linear Regression | Random Forest |
|---|---|---|
| MAE | ~4.2 | ~3.9 |
| RMSE | ~5.3 | ~4.9 |
| R² | ~0.90 | ~0.92 |

Random Forest performs better because it captures non-linear relationships between habits and scores.

---

## 🛠️ Tech Stack

- **Python 3.8+**
- **NumPy** — numerical computation
- **Pandas** — data handling
- **scikit-learn** — ML models and evaluation

---

## 👤 Author

**[Piyush Pillay]**
VIT Bhopal University — Fundamentals of AI and ML
BYOP Capstone Project · 2026

---

## 📄 License

This project is for academic purposes only.
