# ============================================================
# Student Score Predictor — Interactive CLI App
# ============================================================

import pickle
import numpy as np
import os

MODEL_PATH = "model.pkl"

# ─────────────────────────────────────────────
# Load saved model
# ─────────────────────────────────────────────

def load_model(path=MODEL_PATH):
    if not os.path.exists(path):
        print("\n  ❌  Model not found! Please run first:")
        print("       python student_score_predictor.py\n")
        exit(1)
    with open(path, "rb") as f:
        return pickle.load(f)


# ─────────────────────────────────────────────
# Get input from user
# ─────────────────────────────────────────────

def get_float(prompt, lo, hi):
    while True:
        try:
            val = float(input(prompt))
            if lo <= val <= hi:
                return val
            print(f"  ⚠  Please enter a value between {lo} and {hi}.")
        except ValueError:
            print("  ⚠  Invalid input. Enter a number.")


def get_inputs():
    print("\n  Fill in your daily habits (be honest! 😄)\n")
    study      = get_float("  📚  Study hours per day        (1 – 10): ", 1, 10)
    sleep      = get_float("  😴  Sleep hours per night      (4 – 9) : ", 4, 9)
    attendance = get_float("  🏫  Class attendance %         (50–100): ", 50, 100)
    assignments= get_float("  📝  Assignments completed %    (40–100): ", 40, 100)
    stress     = get_float("  😰  Stress level               (1 – 10): ", 1, 10)
    return [study, sleep, attendance, assignments, stress]


# ─────────────────────────────────────────────
# Predict
# ─────────────────────────────────────────────

def predict(payload, inputs):
    arr   = np.array(inputs).reshape(1, -1)
    score = payload["model"].predict(arr)[0]
    return round(np.clip(score, 0, 100), 1)


# ─────────────────────────────────────────────
# Display result with grade & tips
# ─────────────────────────────────────────────

def display_result(score, inputs):
    labels = ["Study hrs", "Sleep hrs", "Attendance%", "Assignments%", "Stress lvl"]

    if score >= 90:
        grade, emoji = "A", "🏆"
    elif score >= 75:
        grade, emoji = "B", "🎯"
    elif score >= 60:
        grade, emoji = "C", "📈"
    elif score >= 45:
        grade, emoji = "D", "⚠️ "
    else:
        grade, emoji = "F", "❌"

    print("\n" + "="*50)
    print(f"  {emoji}  Predicted Exam Score : {score} / 100  (Grade {grade})")
    print("="*50)

    print("\n  📊  Your Input Summary:")
    for label, val in zip(labels, inputs):
        print(f"       {label:<16}: {val}")

    # Personalised tips
    study, sleep, attendance, assignments, stress = inputs
    print("\n  💡  Personalised Tips:")
    tips = []
    if study < 4:
        tips.append("Increase study time to at least 4 hrs/day.")
    if sleep < 6:
        tips.append("Get at least 6–7 hrs of sleep for better memory retention.")
    if attendance < 75:
        tips.append("Aim for 75%+ attendance — you miss key concepts otherwise.")
    if assignments < 70:
        tips.append("Complete more assignments; they reinforce learning.")
    if stress > 7:
        tips.append("High stress hurts performance — try exercise or meditation.")
    if not tips:
        tips.append("Great habits! Keep it up and aim even higher. 🌟")
    for tip in tips:
        print(f"     • {tip}")
    print()


# ─────────────────────────────────────────────
# Main loop
# ─────────────────────────────────────────────

def main():
    print("\n" + "="*50)
    print("  🎓  Student Score Predictor")
    print("  Powered by Random Forest · ML Project")
    print("="*50)

    payload = load_model()

    while True:
        inputs = get_inputs()
        score  = predict(payload, inputs)
        display_result(score, inputs)

        again = input("  🔁  Predict again? (y/n): ").strip().lower()
        if again != "y":
            print("\n  Good luck with your exams! 🍀\n")
            break


if __name__ == "__main__":
    main()
