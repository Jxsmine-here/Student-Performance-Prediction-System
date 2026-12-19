"""
data_generation.py
------------------
Generates a realistic synthetic dataset of student academic and behavioural
information and saves it as `student_performance.csv`.

Run:
    python data_generation.py
"""

import random

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
SEED = 42                      # fixed seed -> identical dataset on every run
NUM_STUDENTS = 1500            # must be at least 1,000
OUTPUT_FILE = "student_performance.csv"

random.seed(SEED)
np.random.seed(SEED)
rng = np.random.default_rng(SEED)


def categorize_score(score: float) -> str:
    """Convert a numeric final score into a performance category."""
    if score < 40:
        return "Poor"
    elif score < 60:
        return "Average"
    elif score < 80:
        return "Good"
    return "Excellent"


def generate_dataset(n: int = NUM_STUDENTS) -> pd.DataFrame:
    """Create the synthetic student dataset."""

    # ---- Identifiers and demographics ------------------------------------
    student_id = [f"STU{str(i).zfill(4)}" for i in range(1, n + 1)]
    age = rng.integers(17, 26, size=n)                       # 17 to 25
    gender = rng.choice(["Male", "Female", "Other"], size=n, p=[0.48, 0.48, 0.04])

    # ---- Study habits and academics --------------------------------------
    study_hours = np.clip(rng.normal(4.2, 2.2, n), 0.5, 10).round(1)
    previous_score = np.clip(rng.normal(64, 18, n), 10, 100).round(1)

    # Attendance is slightly related to study hours (motivated students attend more)
    attendance = np.clip(rng.normal(78, 12, n) + (study_hours - 4) * 1.5, 35, 100).round(1)

    # Assignment completion is related to attendance
    assignments_completed = np.clip(
        rng.normal(72, 16, n) + (attendance - 78) * 0.4, 10, 100
    ).round(1)

    sleep_hours = np.clip(rng.normal(7.0, 1.1, n), 4, 10).round(1)

    # Classroom participation score from 1 (very low) to 10 (very high)
    class_participation = np.clip(np.round(rng.normal(5.5, 2.0, n)), 1, 10).astype(int)

    # ---- Categorical / yes-no features -----------------------------------
    extracurricular = rng.choice(["Yes", "No"], size=n, p=[0.55, 0.45])
    internet_access = rng.choice(["Yes", "No"], size=n, p=[0.85, 0.15])
    parental_support = rng.choice(["Low", "Medium", "High"], size=n, p=[0.25, 0.45, 0.30])
    tutoring = rng.choice(["Yes", "No"], size=n, p=[0.30, 0.70])

    # ---- Target variable: final_score ------------------------------------
    # A logical combination of the features plus random noise.
    support_bonus = pd.Series(parental_support).map({"Low": 0.0, "Medium": 2.0, "High": 4.0}).values
    tutoring_bonus = np.where(tutoring == "Yes", 3.0, 0.0)
    internet_bonus = np.where(internet_access == "Yes", 1.5, 0.0)
    extracurricular_bonus = np.where(extracurricular == "Yes", 0.5, 0.0)

    # Best sleep is around 7.5 hours; too little or too much slightly hurts
    sleep_penalty = 0.8 * (sleep_hours - 7.5) ** 2

    noise = rng.normal(0, 4.5, n)   # realistic randomness

    final_score = (
        0.28 * previous_score          # past performance
        + 0.15 * attendance            # regular attendance
        + 0.12 * assignments_completed # assignment completion
        + 2.2 * np.minimum(study_hours, 8)  # study hours (diminishing after 8h)
        + 1.2 * class_participation    # participation
        + support_bonus
        + tutoring_bonus
        + internet_bonus
        + extracurricular_bonus
        - sleep_penalty
        + 6.0                          # baseline offset
        + noise
    )
    final_score = np.clip(final_score, 0, 100).round(1)   # keep in the 0-100 range

    df = pd.DataFrame(
        {
            "student_id": student_id,
            "age": age,
            "gender": gender,
            "study_hours": study_hours,
            "attendance": attendance,
            "previous_score": previous_score,
            "assignments_completed": assignments_completed,
            "sleep_hours": sleep_hours,
            "extracurricular": extracurricular,
            "internet_access": internet_access,
            "parental_support": parental_support,
            "class_participation": class_participation,
            "tutoring": tutoring,
            "final_score": final_score,
        }
    )

    # Categorical target derived from final_score
    df["performance_category"] = df["final_score"].apply(categorize_score)
    return df


def main() -> None:
    df = generate_dataset()
    df.to_csv(OUTPUT_FILE, index=False)

    print("=" * 60)
    print("STUDENT PERFORMANCE DATASET GENERATED")
    print("=" * 60)
    print(f"\nDataset shape: {df.shape}")
    print("\nFirst five records:")
    print(df.head().to_string(index=False))
    print("\nBasic statistical information:")
    print(df.describe().round(2).to_string())
    print("\nMissing values per column:")
    print(df.isnull().sum().to_string())
    print(f"\nTotal missing values: {int(df.isnull().sum().sum())}")
    print("\nPerformance category distribution:")
    print(df["performance_category"].value_counts().to_string())
    print(f"\nDataset saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
