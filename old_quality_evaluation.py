
# ==========================================
# PROMPTLAB - QUALITY EVALUATION
# ==========================================

from pathlib import Path
import pandas as pd


# 1. DEFINE PROJECT PATHS

BASE_DIR = Path(__file__).resolve().parent

input_path = BASE_DIR / "results" / "experiment_results.csv"
output_path = BASE_DIR / "results" / "quality_scores.csv"


# 2. LOAD EXPERIMENT RESULTS

df = pd.read_csv(input_path)

print("Experiment results loaded successfully!")


# 3. FILTER SUCCESSFUL RESPONSES

successful_df = df[df["status"] == "SUCCESS"].copy()

print("Successful responses:", len(successful_df))


# 4. SELECT REQUIRED COLUMNS

quality_df = successful_df[
    [
        "question_id",
        "category",
        "question",
        "prompting_strategy",
        "response"
    ]
].copy()


# 5. DEFINE EVALUATION CRITERIA

criteria = [
    "correctness",
    "relevance",
    "clarity",
    "completeness",
    "instruction_adherence"
]


# 6. CREATE EMPTY SCORING COLUMNS

for criterion in criteria:
    quality_df[criterion] = None

quality_df["total_score"] = None
quality_df["average_score"] = None


# 7. SAVE QUALITY EVALUATION TEMPLATE

quality_df.to_csv(output_path, index=False)


# 8. DISPLAY RESULTS

print("\nQUALITY EVALUATION TEMPLATE CREATED!")
print("Total responses to evaluate:", len(quality_df))
print("Evaluation criteria:", len(criteria))
print("Maximum score per response:", len(criteria) * 5)

print("\nSaved to:", output_path)
