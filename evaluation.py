
# ==========================================
# PROMPTLAB - RESULTS EVALUATION
# ==========================================

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


# 1. DEFINE PROJECT PATHS

BASE_DIR = Path(__file__).resolve().parent

input_path = BASE_DIR / "results" / "experiment_results.csv"
results_folder = BASE_DIR / "results"

# 2. LOAD EXPERIMENT RESULTS

df = pd.read_csv(input_path)

print("Experiment results loaded successfully!")

# 3. FILTER SUCCESSFUL RESPONSES

successful_df = df[df["status"] == "SUCCESS"].copy()

print("Successful responses:", len(successful_df))

# 4. CALCULATE AVERAGE METRICS

summary = successful_df.groupby(
    "prompting_strategy"
).agg(
    average_response_time=("response_time_seconds", "mean"),
    average_word_count=("word_count", "mean"),
    total_responses=("question_id", "count")
).reset_index()

print("\nPROMPTING STRATEGY COMPARISON")
print(summary.round(2).to_string(index=False))

# 5. SAVE SUMMARY

summary_path = results_folder / "strategy_summary.csv"

summary.to_csv(summary_path, index=False)

# 6. VISUALIZE RESPONSE TIME

plt.figure(figsize=(9, 5))

plt.bar(
    summary["prompting_strategy"],
    summary["average_response_time"]
)

plt.title("Average Response Time by Prompting Strategy")
plt.xlabel("Prompting Strategy")
plt.ylabel("Average Response Time (seconds)")
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(
    results_folder / "response_time_comparison.png"
)

plt.show()

# 7. VISUALIZE RESPONSE LENGTH

plt.figure(figsize=(9, 5))

plt.bar(
    summary["prompting_strategy"],
    summary["average_word_count"]
)

plt.title("Average Response Length by Prompting Strategy")
plt.xlabel("Prompting Strategy")
plt.ylabel("Average Word Count")
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(
    results_folder / "word_count_comparison.png"
)

plt.show()

print("\nEvaluation completed successfully!")
print("Summary saved to:", summary_path)
