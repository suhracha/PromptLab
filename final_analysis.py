
import pandas as pd
import matplotlib.pyplot as plt

# Load datasets
experiment_df = pd.read_csv("results/experiment_results.csv")
quality_df = pd.read_csv("results/quality_evaluation_suggestions.csv")

# Calculate average quality scores for each strategy
quality_metrics = [
    "correctness",
    "relevance",
    "clarity",
    "completeness",
    "instruction_adherence",
    "average_score"
]

quality_summary = quality_df.groupby("strategy")[quality_metrics].mean()

# Calculate response time and word count
experiment_summary = experiment_df[
    experiment_df["status"] == "SUCCESS"
].groupby("prompting_strategy").agg(
    average_response_time=("response_time_seconds", "mean"),
    average_word_count=("word_count", "mean"),
    successful_responses=("status", "count")
)

# Align strategy names for merging
experiment_summary.index.name = "strategy"

# Combine both summaries
final_summary = quality_summary.join(experiment_summary)

# Round numerical results
final_summary = final_summary.round(2)

# Save summary
final_summary.to_csv("results/final_strategy_summary.csv")

print("\n========== FINAL STRATEGY COMPARISON ==========")
print(final_summary.to_string())

print("\n========== QUALITY SCORE DISTRIBUTION ==========")

print(
    quality_df.groupby("strategy")["average_score"]
    .agg(["mean", "min", "max", "std"])
    .round(2)
    .to_string()
)

# Plot quality comparison
quality_metrics_to_plot = [
    "correctness",
    "relevance",
    "clarity",
    "completeness",
    "instruction_adherence"
]

quality_summary[quality_metrics_to_plot].plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("Quality Metric Comparison Across Prompting Strategies")
plt.xlabel("Prompting Strategy")
plt.ylabel("Average Score (1-5)")
plt.ylim(0, 5)
plt.xticks(rotation=0)
plt.legend(title="Evaluation Criteria")
plt.tight_layout()

plt.savefig("results/quality_metric_comparison.png")
plt.show()

# Plot overall quality comparison
quality_summary["average_score"].plot(
    kind="bar",
    figsize=(8, 5)
)

plt.title("Overall Response Quality by Prompting Strategy")
plt.xlabel("Prompting Strategy")
plt.ylabel("Average Quality Score (1-5)")
plt.ylim(0, 5)
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig("results/overall_quality_comparison.png")
plt.show()

print("\nAnalysis completed successfully!")
print("Generated:")
print("- results/final_strategy_summary.csv")
print("- results/quality_metric_comparison.png")
print("- results/overall_quality_comparison.png")
