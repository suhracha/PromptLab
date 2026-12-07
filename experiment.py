
# ==========================================
# PROMPTLAB - AUTOMATED EXPERIMENT
# ==========================================

import os
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from google import genai

from prompts import (
    basic_prompt,
    role_based_prompt,
    few_shot_prompt
)


# 1. LOAD ENVIRONMENT VARIABLES

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found!")

client = genai.Client(api_key=api_key)

MODEL = "gemini-3.5-flash-lite"


# 2. LOAD THE DATASET

dataset_path = BASE_DIR / "data" / "questions.csv"

questions_df = pd.read_csv(dataset_path)

print("Dataset loaded successfully!")
print("Total questions:", len(questions_df))


# 3. DEFINE PROMPTING TECHNIQUES

experiments = {
    "BASIC PROMPTING": basic_prompt,
    "ROLE-BASED PROMPTING": role_based_prompt,
    "FEW-SHOT PROMPTING": few_shot_prompt
}


# 4. STORE EXPERIMENT RESULTS

results = []

total_experiments = len(questions_df) * len(experiments)
current_experiment = 0


# 5. RUN THE EXPERIMENTS

for _, row in questions_df.iterrows():

    question_id = row["id"]
    category = row["category"]
    question = row["question"]

    for strategy, prompt_function in experiments.items():

        current_experiment += 1

        print("\n" + "=" * 60)
        print(f"Experiment {current_experiment}/{total_experiments}")
        print("Strategy:", strategy)
        print("Question:", question)

        prompt = prompt_function(question)

        start_time = time.perf_counter()

        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=prompt
            )

            response_text = response.text or ""
            status = "SUCCESS" if response_text.strip() else "EMPTY RESPONSE"

        except Exception as error:

            response_text = ""
            status = f"ERROR: {type(error).__name__}: {error}"

        end_time = time.perf_counter()

        response_time = round(end_time - start_time, 2)

        word_count = len(response_text.split())

        results.append({
            "question_id": question_id,
            "category": category,
            "question": question,
            "prompting_strategy": strategy,
            "response": response_text,
            "response_time_seconds": response_time,
            "word_count": word_count,
            "status": status
        })

        print("Status:", status)
        print("Response time:", response_time, "seconds")
        print("Word count:", word_count)
        
        # Prevent Gemini API rate-limit errors
        time.sleep(6)        


# 6. SAVE RESULTS TO CSV

results_df = pd.DataFrame(results)

results_folder = BASE_DIR / "results"
results_folder.mkdir(exist_ok=True)

output_path = results_folder / "experiment_results.csv"

results_df.to_csv(output_path, index=False, encoding="utf-8-sig")

print("\n" + "=" * 60)
print("EXPERIMENT COMPLETED!")
print("=" * 60)

print("Total experiments:", len(results_df))
print("Successful responses:", (results_df["status"] == "SUCCESS").sum())
print("Results saved to:", output_path)
