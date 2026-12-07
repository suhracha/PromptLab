import os
import json
import time
import pandas as pd

from dotenv import load_dotenv
from google import genai
from google.genai import types

# Load API key from .env
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file")

# Initialize Gemini client
client = genai.Client(api_key=api_key)

MODEL = "gemini-3.5-flash-lite"

# File paths
INPUT_FILE = "results/experiment_results.csv"
OUTPUT_FILE = "results/quality_evaluation_suggestions.csv"

RUBRIC = """
Evaluate each response using the following five criteria.

Give each criterion a score from 1 to 5.

1. Correctness:
   Is the information factually accurate?

2. Relevance:
   Does the response directly answer the question?

3. Clarity:
   Is the explanation easy to understand and well-organized?

4. Completeness:
   Does the response cover the important aspects of the topic?

5. Instruction Adherence:
   Does the response follow the instructions associated
   with its prompting strategy?

Scoring scale:
1 = Very Poor
2 = Poor
3 = Satisfactory
4 = Good
5 = Excellent

Important:
- Evaluate each response independently.
- Do not reward a response simply for being longer.
- Do not penalize a concise response if it covers the necessary information.
- Judge instruction adherence according to the actual prompting strategy.
- Basic prompting should not be judged against instructions
  that were never given to it.
- Few-shot prompting should follow the Definition,
  Explanation, Example structure.
"""

STRATEGY_INSTRUCTIONS = {
    "BASIC PROMPTING": """
    The model receives only the original question.
    No additional role or formatting instructions are provided.
    """,

    "ROLE-BASED PROMPTING": """
    The model is instructed to act as an experienced
    Computer Science professor, explain concepts to beginners,
    use simple language, and include relevant examples.
    """,

    "FEW-SHOT PROMPTING": """
    The model receives examples and must follow this structure:
    Definition, Explanation, Example.

    It should use simple language, provide a clear definition,
    explain the concept in 2-3 sentences, and include one
    relevant real-world example.
    """
}


def evaluate_responses(question, responses):

    evaluation_prompt = f"""
    You are an academic evaluator assessing answers generated
    using different prompting strategies.

    ORIGINAL QUESTION:
    {question}

    EVALUATION RUBRIC:
    {RUBRIC}

    For instruction adherence, use the strategy-specific
    instructions provided alongside each response.

    Evaluate all three responses independently:

    {json.dumps(responses, indent=4)}

    For every response, provide:
    - strategy
    - correctness
    - relevance
    - clarity
    - completeness
    - instruction_adherence
    - justification

    All five scores must be integers between 1 and 5.

    Return a JSON object with this structure:

    {{
        "evaluations": [
            {{
                "strategy": "BASIC PROMPTING",
                "correctness": 4,
                "relevance": 5,
                "clarity": 4,
                "completeness": 4,
                "instruction_adherence": 5,
                "justification": "Brief explanation."
            }}
        ]
    }}

    Include exactly three evaluations, one for each strategy.
    Do not include Markdown or text outside the JSON.
    """

    for attempt in range(2):

        response = client.models.generate_content(
            model=MODEL,
            contents=evaluation_prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.2
            )
        )

        response_text = response.text

        if not response_text or not response_text.strip():
            print(f"Empty response. Attempt {attempt + 1}/2")
            time.sleep(3)
            continue

        try:
            result = json.loads(response_text)

            if "evaluations" not in result:
                raise ValueError("Missing evaluations key")

            if len(result["evaluations"]) != 3:
                raise ValueError("Expected exactly three evaluations")

            return result

        except (json.JSONDecodeError, ValueError) as e:
            print(f"Invalid JSON: {e}. Attempt {attempt + 1}/2")
            time.sleep(3)

    raise ValueError("Gemini failed to return valid evaluation JSON.")



# Load experiment results
df = pd.read_csv(INPUT_FILE)

# Keep only successfully generated responses
df = df[df["status"] == "SUCCESS"]

# Store evaluation results
evaluation_results = []

# Group responses belonging to the same question
grouped = df.groupby("question_id")

for question_id, group in grouped:

    question = group.iloc[0]["question"]

    responses = []

    for _, row in group.iterrows():

        strategy = row["prompting_strategy"]
        strategy_key = strategy.upper()

        instructions = STRATEGY_INSTRUCTIONS.get(
            strategy_key,
            "No additional instructions provided."
        )

        responses.append({
            "strategy": strategy,
            "instructions": instructions,
            "answer": row["response"]
        })

    print(f"\nEvaluating {question_id}...")

    try:
        result = evaluate_responses(question, responses)

        for evaluation in result["evaluations"]:
            evaluation["question_id"] = question_id
            evaluation_results.append(evaluation)

        print(f"{question_id} evaluated successfully.")

    except Exception as e:
        print(f"Error evaluating {question_id}: {e}")

    # Pause to avoid API rate limits
    time.sleep(6)   
    

# Validate and prepare evaluation results

score_columns = [
    "correctness",
    "relevance",
    "clarity",
    "completeness",
    "instruction_adherence"
]

validated_results = []

for item in evaluation_results:

    try:
        scores = {}

        for column in score_columns:
            value = item[column]

            if isinstance(value, bool) or int(value) != float(value):
                raise ValueError(f"Invalid score for {column}")

            value = int(value)

            if value < 1 or value > 5:
                raise ValueError(f"Invalid score for {column}")

            scores[column] = value

        total = sum(scores.values())
        average = round(total / 5, 2)

        validated_results.append({
            "question_id": item["question_id"],
            "strategy": item["strategy"],
            **scores,
            "total_score": total,
            "average_score": average,
            "justification": item["justification"]
        })

    except (KeyError, ValueError, TypeError) as e:
        print(f"Invalid evaluation skipped: {e}")


# Save results to CSV

if validated_results:

    results_df = pd.DataFrame(validated_results)

    results_df.to_csv(OUTPUT_FILE, index=False)

    print("\n========================================")
    print("QUALITY EVALUATION COMPLETED")
    print("========================================")
    print(f"Evaluations saved: {len(results_df)}")
    print(f"Questions evaluated: {results_df['question_id'].nunique()}")
    print(f"Output file: {OUTPUT_FILE}")

else:
    print("No valid evaluations were generated.")

