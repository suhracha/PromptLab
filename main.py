
import os
from dotenv import load_dotenv
from google import genai

from prompts import (
    basic_prompt,
    role_based_prompt,
    few_shot_prompt
)

# Load API credentials
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found!")

# Initialize Gemini client
client = genai.Client(api_key=api_key)

# Keep the same model for all experiments
MODEL = "gemini-3.5-flash-lite"

# Input question
question = "Explain machine learning."

# Store our three prompting strategies
experiments = {
    "BASIC PROMPTING": basic_prompt(question),
    "ROLE-BASED PROMPTING": role_based_prompt(question),
    "FEW-SHOT PROMPTING": few_shot_prompt(question)
}

# Generate responses
for strategy, prompt in experiments.items():

    print("\n" + "=" * 60)
    print(strategy)
    print("=" * 60)

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt
    )

    print(response.text)
    print("\n")
