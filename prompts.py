
# prompts.py

# 1. Basic Prompting
def basic_prompt(question):

    return question


# 2. Role-Based Prompting
def role_based_prompt(question):

    prompt = f"""
    Act as an experienced computer science professor.

    Explain the following topic to a beginner.
    Use simple language and provide relevant examples.

    Question: {question}
    """

    return prompt


# 3. Few-Shot Prompting

def few_shot_prompt(question):

    prompt = f"""
    You are an educational assistant.

    Study the following examples carefully.

    Example 1:
    Question: What is Python?

    Answer:
    Definition: Python is a high-level programming language.
    Explanation: It allows developers to write programs using
    simple and readable syntax.
    Example: Python is used in web development and data analysis.

    Example 2:
    Question: What is cloud computing?

    Answer:
    Definition: Cloud computing provides computing resources
    over the internet.
    Explanation: It allows users to access servers, storage
    and software without maintaining physical infrastructure.
    Example: Google Drive and Microsoft Azure.

    Instructions:
    1. Follow exactly the same three-section format.
    2. Include a clear definition.
    3. Explain the concept in 2-3 sentences.
    4. Provide one relevant real-world example.
    5. Use simple language suitable for beginners.
    6. Do not add unrelated sections.

    Now answer:

    Question: {question}

    Answer:
    """

    return prompt
