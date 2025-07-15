from src.prompt_generator.utils.gemini_client import get_gemini_client
import asyncio
import json
from pathlib import Path


async def mask_oracle(
    question: str, oracle: str, question_id: str | None = None, use_cache: bool = False
) -> str:
    """
    Create a masked oracle by replacing specific database schema names and literal values with [...].

    Args:
        question: The natural language question
        oracle: The oracle string to be masked
        question_id: Unique identifier for the question (used as cache key)
        use_cache: Whether to use cached results if available

    Returns:
        Masked oracle string
    """
    # Create cache directory if it doesn't exist
    cache_dir = Path("src/prompt_generator/cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Cache file path
    cache_file = cache_dir / "masked_oracle.json"

    # If using cache and question_id is provided, try to load cached result
    if use_cache and question_id:
        try:
            if cache_file.exists():
                with open(cache_file, "r") as f:
                    cached_data = json.load(f)

                # Check if this question_id exists in the cache
                if question_id in cached_data:
                    return cached_data[question_id]
        except (json.JSONDecodeError, IOError) as e:
            print(f"Warning: Could not load cache file {cache_file}: {e}")
            # Continue with processing if cache loading fails

    # Generate the masked oracle
    prompt = _get_prompt(question, oracle)
    result = await _generate_masked_oracle(prompt)

    # Save to cache if question_id is provided
    if question_id:
        try:
            # Load existing cache or create empty dict
            cached_data = {}
            if cache_file.exists():
                with open(cache_file, "r") as f:
                    cached_data = json.load(f)

            # Add new result to cache
            cached_data[question_id] = result

            # Save updated cache
            with open(cache_file, "w") as f:
                json.dump(cached_data, f, indent=2, default=str)

            print(f"Cached masked oracle for question_id: {question_id}")
        except IOError as e:
            print(f"Warning: Could not save cache file {cache_file}: {e}")

    return result


async def _generate_masked_oracle(prompt: str) -> str:
    client = get_gemini_client()

    try:
        response = await asyncio.to_thread(
            client.models.generate_content,
            model="gemini-2.5-flash",
            contents=prompt,
            config={
                "temperature": 1.0,
                "top_p": 0.9,
            },
        )

        return response.text.strip() if response.text else ""
    except Exception as e:
        print(f"Error generating masked oracle: {e}")
        return ""


def _get_prompt(question: str, oracle: str) -> str:
    return f"""
    INSTRUCTIONS
Your task is to create a masked_oracle. You will be given a question and an oracle string. The oracle explains how the natural language question maps to database concepts. You must process the oracle string and replace specific database schema names and literal values with the placeholder [...].

The goal is to obscure the direct references to the database schema while preserving the structural and logical explanation provided in the oracle.

What to replace with [...]:

Column Names: Any name that refers to a specific column in a database table (e.g., power_name, attribute_value, borderColor, element).

Table Names: Any name that refers to a database table.

Identifiers: Any name that refers to an ID column (e.g., hero_id, molecule_id, atom_id).

Literal Values: Specific text or numeric values that are used in comparisons or conditions (e.g., 'Stealth', 'Dark Horse Comics', 'h', 'TR206').

What NOT to replace:

Natural language phrases that explain the logic (e.g., "refers to", "is the name of", "most durability refers to").

SQL functions or keywords (e.g., MAX, COUNT, DIVIDE).

Mathematical, logical, or comparison operators (e.g., =, *, +).

General punctuation and structure (e.g., ( ), ;).

Concepts from the original question that are repeated in the oracle (e.g., the word "hydrogen" or "durability" when they are not schema names).

Follow the format of the examples below precisely.

EXAMPLES
Example 1: From the 'superhero' database

INPUT:

{{
  "question": "Which superhero has the most durability published by Dark Horse Comics?",
  "oracle": "which superhero refers to superhero_name; most durability refers to MAX(attribute_value) WHERE attribute_name = 'durability'; published by Dark Horse Comics refers to publisher_name = 'Dark Horse Comics';"
}}

OUTPUT:

which superhero refers to [...]; most durability refers to MAX([...]) WHERE [...] = [...]; published by Dark Horse Comics refers to [...] = [...];

Example 2: From the 'card_games' database

INPUT:

{{
  "question": "What is the percentage of borderless cards?",
  "oracle": "borderless card refers to borderColor = 'borderless'; percentage = Divide(Count (id) where borderColor = 'borderless', Count(id)) *100"
}}

OUTPUT:

borderless card refers to [...] = [...]; percentage = Divide(Count ([...]) where [...] = [...], Count([...])) *100

Example 3: From the 'toxicology' database

INPUT:

{{
  "question": "How much of the hydrogen in molecule TR206 is accounted for? Please provide your answer as a percentage with four decimal places.",
  "oracle": "hydrogen refers to element = 'h'; TR206 is the molecule id; percentage = DIVIDE(SUM(element = 'h'), COUNT(atom_id)) as percent where molecule_id = 'TR206'"
}}

OUTPUT:

hydrogen refers to [...] = [...]; [...] is the molecule id; percentage = DIVIDE(SUM([... = [...]), COUNT([...])) as percent where [...] = [...]

TASK
Now, perform this task on the following input.

INPUT:

{{
  "question": "{question}",
  "oracle": "{oracle}"
}}

OUTPUT:
"""
