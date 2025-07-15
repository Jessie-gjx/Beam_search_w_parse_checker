from typing import List, Dict, Any, Optional

try:
    from typing import Literal
except ImportError:
    from typing_extensions import Literal
import asyncio
import random
import copy
import json
import os
from datetime import datetime
from pathlib import Path
from pydantic import BaseModel, Field
from src.prompt_generator.generate_descriptions import TableWithFieldDescriptions
from src.prompt_generator.utils.run_llm_queue import run_llm_queue
from src.prompt_generator.utils.gemini_client import get_gemini_client


# Define the 4 specific ambiguity types
AmbiguityType = Literal["AmbColumn", "AmbOutput", "AmbQuestion", "AmbValue"]


class IdentifiedAmbiguity(BaseModel):
    ambiguity_type: AmbiguityType = Field(
        description="Type of ambiguity: AmbColumn, AmbOutput, AmbQuestion, or AmbValue"
    )
    description: str = Field(description="Detailed description of the ambiguity")
    affected_entities: List[str] = Field(
        description="List of table/column names or query parts affected by this ambiguity"
    )
    confidence_score: float = Field(
        description="How critical this ambiguity is (0-1, where 1 is most critical)",
        ge=0,
        le=1,
    )
    potential_interpretations: List[str] = Field(
        description="List of possible interpretations of the ambiguous part"
    )


class QuestionAmbiguityAnalysis(BaseModel):
    question: str = Field(description="The original user question")
    has_ambiguities: bool = Field(description="Whether any ambiguities were identified")
    identified_ambiguities: List[IdentifiedAmbiguity] = Field(
        description="List of all identified ambiguities"
    )
    overall_ambiguity_score: float = Field(
        description="Overall ambiguity score for the question (0-1)", ge=0, le=1
    )
    reasoning: str = Field(
        description="Explanation of the analysis process and findings"
    )


class UnionedAmbiguityAnalysis(BaseModel):
    question: str = Field(description="The original user question")
    has_ambiguities: bool = Field(
        description="Whether any ambiguities were identified across all attempts"
    )
    identified_ambiguities: List[IdentifiedAmbiguity] = Field(
        description="Flat list of all identified ambiguities from all LLM attempts"
    )
    overall_ambiguity_score: float = Field(
        description="Consolidated overall ambiguity score (0-1)", ge=0, le=1
    )
    reasoning: List[str] = Field(
        description="List of reasoning explanations from all LLM attempts"
    )
    analysis_metadata: Dict[str, Any] = Field(
        description="Metadata about the analysis process"
    )


async def identify_ambiguities(
    user_question: str,
    database_schema: List[TableWithFieldDescriptions],
    db_id: str,
    question_id: str | None,
    use_cache: bool = False,
) -> UnionedAmbiguityAnalysis:
    """
    Identify potential ambiguities in a user's natural language question given the database schema.

    This function runs multiple LLM attempts with different description specificity levels to identify
    various types of ambiguities that could lead to incorrect SQL generation.

    Args:
        user_question: Natural language question from the user
        database_schema: List of table descriptions with field information
        db_id: Database identifier for saving results
        question_id: Unique identifier for the question (used as cache key)
        use_cache: Whether to use cached results if available

    Returns:
        UnionedAmbiguityAnalysis object containing consolidated ambiguity analysis
    """

    cache_dir = Path("src/prompt_generator/cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / "question_ambiguity_identification.json"

    if use_cache and question_id:
        try:
            if cache_file.exists():
                with open(cache_file, "r") as f:
                    cached_data = json.load(f)

                if question_id in cached_data:
                    return UnionedAmbiguityAnalysis.model_validate(
                        cached_data[question_id]
                    )
        except (json.JSONDecodeError, IOError) as e:
            print(f"Warning: Could not load cache file {cache_file}: {e}")

    # Generate multiple prompts with different description levels and randomized order
    prompts = _generate_ambiguity_prompts(user_question, database_schema)

    # Process prompts through LLM
    results = await _process_ambiguity_prompts(prompts)

    # Union all results into a single flat list
    unioned_result = _union_ambiguity_results(results, user_question)

    if question_id:
        try:
            cached_data = {}
            if cache_file.exists():
                with open(cache_file, "r") as f:
                    cached_data = json.load(f)

            # Add new result to cache
            cached_data[question_id] = unioned_result.model_dump()

            # Save updated cache
            with open(cache_file, "w") as f:
                json.dump(cached_data, f, indent=2, default=str)
        except IOError as e:
            print(f"Warning: Could not save cache file {cache_file}: {e}")

    return unioned_result


def _generate_ambiguity_prompts(
    user_question: str, database_schema: List[TableWithFieldDescriptions]
) -> List[str]:
    """
    Generate multiple prompts with different description specificity for ambiguity identification.

    Args:
        user_question: User's natural language question
        database_schema: Database schema information

    Returns:
        List of prompts for LLM processing
    """
    prompts = []

    # Generate 3 short description prompts with randomized order
    for i in range(3):
        randomized_schema = _randomize_schema_order(database_schema)
        prompt = _generate_ambiguity_prompt("short", user_question, randomized_schema)
        prompts.append(prompt)

    # Generate 3 long description prompts with randomized order
    for i in range(3):
        randomized_schema = _randomize_schema_order(database_schema)
        prompt = _generate_ambiguity_prompt("long", user_question, randomized_schema)
        prompts.append(prompt)

    return prompts


def _randomize_schema_order(
    database_schema: List[TableWithFieldDescriptions],
) -> List[TableWithFieldDescriptions]:
    """
    Randomize the order of tables and columns within each table.

    Args:
        database_schema: Original database schema

    Returns:
        Deep copy of schema with randomized order
    """
    # Create a deep copy to avoid modifying the original
    randomized_schema = copy.deepcopy(database_schema)

    # Shuffle the order of tables
    random.shuffle(randomized_schema)

    # Shuffle the order of columns within each table
    for table in randomized_schema:
        columns = table["columns"]
        # Convert to list of items, shuffle, then reconstruct dict
        column_items = list(columns.items())
        random.shuffle(column_items)
        table["columns"] = dict(column_items)

    return randomized_schema


async def _process_ambiguity_prompts(
    prompts: List[str],
) -> List[QuestionAmbiguityAnalysis]:
    """
    Process ambiguity identification prompts using LLM.

    Args:
        prompts: List of prompts for ambiguity identification

    Returns:
        List of QuestionAmbiguityAnalysis objects
    """
    client = get_gemini_client()

    async def ambiguity_task(prompt: str):
        try:
            response = await asyncio.to_thread(
                client.models.generate_content,
                model="gemini-2.5-flash",
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_schema": QuestionAmbiguityAnalysis,
                    "temperature": 1.25,
                    "top_p": 0.9,
                },
            )
        except Exception as e:
            print(f"Error in ambiguity analysis: {e}")
            return None

        # Parse response
        ambiguity_analysis = QuestionAmbiguityAnalysis.model_validate_json(
            response.text or ""
        )
        return ambiguity_analysis

    results, errors = await run_llm_queue(
        task_func=ambiguity_task,
        items=prompts,
        concurrency=100,
        max_retries=3,
        rate_limit_pause=60.0,
    )

    # Handle errors by logging them
    if errors:
        print(f"Warning: {len(errors)} errors occurred during ambiguity analysis")
        for error in errors:
            print(f"Error: An error has occurred in ambiguity analysis")

    return results


def _union_ambiguity_results(
    results: List[QuestionAmbiguityAnalysis], user_question: str
) -> UnionedAmbiguityAnalysis:
    """
    Union multiple QuestionAmbiguityAnalysis results into a single consolidated result with flat list.

    Args:
        results: List of QuestionAmbiguityAnalysis objects from different LLM attempts
        user_question: Original user question

    Returns:
        Single UnionedAmbiguityAnalysis representing the consolidated analysis
    """
    if not results:
        return UnionedAmbiguityAnalysis(
            question=user_question,
            has_ambiguities=False,
            identified_ambiguities=[],
            overall_ambiguity_score=0.0,
            reasoning=[],
            analysis_metadata={"attempts": 0, "successful_attempts": 0},
        )

    # Flatten all ambiguities into one big list
    all_ambiguities = []
    all_reasoning = []

    for i, result in enumerate(results, 1):
        # Add all ambiguities from this result to the flat list
        all_ambiguities.extend(result.identified_ambiguities)

        # Collect reasoning
        all_reasoning.append(f"Attempt {i}: {result.reasoning}")

    # Calculate overall metrics
    has_any_ambiguities = len(all_ambiguities) > 0

    # Calculate overall ambiguity score as average of all individual confidence scores
    if all_ambiguities:
        overall_score = sum(amb.confidence_score for amb in all_ambiguities) / len(
            all_ambiguities
        )
    else:
        overall_score = 0.0

    # Create metadata
    metadata = {
        "attempts": len(results),
        "successful_attempts": len([r for r in results if r.has_ambiguities]),
        "total_ambiguities_found": len(all_ambiguities),
        "ambiguity_type_counts": {
            "AmbColumn": len(
                [a for a in all_ambiguities if a.ambiguity_type == "AmbColumn"]
            ),
            "AmbOutput": len(
                [a for a in all_ambiguities if a.ambiguity_type == "AmbOutput"]
            ),
            "AmbQuestion": len(
                [a for a in all_ambiguities if a.ambiguity_type == "AmbQuestion"]
            ),
            "AmbValue": len(
                [a for a in all_ambiguities if a.ambiguity_type == "AmbValue"]
            ),
        },
    }

    return UnionedAmbiguityAnalysis(
        question=user_question,
        has_ambiguities=has_any_ambiguities,
        identified_ambiguities=all_ambiguities,
        overall_ambiguity_score=overall_score,
        reasoning=all_reasoning,
        analysis_metadata=metadata,
    )


def _save_ambiguity_results(result: UnionedAmbiguityAnalysis, db_id: str) -> None:
    """
    Save ambiguity analysis results to the temp directory.

    Args:
        result: UnionedAmbiguityAnalysis object to save
        db_id: Database identifier for naming the output file
    """
    # Create filename with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"ambiguity_analysis_{db_id}_{timestamp}.json"
    filepath = os.path.join("src-evals", "temp", filename)

    # Save as JSON
    with open(filepath, "w") as f:
        json.dump(result.model_dump(), f, indent=2)

    print(f"Ambiguity analysis saved to: {filepath}")


def _generate_ambiguity_prompt(
    prompt_type: str,
    user_question: str,
    database_schema: List[TableWithFieldDescriptions],
) -> str:
    """
    Generate a prompt for ambiguity identification with specified description type.

    Args:
        prompt_type: Either "short" or "long" to determine description level
        user_question: User's natural language question
        database_schema: Database schema information

    Returns:
        Formatted prompt string for LLM
    """

    # Format database schema for the prompt
    schema_text = _format_schema_for_prompt(database_schema, prompt_type)

    prompt = f"""You are an expert at analyzing natural language questions for database queries. Your task is to identify potential ambiguities that could lead to incorrect SQL generation.

Given this user question: "{user_question}"

And this database schema:
{schema_text}

Analyze the question for 4 specific types of ambiguities. For EACH type, reason through whether it appears in this question:

1. **AmbColumn**: When entities in the natural language question do not have a clear mapping to the database schema.
   - Look for: vague column references, terms that could map to multiple columns, missing context about which table/column is intended
   
2. **AmbOutput**: When the natural language question does not specify the expected format or ordering of the output table.
   - Look for: missing ORDER BY requirements, unclear result format, ambiguous aggregation presentation
   
3. **AmbQuestion**: Lack of clarity on how to compute an aggregate or the NL question is vague (such as "tell me something cool about the data").
   - Look for: vague aggregation requirements, unclear computational methods, overly broad requests
   
4. **AmbValue**: Uncertainty about the appropriate predicate values to use (predicates referenced in the question may differ from their physical storage formats in the database).
   - Look for: value format mismatches, unclear thresholds, ambiguous categorical values

For each ambiguity you identify:
- Specify which of the 4 types it is
- Provide a clear description of the ambiguity
- List affected database entities (tables/columns)
- Assign a confidence score (0-1) indicating how critical this ambiguity is for correct SQL generation
- Suggest potential interpretations

Be thorough - a single question often has multiple ambiguities across different types. If you find NO ambiguities of a particular type, that's fine, but reason through each type systematically.

Provide your analysis in the requested JSON format."""

    return prompt


def _format_schema_for_prompt(
    database_schema: List[TableWithFieldDescriptions], prompt_type: str
) -> str:
    """
    Format the database schema for inclusion in the prompt.

    Args:
        database_schema: Database schema information
        prompt_type: Either "short" or "long" for description detail level

    Returns:
        Formatted schema string
    """
    schema_lines = []

    for table in database_schema:
        table_name = table["table_name"]
        schema_lines.append(f"\nTable: {table_name}")
        schema_lines.append("Columns:")

        for col_name, col_info in table["columns"].items():
            if prompt_type == "short":
                # Short format: use short description
                description = col_info["short_description"]
                schema_lines.append(f"  - {col_name}: {description}")
            else:
                # Long format: use long description
                description = col_info["long_description"]
                schema_lines.append(f"  - {col_name}: {description}")

    return "\n".join(schema_lines)
