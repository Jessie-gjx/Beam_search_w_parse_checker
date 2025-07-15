from typing import List, Dict, Any
import asyncio
import json
import os
from datetime import datetime
from pathlib import Path
from pydantic import BaseModel, Field
from src.prompt_generator.generate_descriptions import TableWithFieldDescriptions
from src.prompt_generator.identify_ambiguities import UnionedAmbiguityAnalysis
from src.prompt_generator.utils.run_llm_queue import run_llm_queue
from src.prompt_generator.utils.gemini_client import get_gemini_client


class QuestionInterpretation(BaseModel):
    interpreted_question: str = Field(
        description="A more specific version of the original question that resolves ambiguities"
    )
    reasoning: str = Field(
        description="Explanation of how this interpretation resolves the identified ambiguities"
    )
    confidence_score: float = Field(
        description="Confidence that this interpretation reflects the user's likely intent (0-1)",
        ge=0,
        le=1,
    )


class QuestionInterpretationLLMResponse(BaseModel):
    """Model for LLM response without metadata field to avoid Gemini API issues"""

    original_question: str = Field(description="The original user question")
    interpretations: List[QuestionInterpretation] = Field(
        description="List of up to 5 reasonable interpretations"
    )
    overall_reasoning: str = Field(
        description="General explanation of the interpretation process"
    )


class QuestionInterpretationResults(BaseModel):
    original_question: str = Field(description="The original user question")
    interpretations: List[QuestionInterpretation] = Field(
        description="List of up to 5 reasonable interpretations"
    )
    overall_reasoning: str = Field(
        description="General explanation of the interpretation process"
    )
    metadata: Dict[str, Any] = Field(
        description="Metadata about the interpretation process"
    )


async def generate_question_interpretations(
    original_question: str,
    ambiguity_analysis: UnionedAmbiguityAnalysis,
    database_schema: List[TableWithFieldDescriptions],
    db_id: str,
    question_id: str | None = None,
    use_cache: bool = False,
) -> QuestionInterpretationResults:
    """
    Generate reasonable, more specific interpretations of a question based on identified ambiguities.

    Args:
        original_question: The original user question
        ambiguity_analysis: Results from ambiguity identification
        database_schema: Database schema with descriptions
        db_id: Database identifier for saving results
        question_id: Unique identifier for the question (used as cache key)
        use_cache: Whether to use cached results if available

    Returns:
        QuestionInterpretationResults containing up to 5 reasonable interpretations
    """

    # Create cache directory if it doesn't exist
    cache_dir = Path("src/prompt_generator/cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Cache file path
    cache_file = cache_dir / "question_interpretations.json"

    # If using cache and question_id is provided, try to load cached result
    if use_cache and question_id:
        try:
            if cache_file.exists():
                with open(cache_file, "r") as f:
                    cached_data = json.load(f)

                # Check if this question_id exists in the cache
                if question_id in cached_data:
                    # Convert cached dict back to QuestionInterpretationResults
                    return QuestionInterpretationResults.model_validate(
                        cached_data[question_id]
                    )
        except (json.JSONDecodeError, IOError) as e:
            print(f"Warning: Could not load cache file {cache_file}: {e}")
            # Continue with analysis if cache loading fails

    # Generate the interpretation prompt
    prompt = _generate_interpretation_prompt(
        original_question, ambiguity_analysis, database_schema
    )

    # Process through LLM (single prompt)
    result = await _process_interpretation_prompt(prompt, original_question)

    # Save to cache if question_id is provided
    if question_id:
        try:
            # Load existing cache or create empty dict
            cached_data = {}
            if cache_file.exists():
                with open(cache_file, "r") as f:
                    cached_data = json.load(f)

            # Add new result to cache
            cached_data[question_id] = result.model_dump()

            # Save updated cache
            with open(cache_file, "w") as f:
                json.dump(cached_data, f, indent=2, default=str)

            print(f"Cached question interpretations for question_id: {question_id}")
        except IOError as e:
            print(f"Warning: Could not save cache file {cache_file}: {e}")

    return result


def _generate_interpretation_prompt(
    original_question: str,
    ambiguity_analysis: UnionedAmbiguityAnalysis,
    database_schema: List[TableWithFieldDescriptions],
) -> str:
    """
    Generate a prompt for creating question interpretations.

    Args:
        original_question: The original user question
        ambiguity_analysis: Identified ambiguities
        database_schema: Database schema information

    Returns:
        Formatted prompt string for LLM
    """

    # Format database schema (using long descriptions)
    schema_text = _format_schema_for_prompt(database_schema)

    # Format ambiguities
    ambiguities_text = _format_ambiguities_for_prompt(ambiguity_analysis)

    prompt = f"""You are an expert at clarifying ambiguous database questions. Your task is to generate reasonable, more specific interpretations of a user's question based on identified ambiguities.

**Original Question:** "{original_question}"

**Database Schema:**
{schema_text}

**Identified Ambiguities:**
{ambiguities_text}

**Task:** Generate up to 5 reasonable interpretations of the original question. Each interpretation should:
1. Be more specific than the original question
2. Resolve one or more of the identified ambiguities
3. Use actual column names and specific values from the database schema
4. Represent a plausible understanding of what the user likely meant
5. Be written as a clear, answerable question

**Important Guidelines:**
- Focus on REASONABLE interpretations - what the user likely intended
- Ignore technically possible but unlikely interpretations
- Use specific column names, table names, and realistic value constraints
- Make assumptions that are sensible given the database context
- Each interpretation should resolve different combinations of ambiguities

**Example of specificity:**
- Original: "How many boys like fun toys?"
- Interpretation: "How many customers with gender='M' have purchased toys with average_rating > 4.0?"

For each interpretation, provide:
- The specific question text
- Reasoning explaining how it resolves ambiguities
- Confidence score (0-1) for how likely this matches user intent

Provide your response in the requested JSON format."""

    return prompt


def _format_schema_for_prompt(database_schema: List[TableWithFieldDescriptions]) -> str:
    """
    Format the database schema for the prompt (using long descriptions).

    Args:
        database_schema: Database schema information

    Returns:
        Formatted schema string
    """
    schema_lines = []

    for table in database_schema:
        table_name = table["table_name"]
        schema_lines.append(f"\nTable: {table_name}")
        schema_lines.append("Columns:")

        for col_name, col_info in table["columns"].items():
            # Always use long description for interpretations
            description = col_info["long_description"]
            schema_lines.append(f"  - {col_name}: {description}")

    return "\n".join(schema_lines)


def _format_ambiguities_for_prompt(ambiguity_analysis: UnionedAmbiguityAnalysis) -> str:
    """
    Format the ambiguity analysis for the prompt.

    Args:
        ambiguity_analysis: Results from ambiguity identification

    Returns:
        Formatted ambiguities string
    """
    if not ambiguity_analysis.has_ambiguities:
        return "No specific ambiguities were identified."

    ambiguity_lines = []

    # Group ambiguities by type
    by_type = {}
    for amb in ambiguity_analysis.identified_ambiguities:
        if amb.ambiguity_type not in by_type:
            by_type[amb.ambiguity_type] = []
        by_type[amb.ambiguity_type].append(amb)

    # Format each type
    for amb_type, ambiguities in by_type.items():
        ambiguity_lines.append(f"\n{amb_type}:")
        for amb in ambiguities:
            ambiguity_lines.append(f"  - {amb.description}")
            if amb.affected_entities:
                ambiguity_lines.append(
                    f"    Affected: {', '.join(amb.affected_entities)}"
                )
            if amb.potential_interpretations:
                ambiguity_lines.append(
                    f"    Potential meanings: {', '.join(amb.potential_interpretations[:2])}"
                )

    return "\n".join(ambiguity_lines)


async def _process_interpretation_prompt(
    prompt: str, original_question: str
) -> QuestionInterpretationResults:
    """
    Process the interpretation prompt through LLM.

    Args:
        prompt: The interpretation prompt
        original_question: Original user question

    Returns:
        QuestionInterpretationResults object
    """
    client = get_gemini_client()

    async def interpretation_task():
        try:
            response = await asyncio.to_thread(
                client.models.generate_content,
                model="gemini-2.5-flash",
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_schema": QuestionInterpretationLLMResponse,  # Use the version without metadata
                    "temperature": 0.7,  # Lower temperature for more focused interpretations
                    "top_p": 0.8,
                },
            )

            # Parse response
            llm_response = QuestionInterpretationLLMResponse.model_validate_json(
                response.text or ""
            )

            # Convert to full result with metadata
            result = QuestionInterpretationResults(
                original_question=llm_response.original_question,
                interpretations=llm_response.interpretations,
                overall_reasoning=llm_response.overall_reasoning,
                metadata={},  # Will be filled below
            )

            return result

        except Exception as e:
            print(f"Error in question interpretation: {e}")
            # Return default result on error
            return QuestionInterpretationResults(
                original_question=original_question,
                interpretations=[],
                overall_reasoning=f"Error occurred during interpretation: {str(e)}",
                metadata={"error": True, "error_message": str(e)},
            )

    # Run the task
    result = await interpretation_task()

    # Add metadata
    result.metadata.update(
        {
            "total_interpretations": len(result.interpretations),
            "average_confidence": (
                sum(i.confidence_score for i in result.interpretations)
                / len(result.interpretations)
                if result.interpretations
                else 0.0
            ),
            "timestamp": datetime.now().isoformat(),
        }
    )

    return result
