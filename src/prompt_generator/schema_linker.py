from typing import List, Dict, Set
import asyncio
import json
import random
import copy
from pathlib import Path
from pydantic import BaseModel, Field
from src.prompt_generator.generate_descriptions import TableWithFieldDescriptions
from src.prompt_generator.question_interpreter import QuestionInterpretationResults
from src.prompt_generator.utils.run_llm_queue import run_llm_queue
from src.prompt_generator.utils.gemini_client import get_gemini_client


class TableFieldMapping(BaseModel):
    table_name: str = Field(description="Name of the table")
    relevant_columns: List[str] = Field(
        description="List of relevant column names for this table"
    )


class RelevantSchema(BaseModel):
    relevant_tables: List[str] = Field(
        description="List of table names that are relevant for answering the user's question"
    )
    table_field_mappings: List[TableFieldMapping] = Field(
        description="List of table-field mappings showing which columns are relevant for each table"
    )
    reasoning: str = Field(
        description="Brief explanation of why these tables and fields are relevant for the user's question"
    )


class UnionedRelevantSchema(BaseModel):
    relevant_tables: List[str] = Field(
        description="List of table names that are relevant for answering the user's question"
    )
    table_field_mappings: List[TableFieldMapping] = Field(
        description="List of table-field mappings showing which columns are relevant for each table"
    )
    reasoning: List[str] = Field(
        description="List of reasoning explanations from all LLM attempts for why these tables and fields are relevant"
    )


async def schema_linker(
    question_interpretations: QuestionInterpretationResults,
    database_schema: List[TableWithFieldDescriptions],
    question_id: str | None = None,
    use_cache: bool = False,
) -> UnionedRelevantSchema:
    """
    Identify relevant tables and fields from database schema for different question interpretations.

    Args:
        question_interpretations: Results from question interpretation containing up to 5 interpretations
        database_schema: List of table descriptions with field information
        question_id: Unique identifier for the question (used as cache key)
        use_cache: Whether to use cached results if available

    Returns:
        Single UnionedRelevantSchema object representing the union of up to 12 different LLM attempts
        (1 short + 1 long description prompt for the original question + each question interpretation)
    """

    # Create cache directory if it doesn't exist
    cache_dir = Path("src/prompt_generator/cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Cache file path
    cache_file = cache_dir / "schema_linking.json"

    # If using cache and question_id is provided, try to load cached result
    if use_cache and question_id:
        try:
            if cache_file.exists():
                with open(cache_file, "r") as f:
                    cached_data = json.load(f)

                # Check if this question_id exists in the cache
                if question_id in cached_data:
                    # Convert cached dict back to UnionedRelevantSchema
                    return UnionedRelevantSchema.model_validate(
                        cached_data[question_id]
                    )
        except (json.JSONDecodeError, IOError) as e:
            print(f"Warning: Could not load cache file {cache_file}: {e}")
            # Continue with analysis if cache loading fails

    # Generate prompts for each question interpretation: 1 short + 1 long for each
    prompts = []

    # Always include the original question, plus any interpretations
    questions_to_process = []

    # Always start with the original question
    questions_to_process.append(question_interpretations.original_question)

    # Add any interpretations on top of the original question
    if question_interpretations.interpretations:
        for interpretation in question_interpretations.interpretations:
            questions_to_process.append(interpretation.interpreted_question)

    # Generate prompts for each question (up to 12 total: original question + max 5 interpretations = 6 questions * 2 prompt types)
    for question in questions_to_process:
        # Generate short description prompt with randomized order
        randomized_schema = _randomize_schema_order(database_schema)
        short_prompt = _generate_schema_linking_prompt(
            "short", question, randomized_schema
        )
        prompts.append(short_prompt)

        # Generate long description prompt with randomized order
        randomized_schema = _randomize_schema_order(database_schema)
        long_prompt = _generate_schema_linking_prompt(
            "long", question, randomized_schema
        )
        prompts.append(long_prompt)

    # Use run_llm_queue to process all prompts
    results = await _process_schema_linking_prompts(prompts)

    # Union all results into a single RelevantSchema
    unioned_result = _union_schema_results(results)

    # Save to cache if question_id is provided
    if question_id:
        try:
            # Load existing cache or create empty dict
            cached_data = {}
            if cache_file.exists():
                with open(cache_file, "r") as f:
                    cached_data = json.load(f)

            # Add new result to cache
            cached_data[question_id] = unioned_result.model_dump()

            # Save updated cache
            with open(cache_file, "w") as f:
                json.dump(cached_data, f, indent=2, default=str)

            print(f"Cached schema linking for question_id: {question_id}")
        except IOError as e:
            print(f"Warning: Could not save cache file {cache_file}: {e}")

    return unioned_result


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


def _union_schema_results(results: List[RelevantSchema]) -> UnionedRelevantSchema:
    """
    Union multiple RelevantSchema results into a single result.

    Args:
        results: List of RelevantSchema objects from different LLM attempts

    Returns:
        Single UnionedRelevantSchema representing the union of all results
    """
    if not results:
        return UnionedRelevantSchema(
            relevant_tables=[], table_field_mappings=[], reasoning=[]
        )

    # Collect all unique tables
    all_tables = set()
    for result in results:
        all_tables.update(result.relevant_tables)

    # Collect all columns for each table
    table_columns = {}
    for result in results:
        for mapping in result.table_field_mappings:
            table_name = mapping.table_name
            if table_name not in table_columns:
                table_columns[table_name] = set()
            table_columns[table_name].update(mapping.relevant_columns)

    # Create unified table field mappings
    unified_mappings = []
    for table_name in sorted(all_tables):
        if table_name in table_columns:
            unified_mappings.append(
                TableFieldMapping(
                    table_name=table_name,
                    relevant_columns=sorted(list(table_columns[table_name])),
                )
            )
        else:
            # Table was mentioned but no specific columns were identified
            unified_mappings.append(
                TableFieldMapping(table_name=table_name, relevant_columns=[])
            )

    # Collect all reasoning
    all_reasoning = []
    for i, result in enumerate(results, 1):
        all_reasoning.append(f"Attempt {i}: {result.reasoning}")

    return UnionedRelevantSchema(
        relevant_tables=sorted(list(all_tables)),
        table_field_mappings=unified_mappings,
        reasoning=all_reasoning,
    )


async def _process_schema_linking_prompts(prompts: List[str]) -> List[RelevantSchema]:
    """
    Process schema linking prompts using LLM.

    Args:
        prompts: List of prompts for schema linking

    Returns:
        List of RelevantSchema objects
    """
    client = get_gemini_client()

    async def schema_linking_task(prompt: str):
        # Run the synchronous Gemini call in a thread pool to avoid blocking the event loop
        try:
            response = await asyncio.to_thread(
                client.models.generate_content,
                model="gemini-2.5-flash",
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_schema": RelevantSchema,
                    "temperature": 1.25,
                    "top_p": 0.9,
                },
            )
        except Exception as e:
            print(f"Error: {e}")
            return None

        # Parse response
        relevant_schema = RelevantSchema.model_validate_json(response.text or "")
        return relevant_schema

    results, errors = await run_llm_queue(
        task_func=schema_linking_task,
        items=prompts,
        concurrency=100,
        max_retries=3,
        rate_limit_pause=60.0,
    )

    # Handle errors by logging them
    if errors:
        print(f"Warning: {len(errors)} errors occurred during schema linking")
        for error in errors:
            print(f"Error: An error has occured")

    return results


def _generate_schema_linking_prompt(
    prompt_type: str,
    user_question: str,
    database_schema: List[TableWithFieldDescriptions],
) -> str:
    """
    Generate a prompt for schema linking with specified description type.

    Args:
        prompt_type: Either "short" or "long" to determine description level
        user_question: User's natural language question
        database_schema: Database schema information

    Returns:
        Formatted prompt string
    """

    # Build schema representation based on prompt type
    schema_text = ""
    for table in database_schema:
        table_name = table["table_name"]
        schema_text += f"\nTable: {table_name}\n"
        schema_text += "Columns:\n"

        for column_name, column_desc in table["columns"].items():
            if prompt_type == "short":
                schema_text += (
                    f"  - {column_name}: {column_desc['short_description']}\n"
                )
            else:  # long description
                schema_text += (
                    f"  - {column_name}: {column_desc['short_description']}\n"
                )
                schema_text += f"    Details: {column_desc['long_description']}\n"

    prompt = f"""TASK: Identify Relevant Database Schema Elements

You are an expert at analyzing natural language questions and identifying which database tables and columns are needed to write a SQL query that answers the question.

USER QUESTION:
{user_question}

DATABASE SCHEMA:
{schema_text}

INSTRUCTIONS:
Analyze the user's question and identify:
1. Which tables contain data relevant to answering the question  
2. Which specific columns from those tables are needed  
3. Consider relationships between tables that might be needed for joins  

Focus on:
- Tables that contain the main entities mentioned in the question  
- Columns that contain the specific data being requested  
- Foreign key relationships that connect relevant tables  
- Filtering conditions that might be needed  

**Recall-first guidance**  
- Err on the side of **inclusion**: when uncertain, include the table/column.  
- Note any such uncertainty in the `reasoning` field.  

EXAMPLES:

Example Question: "What are the names of students who scored above 90 in mathematics?"
Response:
{{
  "relevant_tables": ["students", "grades"],
  "table_field_mappings": [
    {{
      "table_name": "students",
      "relevant_columns": ["student_id", "name"]
    }},
    {{
      "table_name": "grades", 
      "relevant_columns": ["student_id", "subject", "score"]
    }}
  ],
  "reasoning": "Need students table for names, grades table for scores, join on student_id, filter subject='mathematics' and score>90"
}}

Example Question: "How many orders were placed in 2023?"
Response:
{{
  "relevant_tables": ["orders"],
  "table_field_mappings": [
    {{
      "table_name": "orders",
      "relevant_columns": ["order_id", "order_date"]
    }}
  ],
  "reasoning": "Only need orders table to count records and filter by year 2023 using order_date"
}}
"""

    return prompt
