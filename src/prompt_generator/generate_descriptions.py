from typing import List, Dict, Tuple

try:
    from typing import TypedDict
except ImportError:
    from typing_extensions import TypedDict
import asyncio
import random
import json
from pathlib import Path
from src.prompt_generator.schema_retriever import DatabaseSchema
from src.prompt_generator.structural_profile_representation import (
    NLTableProfile,
    TableWithProfiling,
)
from pydantic import BaseModel, Field
from src.prompt_generator.utils.run_llm_queue import (
    run_llm_queue,
    RateLimitExceededError,
)
from src.prompt_generator.utils.gemini_client import get_gemini_client


class FieldDescription(BaseModel):
    description: str = Field(
        description="A concise (1–2 sentence) summary of this column's contents and real‐world meaning"
    )
    important_details: str = Field(
        description="A brief list or sentence of the most critical profile facts that would help someone craft correct SQL literals"
    )


class ColumnDescription(TypedDict):
    short_description: str
    long_description: str


class TableWithFieldDescriptions(TypedDict):
    """Table profile with enhanced dict-based column descriptions"""

    table_name: str
    columns: Dict[str, ColumnDescription]


async def generate_descriptions(
    nl_table_profiles: List[NLTableProfile], db_id: str, use_cache: bool = False
) -> List[TableWithFieldDescriptions]:
    """
    Generate descriptions for all database tables.

    Args:
        nl_table_profiles: List of table profiles with structural column descriptions
        db_path: Path to the database file (used for cache naming)
        use_cache: Whether to use caching (default: False)

    Returns:
        List of table profiles with enhanced column descriptions containing short and long descriptions
    """

    # Create cache directory if it doesn't exist
    cache_dir = Path("src/prompt_generator/cache/description-info")
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Cache file path
    cache_file = cache_dir / f"{db_id}.json"

    # If using cache and cache file exists, load and return cached data
    if use_cache and cache_file.exists():
        try:
            with open(cache_file, "r") as f:
                cached_data = json.load(f)
            return cached_data
        except (json.JSONDecodeError, IOError) as e:
            print(f"Warning: Could not load cache file {cache_file}: {e}")
            # Continue with description generation if cache loading fails

    # Generate all prompts with identifiers for proper mapping
    prompts_with_metadata = []

    for table_idx, nl_table_profile in enumerate(nl_table_profiles):
        table_name = nl_table_profile["table_name"]
        column_names = list(nl_table_profile["columns"].keys())

        # Generate prompts for selected fields
        for field_name in column_names:
            prompt = _generate_prompt(nl_table_profile, field_name)
            # Create a unique identifier for this prompt
            metadata = {
                "table_idx": table_idx,
                "field_name": field_name,
                "table_name": table_name,
                "prompt": prompt,
            }
            prompts_with_metadata.append(metadata)

    # Generate all field descriptions with proper mapping
    field_descriptions_map = await _generate_field_descriptions_with_mapping(
        prompts_with_metadata
    )

    # Distribute results back to tables
    results = []
    for table_idx, nl_table_profile in enumerate(nl_table_profiles):
        table_name = nl_table_profile["table_name"]
        column_names = list(nl_table_profile["columns"].keys())

        # Create enhanced column descriptions
        enhanced_columns: Dict[str, ColumnDescription] = {}

        # Find all results for this table using the mapping
        for field_name in column_names:
            key = (table_idx, field_name)
            if key in field_descriptions_map:
                field_desc = field_descriptions_map[key]
                enhanced_columns[field_name] = ColumnDescription(
                    short_description=field_desc.description,
                    long_description=f"{field_desc.description} {field_desc.important_details}",
                )
            else:
                print(
                    f"SOMETHING WENT WRONG: No description for {field_name} in {table_name}"
                )
                original_desc = nl_table_profile["columns"][field_name]
                enhanced_columns[field_name] = ColumnDescription(
                    short_description=(
                        original_desc[:100] + "..."
                        if len(original_desc) > 100
                        else original_desc
                    ),
                    long_description=original_desc,
                )

        results.append(
            TableWithFieldDescriptions(table_name=table_name, columns=enhanced_columns)
        )

    # Save results to cache
    try:
        with open(cache_file, "w") as f:
            json.dump(results, f, indent=2, default=str)
    except IOError as e:
        print(f"Warning: Could not save cache file {cache_file}: {e}")

    return results


async def _generate_field_descriptions_with_mapping(
    prompts_with_metadata: List[Dict],
) -> Dict[Tuple[int, str], FieldDescription]:
    """
    Generate field descriptions using LLM with proper mapping preservation.

    Args:
        prompts_with_metadata: List of prompt metadata dictionaries

    Returns:
        Dictionary mapping (table_idx, field_name) to FieldDescription
    """
    client = get_gemini_client()

    # Create mapping from prompt to metadata
    prompt_to_metadata = {}
    prompts = []
    for metadata in prompts_with_metadata:
        prompt = metadata["prompt"]
        prompts.append(prompt)
        prompt_to_metadata[prompt] = metadata

    async def my_task(prompt: str):
        # Run the synchronous Gemini call in a thread pool to avoid blocking the event loop
        response = await asyncio.to_thread(
            client.models.generate_content,
            model="gemini-2.5-flash",
            contents=prompt,
            config={
                "response_mime_type": "application/json",
                "response_schema": FieldDescription,
            },
        )

        # parse response and return with prompt for mapping
        field_description = FieldDescription.model_validate_json(response.text or "")
        return (prompt, field_description)

    results, errors = await run_llm_queue(
        task_func=my_task,
        items=prompts,
        concurrency=100,
        max_retries=3,
        rate_limit_pause=60.0,
    )

    # Handle errors by logging them
    if errors:
        print(
            f"Warning: {len(errors)} errors occurred during field description generation"
        )
        for error in errors:
            print(f"Error: {error}")

    # Build the final mapping from results
    field_descriptions_map = {}
    for prompt, field_desc in results:
        if prompt in prompt_to_metadata:
            metadata = prompt_to_metadata[prompt]
            key = (metadata["table_idx"], metadata["field_name"])
            field_descriptions_map[key] = field_desc

    return field_descriptions_map


def _generate_prompt(nl_table_profile: NLTableProfile, field_name: str) -> str:
    """
    Generate a prompt for describing a database field.

    Args:
        nl_table_profile: The natural language table profile containing all table information
        field_name: The name of the column to describe

    Returns:
        A formatted prompt string for generating field descriptions
    """
    table_name = nl_table_profile["table_name"]
    column_names = list(nl_table_profile["columns"].keys())
    other_fields = [col for col in column_names if col != field_name]
    column_profile = nl_table_profile["columns"][field_name]

    other_fields_str = ", ".join([f'"{field}"' for field in other_fields])

    prompt = f"""# TASK:
You are an expert at summarizing database fields in plain English.

Inputs:
• Field metadata: "{field_name}"
• Table name: "{table_name}"
• Other fields in this table: {other_fields_str}
• English‐language profile:
  {column_profile}

Task:
Provide a concise description of this column's contents and real‐world meaning, along with the most critical profile facts (e.g. format rules, distinctness, example values) that would help someone craft correct SQL literals. Focus on the most important details rather than repeating every statistic.

# EXAMPLES:

Example 1
Inputs:

Field metadata: "Id"

Table name: "postLinks"

Other fields in this table: "CreationDate", "PostId", "RelatedPostId", "LinkTypeId"

English-language profile:
Id - (INTEGER) - PRIMARY KEY. There are no NULL values in this column. All values are unique. Values range from '108' to '3356789'. Values are always 3 characters long. Every value is numeric. Common prefixes include '225', '289', '283'.

{{
"description": "The Id column gives each post-to-post link a unique integer identifier.",
"important_details": "No NULLs; unique integers ranging from 108 to 3,356,789; numeric only."
}}

Example 2
Inputs:

Field metadata: "LinkTypeId"

Table name: "postLinks"

Other fields in this table: "Id", "CreationDate", "PostId", "RelatedPostId"

English-language profile:
LinkTypeId - (INTEGER). There are no NULL values in this column. This column behaves like a Boolean flag with values {1, 3}. Values range from '1' to '3'. Values include 1, 3. Values are always 1 characters long. Every value is numeric.

{{
"description": "The LinkTypeId column indicates the type of relationship between two posts (e.g., 1 = related, 3 = duplicate).",
"important_details": "No NULLs; only the integers 1 or 3 appear; one-digit numeric flag."
}}

Example 3
Inputs:

Field metadata: "Body"

Table name: "posts"

Other fields in this table: "Id", "Title", "Tags", "Score", "OwnerUserId"

English-language profile:
Body - (TEXT). 220 NULL values out of 91 966 records. There are 91 732 distinct values. Lengths range from 129 to 1 374 characters (avg 1 128.2). Common prefixes include '<p>', '<bl', '<ol'.

{{
"description": "The Body column stores the full HTML content of each post.",
"important_details": "220 NULLs (≈0.2 %); text length 129–1 374 chars, usually starts with an HTML tag like <p>."
}}

Example 4
Inputs:

Field metadata: "AcceptedAnswerId"

Table name: "posts"

Other fields in this table: "Id", "PostTypeId", "Score", "ParentId"

English-language profile:
AcceptedAnswerId - (INTEGER). 77 269 NULL values out of 91 966 records. All values are unique. Values range from '5' to '115345'. Common values include 115345, 115344, 115338, 115337. Values are always 6 characters long. Every value is numeric. Common prefixes include '104', '108', '103'.

{{
"description": "The AcceptedAnswerId column stores the Id of the post that was accepted as the answer to a question.",
"important_details": "≈84 % NULL; when present, unique integers 5–115 345 referencing posts.Id."
}}

Example 5
Inputs:

Field metadata: "Tags"

Table name: "posts"

Other fields in this table: "Id", "Title", "Body", "PostTypeId"

English-language profile:
Tags - (TEXT). 49 054 NULL values out of 91 966 records. There are 28 528 distinct values. Lengths range from 3 to 20 characters (avg 36.3). Common prefixes include '<r>', '<re', '<ma'.

{{  
"description": "The Tags column stores one or more topic tags for a post, each surrounded by angle brackets.",
"important_details": "≈53 % NULL; distinct tag strings, 3–20 chars; examples include '<reactjs>', '<machine-learning>'."
}}

# CHECKLIST:
Description field should include:

- [ ] A brief, one- or two-sentence statement.

- [ ] The real-world meaning or role of the column (what concept it encodes).

- [ ] A nod to its context (mention the table or how it relates to other fields when helpful).

- [ ] The core data format if it's essential for interpretation (e.g. "stores dates in ISO YYYY-MM-DD" or "14-digit numeric codes").

- [ ] Avoid raw statistics or long lists—focus on semantics and format.

Important_details field should include:

- [ ] Nullability: number or percentage of NULLs vs. non-NULLs.

- [ ] Cardinality: count of distinct values (or note "all values unique").

- [ ] Value range: minimum and maximum literal examples.

- [ ] Format constraints: fixed lengths, numeric vs. alphabetic, JSON vs. text, pattern rules.

- [ ] Key information: primary/foreign key status or boolean-flag behavior.

- [ ] Representative examples: a small set of most common values or prefixes.

- [ ] Anything that directly guides correct SQL literals (e.g. quoting rules, date formats, allowed set of values).

- [ ] Keep it to the handful of facts most likely to prevent errors—do not reproduce every statistic.
"""

    return prompt
