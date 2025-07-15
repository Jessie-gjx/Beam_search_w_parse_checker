import random
from typing import Dict, List, Literal
from pydantic import BaseModel
from src.prompt_generator.structural_profile_representation import NLTableProfile
from src.prompt_generator.generate_descriptions import TableWithFieldDescriptions
from src.prompt_generator.identify_ambiguities import UnionedAmbiguityAnalysis
from src.prompt_generator.question_interpreter import QuestionInterpretationResults
from src.prompt_generator.schema_linker import UnionedRelevantSchema

MAX_AMBIGUITIES_TO_SHOW = 3
MAX_INTERPRETATIONS_TO_SHOW = 3


class PromptConfig(BaseModel):
    description: Literal["none", "short", "long", "full"]
    identified_ambiguities: bool
    ambiguity_interpretations: bool
    oracle: Literal["none", "masked", "unmasked"]


def generate_prompt(
    nl_profile: List[NLTableProfile],
    db_descriptions: List[TableWithFieldDescriptions],
    ambiguity_results: UnionedAmbiguityAnalysis,
    question_interpretations: QuestionInterpretationResults,
    schema_linking_results: UnionedRelevantSchema,
    prompt_config: PromptConfig,
    nl_query: str,
    oracle: str,
    masked_oracle: str | None = None,
) -> str:
    """
    Constructs a single, structured prompt for the LLM with a randomized schema order.

    Args:
        nl_profile: List of table profiles with structural column descriptions
        db_descriptions: List of table descriptions with field information
        ambiguity_results: Results from ambiguity identification
        question_interpretations: Results from question interpretation
        schema_linking_results: Results from schema linking
        prompt_config: Configuration for prompt generation
        nl_query: The natural language query to convert to SQL
        masked_oracle: The masked oracle string, if applicable

    Returns:
        A formatted prompt string for the LLM
    """
    # Build the prompt sections
    prompt = """ # SYSTEM:
You are a data science expert. Below, you are provided with a database schema, a natural
language question, and other accompanying information. Your task is to understand the schema and generate a valid SQL query to
answer the question.

# DATABASE ENGINE:
SQLite

"""

    # Add schema section
    prompt += _build_schema_section(
        nl_profile, db_descriptions, schema_linking_results, prompt_config
    )

    # Add ambiguities section if configured
    if prompt_config.identified_ambiguities:
        prompt += _build_ambiguities_section(ambiguity_results)

    # Add interpretations section if configured
    if prompt_config.ambiguity_interpretations:
        prompt += _build_interpretations_section(question_interpretations)

    # Add question
    prompt += f"""# QUESTION:
\"{nl_query}\""""

    # Add oracle/hint if configured
    if prompt_config.oracle == "masked" and masked_oracle:
        prompt += f"""

# HINT:
Here is a hint to help you write the SQL query:
{masked_oracle}
"""
    elif prompt_config.oracle == "unmasked" and oracle:
        prompt += f"""

# HINT:
Here is a hint to help you write the SQL query:
{oracle}
"""

    # Add instructions section
    prompt += _build_instructions_section(prompt_config)

    return prompt


def _build_schema_section(
    nl_profile: List[NLTableProfile],
    db_descriptions: List[TableWithFieldDescriptions],
    schema_linking_results: UnionedRelevantSchema,
    prompt_config: PromptConfig,
) -> str:
    """
    Builds the database schema section of the prompt.

    Args:
        nl_profile: List of table profiles with structural column descriptions
        db_descriptions: List of table descriptions with field information
        schema_linking_results: Results from schema linking
        prompt_config: Configuration for prompt generation

    Returns:
        Formatted schema section string
    """
    linked_schema = {
        mapping.table_name: mapping.relevant_columns
        for mapping in schema_linking_results.table_field_mappings
    }

    # Build description mappings for different modes
    long_descriptions = {}
    short_descriptions = {}
    for table_info in db_descriptions:
        for col_name, desc in table_info["columns"].items():
            key = f"{table_info['table_name']}.{col_name}"
            long_descriptions[key] = desc["long_description"]
            short_descriptions[key] = desc["short_description"]

    # Build nl_profile mapping for full mode
    nl_profile_descriptions = {}
    for table_profile in nl_profile:
        for col_name, col_description in table_profile["columns"].items():
            key = f"{table_profile['table_name']}.{col_name}"
            nl_profile_descriptions[key] = col_description

    shuffled_schema = _shuffle_schema(linked_schema)

    schema_section = """# DATABASE SCHEMA:
Below is the relevant schema, including table names, column names, and descriptions for each column.

"""

    for table, columns in shuffled_schema.items():
        schema_section += f"Table: {table}\n"
        schema_section += "Columns:\n"
        for column in columns:
            description_key = f"{table}.{column}"

            if prompt_config.description == "none":
                schema_section += f"  - {column}\n"
            elif prompt_config.description == "short":
                description = short_descriptions.get(
                    description_key, "No description available."
                )
                schema_section += f"  - {column}: {description}\n"
            elif prompt_config.description == "long":
                description = long_descriptions.get(
                    description_key, "No description available."
                )
                schema_section += f"  - {column}: {description}\n"
            elif prompt_config.description == "full":
                short_desc = short_descriptions.get(
                    description_key, "No description available."
                )
                nl_profile_desc = nl_profile_descriptions.get(
                    description_key, "No profile available."
                )
                schema_section += (
                    f"  - {column}: {short_desc} (Profile: {nl_profile_desc})\n"
                )
            else:
                # Default to long description for unknown modes
                description = long_descriptions.get(
                    description_key, "No description available."
                )
                schema_section += f"  - {column}: {description}\n"
        schema_section += "\n"

    return schema_section


def _build_ambiguities_section(ambiguity_results: UnionedAmbiguityAnalysis) -> str:
    """
    Builds the potential ambiguities section of the prompt.

    Args:
        ambiguity_results: Results from ambiguity identification

    Returns:
        Formatted ambiguities section string, or empty string if no ambiguities
    """
    if not ambiguity_results.has_ambiguities:
        return ""

    top_ambiguities = sorted(
        ambiguity_results.identified_ambiguities,
        key=lambda x: x.confidence_score,
        reverse=True,
    )[:MAX_AMBIGUITIES_TO_SHOW]

    if not top_ambiguities:
        return ""

    ambiguities_section = """# POTENTIAL AMBIGUITIES:
Consider this possible point of ambiguity with user input:

"""

    for i, ambiguity in enumerate(top_ambiguities, 1):
        ambiguities_section += f"{i}. {ambiguity.description}\n"

    ambiguities_section += "\n"
    return ambiguities_section


def _build_interpretations_section(
    question_interpretations: QuestionInterpretationResults,
) -> str:
    """
    Builds the alternative interpretations section of the prompt.

    Args:
        question_interpretations: Results from question interpretation

    Returns:
        Formatted interpretations section string, or empty string if no interpretations
    """
    if not question_interpretations.interpretations:
        return ""

    top_interpretations = sorted(
        question_interpretations.interpretations,
        key=lambda x: x.confidence_score,
        reverse=True,
    )[:MAX_INTERPRETATIONS_TO_SHOW]

    if not top_interpretations:
        return ""

    num_interpretations = len(top_interpretations)
    interpretations_section = f"""# ALTERNATIVE INTERPRETATIONS:
There are {num_interpretations} different reasonable interpretations of the question:

"""

    for i, interpretation in enumerate(top_interpretations, 1):
        interpretations_section += f"{i}. {interpretation.interpreted_question}\n"

    interpretations_section += "\n"
    return interpretations_section


def _build_instructions_section(prompt_config: PromptConfig) -> str:
    """
    Builds the instructions section of the prompt.

    Args:
        prompt_config: Configuration for prompt generation

    Returns:
        Formatted instructions section string
    """
    instructions_section = """

# INSTRUCTIONS:
1.  Analyze the schema and the question carefully.
2.  Before generating the final SQL query, please think through the steps of how to write the
query"""

    # Add additional instruction for masked oracle
    if prompt_config.oracle == "masked":
        instructions_section += """
3.  Note that the hint above contains masked values represented by [...] - these indicate where specific values should be filled in based on the question and schema."""
        instructions_section += """
4.  Write a single, executable SQL query that directly answers the question.
5.  Do not add any explanations or comments to the query.
6.  Ensure the query is syntactically correct for a standard SQL database."""
    else:
        instructions_section += """
3.  Write a single, executable SQL query that directly answers the question.
4.  Do not add any explanations or comments to the query.
5.  Ensure the query is syntactically correct for a standard SQL database."""

    instructions_section += """

# OUTPUT FORMAT:
Please provide a detailed chain-of-thought reasoning process and include your thought
process within ‘<think>‘ tags. Your final answer should be enclosed within ‘<answer>‘ tags.

Ensure that your SQL query follows the correct syntax and is formatted as follows:

```sql
– Your SQL query here
```

# EXAMPLE OUTPUT FORMAT:
<think> Step-by-step reasoning, including self-reflection and corrections if necessary.
[Limited by 4K tokens] </think>
<answer> Summary of the thought process leading to the final SQL query. [Limited by 1K
tokens]

```sql
Correct SQL query here
```
</answer>

Assistant:
Let me solve this step by step.
<think>
"""

    return instructions_section


def _shuffle_schema(linked_schema: Dict[str, List[str]]) -> Dict[str, List[str]]:
    """
    Shuffles the order of tables and the columns within each table.

    Args:
        linked_schema: Dictionary mapping table names to lists of column names

    Returns:
        Dictionary with shuffled table order and shuffled column order within each table
    """
    # Shuffle the order of tables
    shuffled_tables = list(linked_schema.items())
    random.shuffle(shuffled_tables)

    shuffled_schema = {}
    for table, columns in shuffled_tables:
        # Shuffle the order of columns within each table
        shuffled_columns = columns.copy()
        random.shuffle(shuffled_columns)
        shuffled_schema[table] = shuffled_columns

    return shuffled_schema
