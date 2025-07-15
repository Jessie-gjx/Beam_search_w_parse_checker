import os
import json
from typing import Dict, Any, Optional, Literal
from pydantic import BaseModel
from src.prompt_generator.generate_descriptions import generate_descriptions
from src.prompt_generator.mask_oracle import mask_oracle
from src.prompt_generator.profiling import profile_database
from src.prompt_generator.identify_ambiguities import (
    identify_ambiguities,
)
from src.prompt_generator.question_interpreter import (
    generate_question_interpretations,
)
from src.prompt_generator.schema_linker import schema_linker
from src.prompt_generator.schema_retriever import retrieve_schema
from src.prompt_generator.structural_profile_representation import (
    generate_database_description,
)
from src.prompt_generator.generate_prompt import generate_prompt, PromptConfig
from src.prompt_generator.utils.get_question_id import get_question_id


class GeneratePromptRequest(BaseModel):
    question: str
    oracle: str
    db_id: str
    prompt_config: PromptConfig


async def generate_prompt_pipeline(
    question: str, oracle: str, db_id: str, prompt_config: PromptConfig
) -> str:
    """
    Process a question and database ID through the complete pipeline to generate a prompt.

    Args:
        question: The natural language question to process
        db_id: The database identifier
        prompt_config: Configuration for prompt generation (currently unused, just printed)

    Returns:
        The generated prompt string ready for LLM input
    """
    print(f"Processing question: {question[:50]}...")
    print(f"Oracle: {oracle}")
    print(f"Database ID: {db_id}")

    question_id = get_question_id(question)
    print(f"Question ID: {question_id}")

    if prompt_config:
        print(f"Prompt config: {prompt_config}")

    print("Step 1: Retrieving schema...")
    db_schema = retrieve_schema(db_id)

    print("Step 2: Profiling database...")
    profiled_schema = profile_database(db_id, db_schema, use_cache=True)

    print("Step 3: Generating database description...")
    nl_profile = generate_database_description(profiled_schema)

    print("Step 4: Generating descriptions...")
    db_descriptions = await generate_descriptions(nl_profile, db_id, use_cache=True)

    print("Step 5: Identifying ambiguities...")
    ambiguity_results = await identify_ambiguities(
        question, db_descriptions, db_id, question_id, use_cache=True
    )

    print("Step 6: Generating question interpretations...")
    question_interpretations = await generate_question_interpretations(
        question, ambiguity_results, db_descriptions, db_id, question_id, use_cache=True
    )

    print("Step 7: Schema linking...")
    schema_linking_results = await schema_linker(
        question_interpretations, db_descriptions, question_id, use_cache=True
    )

    if prompt_config.oracle == "masked":
        print("Step 8: Masking oracle...")
        masked_oracle = await mask_oracle(question, oracle, question_id, use_cache=True)
    else:
        print("Step 8: Skipped, oracle is not masked...")

    print("Step 9: Generating prompt...")

    # Generate the final prompt using the updated function signature
    prompt = generate_prompt(
        nl_profile=nl_profile,
        db_descriptions=db_descriptions,
        ambiguity_results=ambiguity_results,
        question_interpretations=question_interpretations,
        schema_linking_results=schema_linking_results,
        oracle=oracle,
        masked_oracle=masked_oracle if prompt_config.oracle == "masked" else None,
        prompt_config=prompt_config,
        nl_query=question,
    )

    print("Pipeline complete!")
    return prompt
