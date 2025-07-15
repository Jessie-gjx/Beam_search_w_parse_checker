from src.util.get_model import get_model
from src.util.get_model import test

import asyncio
from src.prompt_generator.prompt_gen_pipeline import (
    GeneratePromptRequest,
    PromptConfig,
    generate_prompt_pipeline,
)

DB_ID = "formula_1"
QUESTION = "State code numbers of top 3 yougest drivers. How many Netherlandic drivers among them?"
ORACLE = "youngest driver refers to Max (year(dob)); Netherlandic and Dutch refer to the same country"
PROMPT_CONFIG = PromptConfig(
    description="full",
    identified_ambiguities=True,
    ambiguity_interpretations=True,
    oracle="none",
)


request = GeneratePromptRequest(
    question=QUESTION,
    oracle=ORACLE,
    db_id=DB_ID,
    prompt_config=PROMPT_CONFIG,
)


async def main():
    prompt = await generate_prompt_pipeline(
        question=request.question,
        oracle=request.oracle,
        db_id=request.db_id,
        prompt_config=request.prompt_config,
    )

    print(prompt)


asyncio.run(main())
