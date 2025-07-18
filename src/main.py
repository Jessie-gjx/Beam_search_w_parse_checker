import asyncio

from src.prompt_generator.prompt_gen_pipeline import (
    GeneratePromptRequest,
    PromptConfig,
    generate_prompt_pipeline,
)
from src.call_llm import call_llm
from src.util.get_model import get_model
from src.util.get_banned_ids import get_banned_ids

DB_ID = "formula_1"
QUESTION = "What was Lewis Hamilton's final rank in the 2008 Chinese Grand Prix?"
ORACLE = "Lewis Hamilton refers to the full name of the driver; Full name of the driver refers to drivers.forename and drivers.surname; final rank refers to positionOrder; Chinese Grand Prix refers to races.name = 'Chinese Grand Prix';'"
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

    result = await call_llm(prompt)

    return result
