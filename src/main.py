import asyncio

from src.prompt_generator.prompt_gen_pipeline import (
    GeneratePromptRequest,
    PromptConfig,
    generate_prompt_pipeline,
)
from src.call_llm import call_llm
from src.util.get_model import get_model

DB_ID = "formula_1"
QUESTION = "What's the reference name of Marina Bay Street Circuit?"
ORACLE = "reference name refers to circuitRef; Marina Bay Street Circuit refers to circuits.name = 'Marina Bay Street Circuit'"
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
    print("🎉 Final result:")
    print(result)
