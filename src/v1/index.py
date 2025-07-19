from src.prompt_generator.utils.get_question import get_question
from src.prompt_generator.generate_prompt import PromptConfig
from src.prompt_generator.prompt_gen_pipeline import (
    generate_prompt_pipeline,
)
from src.payload_models import V1GeneratePayload
from src.v1.call_llm import call_llm
from src.v1.create_tree import create_tree
from src.util.get_model import get_model


PROMPT_CONFIG = PromptConfig(
    description="full",
    identified_ambiguities=True,
    ambiguity_interpretations=True,
    oracle="unmasked",
)


async def run_v1(payload: V1GeneratePayload):
    _, tokenizer, _ = get_model()

    question = get_question(payload.question_id)

    if question is None:
        raise ValueError(f"Question with ID {payload.question_id} not found")

    prompt = await generate_prompt_pipeline(
        question=question.question,
        oracle=question.evidence,
        db_id=question.db_id,
        prompt_config=PROMPT_CONFIG,
    )

    print(prompt)

    llm_output = await call_llm(prompt)
    tree = create_tree(llm_output, tokenizer)

    return tree
