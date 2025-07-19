from src.payload_models import V2GeneratePayload
from src.util.get_model import get_model
from src.prompt_generator.utils.get_question import get_question
from src.prompt_generator.prompt_gen_pipeline import (
    generate_prompt_pipeline,
)
from src.v2.call_llm import call_llm
from src.v2.create_tree import create_tree
from src.util.utils import Utils
from src.util.transformers_utils import TransformersUtils


async def run_v2(payload: V2GeneratePayload):
    transformers_utils = TransformersUtils()
    _, tokenizer, _ = get_model()

    question = get_question(payload.question_id)

    if question is None:
        raise ValueError(f"Question with ID {payload.question_id} not found")

    initial_prompt = await generate_prompt_pipeline(
        question=question.question,
        oracle=question.evidence,
        db_id=question.db_id,
        prompt_config=payload.prompt_config,
    )

    input_prompt = Utils().conjoin_on_string(
        initial_prompt, payload.current_sequence, "SELECT"
    )

    # llm_output = await call_llm(prompt)
    # tree = create_tree(llm_output, tokenizer)

    transformers_utils.generate(input_prompt)

    return "hi"
