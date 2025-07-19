from pydantic import BaseModel
from src.prompt_generator.generate_prompt import PromptConfig


class V1GeneratePayload(BaseModel):
    question_id: int


class V2GeneratePayload(BaseModel):
    question_id: int
    current_sequence: str
    prompt_config: PromptConfig


VERSION_PAYLOAD_MODELS = {
    1: V1GeneratePayload,
    2: V2GeneratePayload,
}
