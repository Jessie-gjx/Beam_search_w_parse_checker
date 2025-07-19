from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    PreTrainedTokenizer, GenerationMixin,
)
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")


model_id = "Snowflake/Arctic-Text2SQL-R1-7B"

tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(
    model_id, trust_remote_code=True
)

model: GenerationMixin = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=False,
    trust_remote_code=True,
).to(device)
