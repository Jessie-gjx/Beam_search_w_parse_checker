import asyncio
import hashlib
import os
import torch
import time
from typing import cast
from transformers.generation.logits_process import LogitsProcessorList
from transformers.generation.utils import GenerateOutput
from src.util.banned_token_logit_processor import BannedTokenLogitProcessor
from src.util.get_model import get_model


def get_cache_path(prompt: str) -> str:
    """Generate a cache file path based on the prompt hash."""
    prompt_hash = hashlib.md5(prompt.encode()).hexdigest()
    cache_dir = "src/cache"
    return os.path.join(cache_dir, f"initial_outputs_{prompt_hash}.pt")


def clear_cache(prompt: str = "") -> None:
    """Clear cache for a specific prompt or all cached files."""
    cache_dir = "src/cache"

    if prompt:
        # Clear cache for specific prompt
        cache_path = get_cache_path(prompt)
        if os.path.exists(cache_path):
            os.remove(cache_path)
            print(f"🗑️ Cleared cache for prompt: {cache_path}")
        else:
            print("📭 No cache found for this prompt")
    else:
        # Clear all cache files
        if os.path.exists(cache_dir):
            cache_files = [
                f
                for f in os.listdir(cache_dir)
                if f.startswith("initial_outputs_") and f.endswith(".pt")
            ]
            for file in cache_files:
                os.remove(os.path.join(cache_dir, file))
            print(f"🗑️ Cleared {len(cache_files)} cache files")
        else:
            print("📭 No cache directory found")


def run_inference(prompt: str):
    model, tokenizer, device = get_model()

    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    logits_processor = BannedTokenLogitProcessor()

    outputs = cast(
        GenerateOutput,
        model.generate(
            input_ids=inputs.input_ids,
            tokenizer=tokenizer,
            max_new_tokens=150,
            do_sample=False,
            num_beam_groups=1,
            stop_strings=[";", "`"],
            num_beams=4,
            num_return_sequences=4,
            output_scores=True,
            output_logits=True,
            return_dict_in_generate=True,
            logits_processor=LogitsProcessorList([logits_processor]),
        ),
    )

    initial_outputs_length = len(inputs.input_ids[0])
    for i in range(4):
        print(
            f"Output {i}: SELECT{tokenizer.decode(outputs.sequences[i][initial_outputs_length:])[:-1]}"
        )

    return outputs


async def call_llm(prompt: str):
    try:
        print(f"🤖 Starting LLM generation at time {time.time()}...")

        outputs = await asyncio.to_thread(run_inference, prompt)

        print("✅ LLM generation completed successfully!")

        return outputs

    except asyncio.CancelledError:
        print("🛑 LLM generation was cancelled")
        raise
    except Exception as e:
        print(f"❌ Error during LLM generation: {e}")
        raise
