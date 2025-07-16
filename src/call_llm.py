import asyncio
import hashlib
import os
import torch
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

    # Check if cached initial_outputs exists
    cache_path = get_cache_path(prompt)

    if os.path.exists(cache_path):
        print(f"🔄 Loading cached initial_outputs from {cache_path}")
        try:
            initial_outputs = torch.load(cache_path, map_location=device)
            print("✅ Successfully loaded cached initial_outputs")
        except Exception as e:
            print(f"⚠️ Failed to load cache ({e}), regenerating...")
            initial_outputs = None
    else:
        initial_outputs = None

    if initial_outputs is None:
        print("🔍 Generating initial_outputs...")
        initial_outputs = model.generate(
            input_ids=inputs.input_ids,
            tokenizer=tokenizer,
            max_new_tokens=4000,
            stop_strings=["SELECT"],
        )

        # Save to cache
        try:
            torch.save(initial_outputs, cache_path)
            print(f"💾 Cached initial_outputs to {cache_path}")
        except Exception as e:
            print(f"⚠️ Failed to save cache: {e}")

    print("🔍 Initial outputs finished generating")

    outputs = model.generate(
        input_ids=initial_outputs,
        tokenizer=tokenizer,
        max_new_tokens=1,
        num_beams=4,
        output_scores=True,
        return_dict_in_generate=True,
    )

    logits = outputs.scores[0]
    probabilities = torch.softmax(logits, dim=-1)

    top_k = 5
    top_k_probabilities, top_k_indices = torch.topk(probabilities, k=top_k)

    print(f"Top {top_k} probabilities for the next token:")
    for i in range(top_k):
        token_id = top_k_indices[0][i].item()
        probability = top_k_probabilities[0][i].item()
        token_string = tokenizer.decode([token_id])
        print(
            f"Token: '{token_string}' (ID: {token_id}), Probability: {probability:.4f}"
        )

    outputs = model.generate(
        input_ids=outputs.sequences,
        tokenizer=tokenizer,
        max_new_tokens=1,
        num_beams=4,
        output_scores=True,
        return_dict_in_generate=True,
    )

    logits = outputs.scores[0]
    probabilities = torch.softmax(logits, dim=-1)

    top_k = 5
    top_k_probabilities, top_k_indices = torch.topk(probabilities, k=top_k)

    print(f"Top {top_k} probabilities for the next token:")
    for i in range(top_k):
        token_id = top_k_indices[0][i].item()
        probability = top_k_probabilities[0][i].item()
        token_string = tokenizer.decode([token_id])
        print(
            f"Token: '{token_string}' (ID: {token_id}), Probability: {probability:.4f}"
        )

    return "None"


async def call_llm(prompt: str):
    try:
        print("🤖 Starting LLM generation...")

        result = await asyncio.to_thread(run_inference, prompt)

        print("✅ LLM generation completed successfully!")

        return result

    except asyncio.CancelledError:
        print("🛑 LLM generation was cancelled")
        raise
    except Exception as e:
        print(f"❌ Error during LLM generation: {e}")
        raise
