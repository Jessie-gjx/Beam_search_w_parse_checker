import asyncio
import hashlib
import os
import torch
from src.util.get_model import get_model
from src.create_tree import create_and_print_beam_tree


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


def convert_tree_to_json(node, sequence_path="", depth=0):
    """
    Convert the beam search tree to a JSON-serializable format for React visualization.

    Args:
        node: Tree node from create_beam_search_tree
        sequence_path: Accumulated sequence tokens so far
        depth: Current depth in the tree

    Returns:
        dict: JSON-serializable node with visualization-ready structure
    """
    # Build the sequence up to this point
    current_sequence = (
        sequence_path + node["token"]
        if sequence_path or node["token"] != "ROOT"
        else ""
    )

    # Create the JSON node structure
    json_node = {
        "id": f"node_{depth}_{hash(sequence_path + node.get('token', ''))}",
        "token": node["token"],
        "text": node["token"],  # React visualizers often expect 'text' field
        "sequence": current_sequence,
        "depth": depth,
        "score": node.get("score", 0.0),
        "probability": node.get("probability", 0.0),
        "cumulative_score": node.get("cumulative_score", 0.0),
        "log_probability": node.get(
            "cumulative_score", 0.0
        ),  # Alternative name some visualizers use
        "is_final": len(node["children"]) == 0,
        "is_selected": False,  # Can be set based on specific criteria
        "children": [],
    }

    # Recursively convert children
    for child in node["children"]:
        child_json = convert_tree_to_json(child, current_sequence, depth + 1)
        json_node["children"].append(child_json)

    return json_node


def get_beam_sequences(outputs, tokenizer, initial_outputs):
    """
    Extract the final beam sequences with their scores for React visualization.

    Returns:
        list: List of final sequences with their metadata
    """
    sequences = outputs.sequences
    initial_outputs_length = initial_outputs.shape[1]

    beam_sequences = []
    for i in range(sequences.shape[0]):
        decoded_sequence = tokenizer.decode(
            sequences[i][initial_outputs_length:],
            skip_special_tokens=True,
        )

        # Calculate final score if available
        final_score = 0.0
        if (
            hasattr(outputs, "sequences_scores")
            and outputs.sequences_scores is not None
        ):
            final_score = outputs.sequences_scores[i].item()

        beam_sequences.append(
            {
                "id": i,
                "sequence": decoded_sequence,
                "tokens": sequences[i][initial_outputs_length:].tolist(),
                "score": final_score,
                "length": len(sequences[i][initial_outputs_length:]),
            }
        )

    return beam_sequences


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
        max_new_tokens=100,
        stop_strings=[";"],
        num_beams=4,
        num_return_sequences=4,
        output_scores=True,
        output_logits=True,
        return_dict_in_generate=True,
        bad_words_ids=[[198]],
    )

    # Print sequences as before
    initial_outputs_length = initial_outputs.shape[1]
    for i in range(outputs.sequences.shape[0]):
        print(
            tokenizer.decode(
                outputs.sequences[i][initial_outputs_length:],
                skip_special_tokens=True,
            )
        )

    tree = create_and_print_beam_tree(
        outputs, tokenizer, initial_outputs, root_token="SELECT"
    )

    return tree


def get_tree_depth(node):
    """Calculate the maximum depth of the tree."""
    if not node["children"]:
        return node["depth"]
    return max(get_tree_depth(child) for child in node["children"])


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
