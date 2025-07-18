import re
import os
import json
from src.util.get_model import get_model


def get_banned_ids() -> list[int]:
    output_dir = "./"
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, "banned_token_ids.json")

    if os.path.exists(output_file):
        print(f"Loading banned token IDs from cache: {output_file}")
        with open(output_file, "r") as f:
            banned_ids = json.load(f)
        print(f"Loaded {len(banned_ids)} banned token IDs from cache")
        return banned_ids

    print("Cache not found, generating banned token IDs...")
    model, tokenizer, device = get_model()
    vocab = tokenizer.get_vocab()
    all_ids = list(vocab.values())

    banned_ids = []

    pattern = re.compile(r"\n| {2,}")

    for id in all_ids:
        decoded = tokenizer.decode([id])
        if pattern.search(decoded) and id != 198:
            banned_ids.append(id)

    with open(output_file, "w") as f:
        json.dump(banned_ids, f, indent=2)

    print(f"Saved {len(banned_ids)} banned token IDs to {output_file}")
    return banned_ids
