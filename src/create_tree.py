def create_tree(outputs, tokenizer):
    """
    Create a tree structure from beam search results matching the format in test.json.

    Args:
        outputs: The model.generate() output with scores and logits
        tokenizer: The tokenizer to decode tokens

    Returns:
        dict: Tree structure with root node and children following the Node type format
    """
    import torch
    import torch.nn.functional as F

    def expand_candidates(candidates, step_logits, tokenizer, beam_width=4):
        """
        Expand a list of candidates by generating children for each candidate.

        Args:
            candidates: List of candidate nodes to expand
            step_logits: Logits for this step [batch_size, vocab_size]
            tokenizer: Tokenizer for decoding tokens
            beam_width: Number of top candidates to keep for each parent

        Returns:
            List of new candidate dictionaries with 'node' and 'cumulative_score' keys
        """
        step_log_probs = F.log_softmax(step_logits, dim=-1)
        new_candidates = []

        for i, candidate in enumerate(candidates):
            parent_node = candidate["node"]
            parent_score = parent_node["cumulative_score"]
            parent_sequence = parent_node["sequence"]

            next_token_log_probs = step_log_probs[i]
            top_k_scores, top_k_indices = torch.topk(next_token_log_probs, k=beam_width)
            new_cumulative_scores = parent_score + top_k_scores

            for j in range(beam_width):
                token_id = top_k_indices[j].item()
                token_score = top_k_scores[j].item()
                cum_score = new_cumulative_scores[j].item()
                token_text = tokenizer.decode(token_id)
                sequence = parent_sequence + token_text

                child_node = {
                    "token": token_text,
                    "token_id": token_id,
                    "sequence": sequence,
                    "token_score": token_score,
                    "cumulative_score": cum_score,
                    "children": [],
                }
                parent_node["children"].append(child_node)
                new_candidates.append(
                    {"node": child_node, "cumulative_score": cum_score}
                )

        return new_candidates

    # Initialize root node
    root = {
        "token": "SELECT",
        "token_id": (
            tokenizer.encode("SELECT")[0] if tokenizer.encode("SELECT") else None
        ),
        "sequence": "SELECT",
        "token_score": 0.0,
        "cumulative_score": 0.0,
        "children": [],
    }

    # Step 1: Create initial candidates from root
    step_1_logits = outputs.scores[0]
    step_1_log_probs = F.log_softmax(step_1_logits, dim=-1)
    cumulative_scores_step1, tokens_step1 = torch.topk(step_1_log_probs, k=4)

    current_candidates = []
    for i in range(4):
        token_id = tokens_step1[0, i].item()
        score = cumulative_scores_step1[0, i].item()
        token_text = tokenizer.decode(token_id)
        sequence = "SELECT" + token_text

        node = {
            "token": token_text,
            "token_id": token_id,
            "sequence": sequence,
            "token_score": score,
            "cumulative_score": score,
            "children": [],
        }
        root["children"].append(node)
        current_candidates.append({"node": node, "cumulative_score": score})

    # Steps 2-4: Generalized expansion
    num_steps = len(outputs.scores)
    beam_width = 4

    for step in range(1, num_steps):
        step_logits = outputs.scores[step]

        # Expand current candidates
        all_candidates = expand_candidates(
            current_candidates, step_logits, tokenizer, beam_width
        )

        # Sort by cumulative score and select top candidates for next step
        all_candidates.sort(key=lambda x: x["cumulative_score"], reverse=True)
        current_candidates = all_candidates[:beam_width]

    return root
