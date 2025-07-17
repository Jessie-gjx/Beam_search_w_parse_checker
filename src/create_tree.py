def create_tree(outputs, initial_outputs, tokenizer):
    """
    Create a tree structure from beam search results matching the format in test.json.

    Args:
        outputs: The model.generate() output with scores and logits
        initial_outputs: The initial prompt outputs to know where to cut off sequences
        tokenizer: The tokenizer to decode tokens

    Returns:
        dict: Tree structure with root node and children following the Node type format
    """
    import torch
    import torch.nn.functional as F

    # Build tree structure
    root = {
        "token": "SELECT",
        "sequence": "SELECT",
        "token_score": 0.0,
        "cumulative_score": 0.0,
        "children": [],
    }

    # Step 1: Get initial 4 beams
    step_1_logits = outputs.scores[0]
    step_1_log_probs = F.log_softmax(step_1_logits, dim=-1)
    cumulative_scores_step1, tokens_step1 = torch.topk(step_1_log_probs, k=4)

    step_1_nodes = []
    for i in range(4):
        token_id = tokens_step1[0, i].item()
        score = cumulative_scores_step1[0, i].item()
        token_text = tokenizer.decode(token_id)
        sequence = "SELECT" + token_text

        node = {
            "token": token_text,
            "sequence": sequence,
            "token_score": score,
            "cumulative_score": score,
            "children": [],
        }
        step_1_nodes.append(node)
        root["children"].append(node)

    # Step 2: Expand each step 1 beam
    step_2_logits = outputs.scores[1]
    step_2_log_probs = F.log_softmax(step_2_logits, dim=-1)

    step_2_candidates = []
    for i in range(4):
        parent_node = step_1_nodes[i]
        parent_score = parent_node["cumulative_score"]
        parent_sequence = parent_node["sequence"]

        next_token_log_probs = step_2_log_probs[i]
        top_k_scores, top_k_indices = torch.topk(next_token_log_probs, k=4)
        new_cumulative_scores = parent_score + top_k_scores

        for j in range(4):
            token_id = top_k_indices[j].item()
            token_score = top_k_scores[j].item()
            cum_score = new_cumulative_scores[j].item()
            token_text = tokenizer.decode(token_id)
            sequence = parent_sequence + token_text

            child_node = {
                "token": token_text,
                "sequence": sequence,
                "token_score": token_score,
                "cumulative_score": cum_score,
                "children": [],
            }
            parent_node["children"].append(child_node)
            step_2_candidates.append(
                {"node": child_node, "cumulative_score": cum_score, "parent_index": i}
            )

    # Step 3: Select top 4 beams from step 2 and expand
    step_2_candidates.sort(key=lambda x: x["cumulative_score"], reverse=True)
    top_4_step2 = step_2_candidates[:4]

    step_3_logits = outputs.scores[2]
    step_3_log_probs = F.log_softmax(step_3_logits, dim=-1)

    step_3_candidates = []
    for i, candidate in enumerate(top_4_step2):
        parent_node = candidate["node"]
        parent_score = parent_node["cumulative_score"]
        parent_sequence = parent_node["sequence"]

        next_token_log_probs = step_3_log_probs[i]
        top_k_scores, top_k_indices = torch.topk(next_token_log_probs, k=4)
        new_cumulative_scores = parent_score + top_k_scores

        for j in range(4):
            token_id = top_k_indices[j].item()
            token_score = top_k_scores[j].item()
            cum_score = new_cumulative_scores[j].item()
            token_text = tokenizer.decode(token_id)
            sequence = parent_sequence + token_text

            child_node = {
                "token": token_text,
                "sequence": sequence,
                "token_score": token_score,
                "cumulative_score": cum_score,
                "children": [],
            }
            parent_node["children"].append(child_node)
            step_3_candidates.append(
                {"node": child_node, "cumulative_score": cum_score}
            )

    # Step 4: Select top 4 beams from step 3 and expand
    step_3_candidates.sort(key=lambda x: x["cumulative_score"], reverse=True)
    top_4_step3 = step_3_candidates[:4]

    step_4_logits = outputs.scores[3]
    step_4_log_probs = F.log_softmax(step_4_logits, dim=-1)

    for i, candidate in enumerate(top_4_step3):
        parent_node = candidate["node"]
        parent_score = parent_node["cumulative_score"]
        parent_sequence = parent_node["sequence"]

        next_token_log_probs = step_4_log_probs[i]
        top_k_scores, top_k_indices = torch.topk(next_token_log_probs, k=4)
        new_cumulative_scores = parent_score + top_k_scores

        for j in range(4):
            token_id = top_k_indices[j].item()
            token_score = top_k_scores[j].item()
            cum_score = new_cumulative_scores[j].item()
            token_text = tokenizer.decode(token_id)
            sequence = parent_sequence + token_text

            child_node = {
                "token": token_text,
                "sequence": sequence,
                "token_score": token_score,
                "cumulative_score": cum_score,
                "children": [],
            }
            parent_node["children"].append(child_node)

    return root
