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

    print(f"\n=== CREATE_TREE DEBUG ===")
    print(f"Total steps in outputs.scores: {len(outputs.scores)}")
    print(f"Shape of each step:")
    for i, scores in enumerate(outputs.scores):
        print(f"  Step {i}: {scores.shape}")
    print(
        f"outputs.sequences shape: {outputs.sequences.shape if hasattr(outputs, 'sequences') else 'Not available'}"
    )

    def expand_candidates(active_candidates, step_logits, tokenizer, beam_width=10):
        """
        Expand only active (non-finished) candidates by generating children.

        Args:
            active_candidates: List of active candidate nodes to expand
            step_logits: Logits for this step [batch_size, vocab_size]
            tokenizer: Tokenizer for decoding tokens
            beam_width: Number of top candidates to keep for each parent

        Returns:
            Tuple of (new_active_candidates, newly_finished_candidates)
        """
        print(f"\n--- EXPAND_CANDIDATES ---")
        print(f"Input: {len(active_candidates)} active candidates")
        print(f"step_logits shape: {step_logits.shape}")
        print(
            f"Active candidates beam_idx: {[c.get('beam_idx', 'MISSING') for c in active_candidates]}"
        )

        if not active_candidates:
            print("No active candidates - returning empty lists")
            return [], []

        step_log_probs = F.log_softmax(step_logits, dim=-1)
        new_active_candidates = []
        newly_finished_candidates = []

        # Get stop token IDs
        stop_tokens = set()
        if hasattr(tokenizer, "eos_token_id") and tokenizer.eos_token_id is not None:
            stop_tokens.add(tokenizer.eos_token_id)
        if hasattr(tokenizer, "pad_token_id") and tokenizer.pad_token_id is not None:
            stop_tokens.add(tokenizer.pad_token_id)
        # Add common stop tokens
        try:
            stop_tokens.update(
                tokenizer.encode(
                    ["</s>", "<|endoftext|>", "<eos>"],
                    add_special_tokens=False,
                )
            )
        except:
            pass

        def is_stop_token(token_id, token_text):
            """Check if a token should be considered a stop token"""
            # Check explicit stop token IDs
            if token_id in stop_tokens:
                return True
            # Check if token text contains semicolon or backtick
            if ";" in token_text or "`" in token_text:
                return True
            return False

        print(f"Stop tokens: {stop_tokens}")

        for candidate in active_candidates:
            parent_node = candidate["node"]
            parent_score = parent_node["cumulative_score"]
            parent_sequence = parent_node["sequence"]
            beam_idx = candidate.get(
                "beam_idx", 0
            )  # Get the beam position for this candidate

            print(
                f"Processing candidate with beam_idx={beam_idx}, sequence='{parent_sequence}'"
            )

            # Use the correct beam position for logits
            if beam_idx >= step_logits.shape[0]:
                print(
                    f"  SKIPPING: beam_idx {beam_idx} >= logits shape {step_logits.shape[0]}"
                )
                continue

            next_token_log_probs = step_log_probs[beam_idx]
            top_k_scores, top_k_indices = torch.topk(next_token_log_probs, k=beam_width)
            new_cumulative_scores = parent_score + top_k_scores

            print(f"  Top {beam_width} tokens for beam_idx {beam_idx}:")
            for j in range(beam_width):
                token_id = top_k_indices[j].item()
                token_score = top_k_scores[j].item()
                cum_score = new_cumulative_scores[j].item()
                token_text = tokenizer.decode(token_id)
                is_stop = is_stop_token(token_id, token_text)
                print(
                    f"    {j}: token_id={token_id}, text='{token_text}', score={token_score:.4f}, cum_score={cum_score:.4f}, is_stop={is_stop}"
                )

            for j in range(beam_width):
                token_id = top_k_indices[j].item()
                token_score = top_k_scores[j].item()
                cum_score = new_cumulative_scores[j].item()
                token_text = tokenizer.decode(token_id)
                sequence = parent_sequence + token_text
                is_stop = is_stop_token(token_id, token_text)

                child_node = {
                    "token": token_text,
                    "token_id": token_id,
                    "sequence": sequence,
                    "token_score": token_score,
                    "cumulative_score": cum_score,
                    "children": [],
                    "is_finished": is_stop,
                    "is_stop": is_stop,
                }

                parent_node["children"].append(child_node)

                # Separate finished and active candidates
                candidate_dict = {
                    "node": child_node,
                    "cumulative_score": cum_score,
                    "beam_idx": beam_idx,  # Preserve beam position
                }
                if is_stop:
                    newly_finished_candidates.append(candidate_dict)
                    print(
                        f"    -> FINISHED candidate: '{sequence}' (reason: stop token detected)"
                    )
                else:
                    new_active_candidates.append(candidate_dict)
                    print(f"    -> ACTIVE candidate: '{sequence}'")

        print(
            f"Output: {len(new_active_candidates)} new active, {len(newly_finished_candidates)} newly finished"
        )
        return new_active_candidates, newly_finished_candidates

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
        "is_finished": False,
        "is_stop": False,
    }

    print(f"\n=== STEP 1: Initial candidates ===")
    # Step 1: Create initial candidates from root
    step_1_logits = outputs.scores[0]
    print(f"Step 1 logits shape: {step_1_logits.shape}")
    step_1_log_probs = F.log_softmax(step_1_logits, dim=-1)
    cumulative_scores_step1, tokens_step1 = torch.topk(step_1_log_probs, k=10)

    print(f"Top 10 initial tokens:")
    for i in range(10):
        token_id = tokens_step1[0, i].item()
        score = cumulative_scores_step1[0, i].item()
        token_text = tokenizer.decode(token_id)
        print(f"  {i}: token_id={token_id}, text='{token_text}', score={score:.4f}")

    # Get stop token IDs
    stop_tokens = set()
    if hasattr(tokenizer, "eos_token_id") and tokenizer.eos_token_id is not None:
        stop_tokens.add(tokenizer.eos_token_id)
    if hasattr(tokenizer, "pad_token_id") and tokenizer.pad_token_id is not None:
        stop_tokens.add(tokenizer.pad_token_id)
    try:
        stop_tokens.update(
            tokenizer.encode(
                ["</s>", "<|endoftext|>", "<eos>"], add_special_tokens=False
            )
        )
    except:
        pass

    def is_stop_token(token_id, token_text):
        """Check if a token should be considered a stop token"""
        # Check explicit stop token IDs
        if token_id in stop_tokens:
            return True
        # Check if token text contains semicolon or backtick
        if ";" in token_text or "`" in token_text:
            return True
        return False

    active_candidates = []
    finished_candidates = []

    for i in range(10):
        token_id = tokens_step1[0, i].item()
        score = cumulative_scores_step1[0, i].item()
        token_text = tokenizer.decode(token_id)
        sequence = "SELECT" + token_text
        is_stop = is_stop_token(token_id, token_text)

        node = {
            "token": token_text,
            "token_id": token_id,
            "sequence": sequence,
            "token_score": score,
            "cumulative_score": score,
            "children": [],
            "is_finished": is_stop,
            "is_stop": is_stop,
        }

        root["children"].append(node)
        candidate_dict = {
            "node": node,
            "cumulative_score": score,
            "beam_idx": i,  # Track initial beam position
        }

        if is_stop:
            finished_candidates.append(candidate_dict)
            print(f"  Initial candidate {i} FINISHED: '{sequence}'")
        else:
            active_candidates.append(candidate_dict)
            print(f"  Initial candidate {i} active: '{sequence}'")

    print(
        f"After step 1: {len(active_candidates)} active, {len(finished_candidates)} finished"
    )

    num_steps = len(outputs.scores)
    beam_width = 10
    all_finished_candidates = finished_candidates.copy()

    for step in range(1, num_steps):
        print(f"\n=== STEP {step + 1} ===")
        print(f"Starting with {len(active_candidates)} active candidates")
        print(
            f"Active candidate beam indices: {[c.get('beam_idx') for c in active_candidates]}"
        )

        # Stop if no active candidates remain
        if not active_candidates:
            print("No active candidates - stopping early")
            break

        step_logits = outputs.scores[step]
        print(f"Step {step + 1} logits shape: {step_logits.shape}")

        # Expand only active candidates
        new_active, newly_finished = expand_candidates(
            active_candidates, step_logits, tokenizer, beam_width
        )

        print(
            f"Expansion produced: {len(new_active)} new active, {len(newly_finished)} newly finished"
        )

        # Add newly finished candidates to our collection
        all_finished_candidates.extend(newly_finished)

        # Combine active and finished candidates for beam selection
        all_candidates = new_active + all_finished_candidates

        print(f"Total candidates before selection: {len(all_candidates)}")

        # Sort by cumulative score and select top candidates
        all_candidates.sort(key=lambda x: x["cumulative_score"], reverse=True)

        # Split back into active and finished for next iteration
        # Keep the best candidates overall, but separate them by status
        top_candidates = all_candidates[
            : beam_width * 2
        ]  # Keep more candidates to maintain diversity

        active_candidates = [
            c for c in top_candidates if not c["node"].get("is_finished", False)
        ][:beam_width]
        all_finished_candidates = [
            c for c in top_candidates if c["node"].get("is_finished", False)
        ]

        print(
            f"After selection: {len(active_candidates)} active, {len(all_finished_candidates)} finished"
        )

        # Reassign beam indices for active candidates to maintain proper ordering
        for i, candidate in enumerate(active_candidates):
            old_beam_idx = candidate.get("beam_idx", "MISSING")
            candidate["beam_idx"] = i
            print(
                f"  Reassigned candidate '{candidate['node']['sequence'][-10:]}...' from beam_idx {old_beam_idx} to {i}"
            )

    print(f"\n=== FINAL RESULT ===")
    print(f"Final tree has {len(root['children'])} children")
    return root
