import torch
from transformers.generation.logits_process import LogitsProcessor
from src.util.get_banned_ids import get_banned_ids


class BannedTokenLogitProcessor(LogitsProcessor):
    """
    Custom logit processor that sets banned token scores to negative infinity,
    effectively preventing them from being selected during generation.
    """

    def __init__(self, banned_token_ids: list[int] | None = None):
        """
        Initialize the logit processor.

        Args:
            banned_token_ids: List of token IDs to ban. If None, will fetch from get_banned_ids()
        """
        if banned_token_ids is None:
            self.banned_token_ids = get_banned_ids()
        else:
            self.banned_token_ids = banned_token_ids

        print(
            f"BannedTokenLogitProcessor initialized with {len(self.banned_token_ids)} banned tokens"
        )

    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor
    ) -> torch.FloatTensor:
        """
        Process logits by setting banned token scores to negative infinity.

        Args:
            input_ids: Input token IDs (batch_size, sequence_length)
            scores: Logits scores (batch_size, vocab_size)

        Returns:
            Modified scores with banned tokens set to -inf
        """
        # Set banned token scores to negative infinity
        for token_id in self.banned_token_ids:
            scores[:, token_id] = float("-inf")

        return scores
