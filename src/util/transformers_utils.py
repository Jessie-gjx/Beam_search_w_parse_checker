import torch
from transformers import AutoModelForCausalLM

from src.util.get_model import get_model


class TransformersUtils:
    def __init__(self):
        self.model, self.tokenizer, self.device = get_model()

    def encode(self, prompt: str):
        return self.tokenizer(prompt, return_tensors="pt").to(self.device)

    def generate(self, prompt: str):
        print(prompt)
        inputs = self.encode(prompt)

        with torch.no_grad():
            output = self.model.generate(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
                output_scores=True,
                output_logits=True,
                return_dict_in_generate=True,
                max_new_tokens=1,
            )

        print(output)

        last_scores = output.scores[-1][0]

        log_probabilities = torch.log_softmax(last_scores, dim=-1)

        top_scores, top_indices = torch.topk(last_scores, 10)
        top_log_probs, _ = torch.topk(log_probabilities, 10)

        print("\nTop 10 highest score tokens:")
        print("-" * 70)
        for i, (score, log_prob, token_id) in enumerate(
            zip(top_scores, top_log_probs, top_indices)
        ):
            token = self.tokenizer.decode(token_id.item())
            print(
                f"{i+1:2d}. Token: '{token}' | Score: {score.item():.4f} | Log Prob: {log_prob.item():.4f} | ID: {token_id.item()}"
            )

        return output
