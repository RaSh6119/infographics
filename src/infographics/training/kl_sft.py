"""SFT with a KL penalty that keeps the fine-tuned model close to the base model.

    loss = cross-entropy on the answer + beta x KL(fine-tuned || base), on the answer tokens

The base model is the same network with the LoRA adapter switched off, so no second copy is loaded.
The KL is the full one over the vocabulary at each answer token, averaged like the cross-entropy;
it's computed in chunks of tokens so the float32 log-probabilities of a 12k-token page fit in memory.
GRPO uses the same idea (a KL to the reference model) to stop the policy drifting.

Set kl_beta in the training config (scripts/train_sft.py); the mean KL is logged as "kl".
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from trl import SFTTrainer

CHUNK_TOKENS = 1024


class KLSFTTrainer(SFTTrainer):
    def __init__(self, *args, kl_beta: float, **kwargs):
        super().__init__(*args, **kwargs)
        self.kl_beta = kl_beta

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        loss, outputs = super().compute_loss(model, inputs, return_outputs=True,
                                             num_items_in_batch=num_items_in_batch)
        # Position t predicts token t+1; train only where the next token is part of the answer.
        mask = inputs["labels"][:, 1:] != -100
        if self.kl_beta <= 0 or not mask.any():
            return (loss, outputs) if return_outputs else loss

        forward = {k: inputs[k] for k in ("input_ids", "attention_mask", "position_ids") if k in inputs}
        peft_model = self.accelerator.unwrap_model(model)
        with torch.no_grad(), peft_model.disable_adapter():
            ref_logits = model(**forward, use_cache=False).logits[:, :-1][mask]
        logits = outputs.logits[:, :-1][mask]

        kl_sum = logits.new_zeros((), dtype=torch.float32)
        for start in range(0, logits.shape[0], CHUNK_TOKENS):
            logp = F.log_softmax(logits[start:start + CHUNK_TOKENS].float(), dim=-1)
            ref_logp = F.log_softmax(ref_logits[start:start + CHUNK_TOKENS].float(), dim=-1)
            kl_sum = kl_sum + (logp.exp() * (logp - ref_logp)).sum()
        del ref_logits

        # Same normalisation as the cross-entropy: per answer token across the accumulated batch.
        tokens = num_items_in_batch if num_items_in_batch is not None else mask.sum()
        kl = kl_sum / tokens
        loss = loss + self.kl_beta * kl.to(loss.dtype)

        metrics = getattr(self, "_metrics", None)
        if isinstance(metrics, dict):
            mode = "train" if model.training else "eval"
            metrics.setdefault(mode, {}).setdefault("kl", []).append((kl_sum / mask.sum()).item())
        return (loss, outputs) if return_outputs else loss
