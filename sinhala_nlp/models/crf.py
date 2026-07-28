"""Linear-chain Conditional Random Field layer for sequence tagging."""

from __future__ import annotations

import torch
import torch.nn as nn


class LinearChainCRF(nn.Module):
    """
    CRF with learnable start/end transitions.

    Operates on emission scores of shape (batch, seq_len, num_tags).
    """

    def __init__(self, num_tags: int, batch_first: bool = True) -> None:
        super().__init__()
        self.num_tags = num_tags
        self.batch_first = batch_first
        self.start_transitions = nn.Parameter(torch.empty(num_tags))
        self.end_transitions = nn.Parameter(torch.empty(num_tags))
        self.transitions = nn.Parameter(torch.empty(num_tags, num_tags))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.uniform_(self.start_transitions, -0.1, 0.1)
        nn.init.uniform_(self.end_transitions, -0.1, 0.1)
        nn.init.uniform_(self.transitions, -0.1, 0.1)

    def forward(
        self,
        emissions: torch.Tensor,
        tags: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return negative log-likelihood (scalar) for training."""
        if not self.batch_first:
            emissions = emissions.transpose(0, 1)
            tags = tags.transpose(0, 1)
            mask = mask.transpose(0, 1)

        log_den = self._compute_log_partition(emissions, mask)
        log_num = self._compute_gold_score(emissions, tags, mask)
        return (log_den - log_num).mean()

    def decode(self, emissions: torch.Tensor, mask: torch.Tensor) -> list[list[int]]:
        """Viterbi decode; returns best tag id sequence per batch item."""
        if self.batch_first:
            emissions = emissions.transpose(0, 1)
            mask = mask.transpose(0, 1)

        seq_len, batch_size, num_tags = emissions.shape
        results: list[list[int]] = []

        for b in range(batch_size):
            seq_mask = mask[:, b].bool()
            length = int(seq_mask.sum().item())
            if length == 0:
                results.append([])
                continue

            seq_emissions = emissions[:length, b]
            score = self.start_transitions + seq_emissions[0]
            history: list[torch.Tensor] = []

            for t in range(1, length):
                next_score = (
                    score.unsqueeze(1)
                    + self.transitions
                    + seq_emissions[t].unsqueeze(0)
                )
                best_tags = next_score.argmax(dim=0)
                score = next_score.max(dim=0).values
                history.append(best_tags)

            score = score + self.end_transitions
            best_last = int(score.argmax().item())
            best_path = [best_last]

            for hist in reversed(history):
                best_last = int(hist[best_last].item())
                best_path.append(best_last)

            best_path.reverse()
            results.append(best_path)

        return results

    def _compute_gold_score(
        self,
        emissions: torch.Tensor,
        tags: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, seq_len, _ = emissions.shape
        scores = emissions.gather(2, tags.unsqueeze(2)).squeeze(2)
        scores = scores * mask.float()

        seq_lengths = mask.sum(dim=1).long()
        start = self.start_transitions[tags[:, 0]]

        last_tag_indices = (seq_lengths - 1).clamp(min=0)
        end = self.end_transitions[tags.gather(1, last_tag_indices.unsqueeze(1)).squeeze(1)]

        trans_sum = emissions.new_zeros(batch_size)
        for t in range(seq_len - 1):
            emit = self.transitions[tags[:, t], tags[:, t + 1]]
            trans_sum = trans_sum + emit * mask[:, t + 1].float()

        return scores.sum(dim=1) + start + end + trans_sum

    def _compute_log_partition(
        self,
        emissions: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, seq_len, num_tags = emissions.shape
        score = self.start_transitions.unsqueeze(0) + emissions[:, 0]

        for t in range(1, seq_len):
            emit_t = emissions[:, t].unsqueeze(1)
            score_t = score.unsqueeze(2) + self.transitions.unsqueeze(0) + emit_t
            next_score = torch.logsumexp(score_t, dim=1)
            score = torch.where(mask[:, t].unsqueeze(1).bool(), next_score, score)

        score = score + self.end_transitions.unsqueeze(0)
        return torch.logsumexp(score, dim=1)
