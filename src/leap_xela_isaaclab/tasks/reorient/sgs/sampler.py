"""Success Guided Sampling (SGS): choose which task configuration each new episode plays, based on how
often each configuration has been solved recently.

Paper: "A Balanced Data Diet: Addressing the Exploration Bottleneck in Mega-Scale RL for Robot Control",
Zhang, Guaman Castro, Yin et al., CoRL 2026, arXiv:2610.12465, Sec. 3.2 and App. B.2.

The idea in plain words: the policy learns most from configurations it solves about half the time.
Ones it always solves teach it nothing new, and ones it never solves give it no success to learn from.
So SGS draws configurations near a target success rate most often. It draws the others less often,
but never with probability zero.

How each configuration's probability is computed (symbol -> ``SGSParams`` field):

    H  = history         t = target         kappa = concentration         T = temperature         eps = epsilon

    1. success rate   p_i = fraction of configuration i's last H episodes that succeeded
    2. weight         w_i = (p_i + eps)^(kappa t) * (1 - p_i + eps)^(kappa (1 - t))          paper eq. 1
    3. floor          w_i = max(w_i, eps)                                                       App. B.2
    4. probability    P(i) = softmax( log(w_i + eps) / max(T, 1) )                              paper eq. 2, App. B.2

Step 2 is a hump over p in [0, 1] that peaks at p = t: it is the shape of the Beta(1 + kappa t,
1 + kappa (1 - t)) distribution. kappa sets how narrow the hump is. Step 4 is the same as
P(i) proportional to (w_i + eps)^(1 / T): a temperature above 1 flattens the distribution.

At every episode end, the next configuration is drawn from P independently of the other envs' draws.

A configuration that was never tried has no outcomes and counts as p = 0. The paper does not say what to
do here. This is what the replication at github.com/delsqrdpsi/sgs_rl_replication does too.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class SGSParams:
    """SGS settings. The defaults are the paper's values for manipulation (Sec. 3.2)."""

    history: int = 100
    """H: how many of its most recent episode outcomes each configuration keeps."""
    target: float = 0.5
    """t: the success rate that is drawn most often."""
    concentration: float = 1.0
    """kappa: how narrow the hump around ``target`` is. Larger = more focused. (Paper, locomotion: 5.)"""
    temperature: float = 2.0
    """T: flattens the probabilities; used as max(T, 1), so it can never sharpen them."""
    epsilon: float = 1e-4
    """eps: keeps every weight, and so every probability, above zero. (Paper, locomotion: 1e-8.)"""


def sgs_weights(success_rate: torch.Tensor, params: SGSParams) -> torch.Tensor:
    """Weight of each configuration from its success rate (paper eq. 1). Not normalised to sum to 1.

    Args:
        success_rate: (num_configs,) p_i in [0, 1].

    Returns:
        (num_configs,) weights; largest where success_rate == params.target.
    """
    target = params.target
    concentration = params.concentration
    eps = params.epsilon

    # Two factors: one grows with the success rate, one with the failure rate. Their exponents put the peak
    # of their product at success_rate == target. eps keeps a factor above 0 when the rate is exactly 0 or 1.
    successes_factor = (success_rate + eps).pow(concentration * target)
    failures_factor = (1.0 - success_rate + eps).pow(concentration * (1.0 - target))
    return successes_factor * failures_factor


def sgs_probabilities(success_rate: torch.Tensor, params: SGSParams) -> torch.Tensor:
    """Probability of drawing each configuration (paper eq. 2, with the App. B.2 floors).

    Args:
        success_rate: (num_configs,) p_i in [0, 1].

    Returns:
        (num_configs,) probabilities that sum to 1.
    """
    # App. B.2: no weight below eps, so no configuration's probability can reach 0.
    weights = sgs_weights(success_rate, params).clamp_min(params.epsilon)

    # softmax(log(w) / T) is the same as normalising w^(1/T). App. B.2: T is at least 1, so this can only
    # flatten the distribution (spread draws over more configurations), never sharpen it.
    logits = torch.log(weights + params.epsilon)
    temperature = max(params.temperature, 1.0)
    return torch.softmax(logits / temperature, dim=0)


class SGSSampler:
    """Keeps each configuration's last H episode outcomes and draws configurations from them with SGS.

    The outcomes are stored as a ring buffer per configuration: a row of H slots, with a cursor pointing at
    the slot to write next. Once all H slots are full, each new outcome overwrites the oldest one.

    Attributes (all on ``device``; the names are part of the saved state, see ``state_dict``):
        outcomes  (num_configs, H) bool. Slot j of row i holds one past outcome of configuration i (True =
                  success). Slots that have never been written are False.
        count     (num_configs,) how many slots of each row hold a real outcome (at most H).
        cursor    (num_configs,) the slot each row writes next.
        attempts  (num_configs,) all-time number of episodes per configuration, never capped. For logging.
    """

    def __init__(self, num_configs: int, params: SGSParams | None = None, device: str | torch.device = "cpu"):
        self.params = params or SGSParams()
        history_length = self.params.history
        self.outcomes = torch.zeros(num_configs, history_length, dtype=torch.bool, device=device)
        self.count = torch.zeros(num_configs, dtype=torch.long, device=device)
        self.cursor = torch.zeros(num_configs, dtype=torch.long, device=device)
        self.attempts = torch.zeros(num_configs, dtype=torch.long, device=device)

    @property
    def num_configs(self) -> int:
        return self.outcomes.shape[0]

    def success_rate(self) -> torch.Tensor:
        """(num_configs,) p_i: the fraction of each configuration's stored outcomes that succeeded.

        A configuration that was never tried has count 0 and gives 0 / 1 = 0. Slots that were never written
        are False, so they add nothing to the sum.
        """
        num_successes = self.outcomes.sum(dim=1)
        return num_successes / self.count.clamp_min(1)

    def probabilities(self) -> torch.Tensor:
        """(num_configs,) probability of drawing each configuration next."""
        return sgs_probabilities(self.success_rate(), self.params)

    def sample(self, num_samples: int, generator: torch.Generator | None = None) -> torch.Tensor:
        """Draw ``num_samples`` configuration ids, each independently, so the same id can come up more than once."""
        return torch.multinomial(self.probabilities(), num_samples, replacement=True, generator=generator)

    def record(self, config_ids: torch.Tensor, success: torch.Tensor) -> None:
        """Store one outcome per finished episode: the episode of ``config_ids[k]`` succeeded if ``success[k]``.

        The catch: many envs run in parallel, so several of them can finish the *same* configuration in the
        same step, and ``config_ids`` can repeat. A plain ``outcomes[config_ids, cursor[config_ids]] = success``
        would send all repeats to the same slot, and only one of them would survive. Instead, the k-th repeat
        of a configuration goes k slots after its cursor.

        Example, H = 4. Configuration 7 has its cursor at slot 2 and finishes 3 times in this call:
        its outcomes go to slots 2, 3, 0 (wrapping around), and its cursor moves to slot 1.

        If a configuration finishes more than H times in one call, only its last H outcomes fit, and the
        earlier ones are dropped.
        """
        if config_ids.numel() == 0:
            return
        history_length = self.params.history

        # 1. Sort so that the repeats of each configuration sit next to each other. stable=True keeps the
        #    repeats in their original order, so "the last H" below means the last ones passed in.
        config_ids, order = config_ids.sort(stable=True)
        success = success[order].bool()

        # 2. Number the repeats within each configuration: 0, 1, 2, ...
        #    Example: sorted config_ids [3, 3, 5, 9, 9, 9]
        #             distinct_ids     [3, 5, 9],  repeats_per_id [2, 1, 3]
        #             group_start      [0, 2, 3]   (where each configuration's run begins)
        #             repeat_index     [0, 1, 0, 0, 1, 2]
        distinct_ids, repeats_per_id = torch.unique_consecutive(config_ids, return_counts=True)
        group_start = repeats_per_id.cumsum(0) - repeats_per_id
        group_start_of_each_entry = torch.repeat_interleave(group_start, repeats_per_id)
        repeat_index = torch.arange(config_ids.numel(), device=config_ids.device) - group_start_of_each_entry

        # 3. Only the last H repeats of a configuration fit in its row; mark the earlier ones to skip.
        repeats_of_own_id = torch.repeat_interleave(repeats_per_id, repeats_per_id)  # example: [2, 2, 1, 3, 3, 3]
        fits_in_history = repeat_index >= repeats_of_own_id - history_length

        # 4. Write each outcome to its slot: k slots after its configuration's cursor, wrapping around the row.
        slot = (self.cursor[config_ids] + repeat_index) % history_length
        self.outcomes[config_ids[fits_in_history], slot[fits_in_history]] = success[fits_in_history]

        # 5. Move each cursor past what was just written. count stops at H: then the row is full.
        self.cursor[distinct_ids] = (self.cursor[distinct_ids] + repeats_per_id) % history_length
        self.count[distinct_ids] = (self.count[distinct_ids] + repeats_per_id).clamp_max(history_length)
        self.attempts[distinct_ids] += repeats_per_id

    def state_dict(self) -> dict[str, torch.Tensor]:
        """A copy of the sampler's state, to save with a checkpoint and resume training from."""
        return {name: getattr(self, name).clone() for name in ("outcomes", "count", "cursor", "attempts")}

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        """Restore a state from ``state_dict``. Copies into the existing tensors, so they keep their device."""
        for name, saved_values in state.items():
            getattr(self, name).copy_(saved_values)


class UniformSampler(SGSSampler):
    """The paper's baseline: every configuration equally likely. Outcomes are still recorded, for logging."""

    def probabilities(self) -> torch.Tensor:
        return torch.full((self.num_configs,), 1.0 / self.num_configs, device=self.outcomes.device)
