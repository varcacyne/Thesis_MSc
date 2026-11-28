"""Reinforcement-learning interface for the Seven Wonders engine.

Three decoupled pieces:

* :mod:`seven_wonders_rl.state_space`  - what the agent observes.
* :mod:`seven_wonders_rl.action_space` - the masked discrete action space.
* :mod:`seven_wonders_rl.pipeline`     - engine output -> state / action tensors.

The optional :class:`SevenWondersEnv` (a Gymnasium wrapper) is imported lazily
so this package works without ``gymnasium`` installed.
"""

from .action_space import ACTION_DIM, ActionSpace, ActionSpec, describe_index
from .pipeline import (
    Observation,
    ShapedMarginReward,
    StepResult,
    decode_action,
    encode_action_mask,
    encode_state,
    margin_potential,
    observe,
    step,
)
from .state_space import State, StateSpace, StateSpec

__all__ = [
    "ACTION_DIM",
    "ActionSpace",
    "ActionSpec",
    "Observation",
    "ShapedMarginReward",
    "State",
    "StateSpace",
    "StateSpec",
    "StepResult",
    "decode_action",
    "describe_index",
    "encode_action_mask",
    "encode_state",
    "margin_potential",
    "observe",
    "step",
]


def __getattr__(name: str):
    # Lazy access to the optional Gymnasium wrapper.
    if name == "SevenWondersEnv":
        from .env import SevenWondersEnv

        return SevenWondersEnv
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
