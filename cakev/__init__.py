"""CAKE-V: verification-guided agentic GPU kernel compilation.

Kaidi's module (this package) owns:
  * reference kernels and their launch/I-O contracts (``contracts``),
  * cake-ir lowering extensions and CUDA/PTX export (``lowering``, ``export``, ``ptx``),
  * GPU numerical checks and timing (``numeric``, ``timing``),
  * the integration loop that connects the agent and the verifier (``pipeline``).

The verifier (VOLTA adapter) and the LLM agent plug in through ``verifier_api``
and ``agent_api``.
"""

from .targets import register_dev_targets

register_dev_targets()

__version__ = "0.1.0"
