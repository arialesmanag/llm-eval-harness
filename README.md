# llm-eval-harness

Single-file Python script for testing LLM outputs (JSON schema, numeric grounding, prompt injection, refusal checks, and baseline regression comparison).

Requires Python 3.10+ (standard library only, no pip install needed). Currently uses a mock provider and mock judge so it runs locally without an API key.

Run evaluation:
`python llm_eval_harness.py`

Run unit tests:
`python llm_eval_harness.py --self-test`
