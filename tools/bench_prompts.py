"""Build repeatable cold and cached prompts for Herald benchmarks."""

FILLER_SENTENCE = (
    "The quick brown fox jumps over the lazy dog near the quiet river bank "
    "while scientists measure optical diffraction patterns across crystal lattices. "
)


def build_prompt_for_target_tokens(target_prompt_tokens: int) -> str:
    """Construct a deterministic prompt whose Qwen3.5 ChatML length approximates target_prompt_tokens.

    ChatML wrapper adds ~13 tokens. Each repetition of FILLER_SENTENCE is ~22 tokens.
    """
    if target_prompt_tokens <= 36:
        return "Summarise in one short sentence why formal verification helps protocol servers."
    content_budget_chars = max(64, (target_prompt_tokens - 16) * 4)
    chunks: list[str] = []
    cur = 0
    while cur < content_budget_chars:
        chunks.append(FILLER_SENTENCE)
        cur += len(FILLER_SENTENCE)
    body = "".join(chunks)[:content_budget_chars].rstrip()
    return f"{body}\nQuestion: Summarise the passage above in two detailed sentences."


def build_salted_prompt(salt: str, target_prompt_tokens: int) -> str:
    """Construct a unique deterministic prompt of ~target_prompt_tokens to bypass prefix caching."""
    base = build_prompt_for_target_tokens(max(36, target_prompt_tokens - 16))
    return f"[Benchmark case: {salt}]\n{base}"
