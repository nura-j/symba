"""Names used across the package."""

OPERATIONS = [
    "negation",
    "antonymy",
    "quantification",
    "abstraction",
    "specification",
    "co_hyponyms",
]

# Relation of the modified hypothesis. Every clean hypothesis is entailed.
OPERATION_TO_LABEL = {
    "negation": "CONTRADICTION",
    "antonymy": "CONTRADICTION",
    "quantification": "CONTRADICTION",
    "abstraction": "NEUTRAL",
    "specification": "NEUTRAL",
    "co_hyponyms": "NEUTRAL",
}

DOMAINS = ["science", "medicine", "law", "finance", "education", "everyday"]

NLI_LABELS = ["ENTAILMENT", "CONTRADICTION", "NEUTRAL"]

# Activation sites, as named by TransformerLens.
COMPONENTS = ["resid_post", "attn_out", "mlp_out"]

# Short model name (also the folder name in the data) -> Hugging Face name.
MODELS = {
    "qwen_1_7b": "Qwen/Qwen3-1.7B",
    "phi_3": "microsoft/Phi-3-mini-4k-instruct",
    "qwen2_5_3b_instruct": "Qwen/Qwen2.5-3B-Instruct",
    "gemma_3_4b_it": "google/gemma-3-4b-it",
}
