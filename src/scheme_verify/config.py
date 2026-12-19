"""Central configuration constants for Conversational AI for Misinformation Detection."""

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
NLI_MODEL_NAME = "cross-encoder/nli-deberta-v3-base"
NLI_LABELS = ["contradiction", "entailment", "neutral"]

# FAISS Squared L2 distance thresholds (for unit-normalized vectors: cos = 1 - d/2)
MAX_ACCEPTABLE_DISTANCE = 1.10  # cos >= 0.45
HIGH_CONFIDENCE_DISTANCE = 0.70  # cos >= 0.65

# Custom character-level decoder-only Transformer settings
MAX_SEQ_LEN = 512
MAX_TEXT_CHARS = 180
SPECIAL_PAD = 0
SPECIAL_UNK = 1
SPECIAL_BOS = 2
SPECIAL_EOS = 3

LLM_D_MODEL = 128
LLM_N_HEADS = 4
LLM_N_LAYERS = 2
DEFAULT_EPOCHS = 30
DEFAULT_BATCH_SIZE = 8
DEFAULT_LR = 3e-4
RANDOM_SEED = 42
