// The hub the page connects to. Empty means this page's own host. A page
// deployed on a different host from its hub sets the hub's address here.
export const HUB_URL = "";

// Where the classifier files come from: a pinned Hugging Face revision.
// Point it at "../models" to use the local copy that scripts/fetch-models.sh downloads.
export const CLASSIFIER_MODEL_BASE = "https://huggingface.co/idle-intelligence/inference-at-home/resolve/32e198857b22ff8039dcbaf0742ef256f87f5de1/classifiers/intent";
