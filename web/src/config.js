// The hub the page connects to. Empty means this page's own host. A page
// deployed on a different host from its hub sets the hub's address here.
export const HUB_URL = "";

// Where the classifier files come from: a pinned Hugging Face revision.
// scripts/fetch-models.sh puts the same files in web/models/ for the tests and the native drone.
export const CLASSIFIER_MODEL_BASE = "https://huggingface.co/idle-intelligence/inference-at-home/resolve/aba71068d8c3b1c22c4fc4e3bfdd9f8478b728fc/classifiers/swarm-8x8";
// The classifier's name and size, as a tab that only classifies registers with the hub.
export const CLASSIFIER_MODEL = "bge-small-int8";
export const CLASSIFIER_MODEL_SIZE = "33M";
