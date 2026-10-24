// The hub the page connects to. Empty means this page's own host. A page
// deployed on a different host from its hub sets the hub's address here.
export const HUB_URL = "";

// Where the classifier files come from: the copy that scripts/fetch-models.sh
// puts in web/models/. A URL works the same way.
export const CLASSIFIER_MODEL_BASE = "../models";
