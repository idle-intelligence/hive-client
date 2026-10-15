use candle_core::{Device, Tensor, DType};
use candle_nn::VarBuilder;
use candle_transformers::models::bert::{BertModel, Config};
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;
use std::collections::HashMap;

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

// Use JsError for WASM, Box<dyn Error> for native
#[cfg(target_arch = "wasm32")]
type ClassifierError = JsError;
#[cfg(not(target_arch = "wasm32"))]
type ClassifierError = Box<dyn std::error::Error>;

// Helper to convert errors
#[cfg(target_arch = "wasm32")]
fn to_error(msg: String) -> ClassifierError {
    JsError::new(&msg)
}
#[cfg(not(target_arch = "wasm32"))]
fn to_error(msg: String) -> ClassifierError {
    Box::from(msg)
}

// Helper for logging (WASM vs native)
#[cfg(target_arch = "wasm32")]
fn log(msg: &str) {
    web_sys::console::log_1(&wasm_bindgen::JsValue::from_str(msg));
}
#[cfg(not(target_arch = "wasm32"))]
fn log(msg: &str) {
    eprintln!("{}", msg);
}


#[derive(Debug, Deserialize)]
struct ModelConfig {
    hidden_size: usize,
    #[serde(default = "default_num_labels")]
    num_labels: usize,
    #[serde(default)]
    id2label: Option<HashMap<String, String>>,
}

fn default_num_labels() -> usize {
    2
}

#[derive(Debug, Serialize, Deserialize)]
struct ClassificationResult {
    scores: HashMap<String, f32>,
    label: String,
    score: f32,
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
pub struct Classifier {
    model: BertModel,
    pooler_weight: Option<Tensor>,
    pooler_bias: Option<Tensor>,
    classifier_weight: Tensor,
    classifier_bias: Tensor,
    tokenizer: Tokenizer,
    device: Device,
    labels: Vec<String>,
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
impl Classifier {
    /// Load model from bytes (fetched by JS side).
    /// model_bytes: the model.safetensors content
    /// config_bytes: the config.json content
    /// tokenizer_bytes: the tokenizer.json content
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(constructor))]
    pub fn new(
        model_bytes: &[u8],
        config_bytes: &[u8],
        tokenizer_bytes: &[u8],
    ) -> Result<Classifier, ClassifierError> {
        log("[classifier] new() starting");
        log(&format!("[classifier] model_bytes: {} bytes", model_bytes.len()));
        log(&format!("[classifier] config_bytes: {} bytes", config_bytes.len()));
        log(&format!("[classifier] tokenizer_bytes: {} bytes", tokenizer_bytes.len()));

        let device = Device::Cpu;
        log("[classifier] Device::Cpu created");

        // Parse config
        log("[classifier] Parsing config.json...");
        let model_config: ModelConfig = serde_json::from_slice(config_bytes)
            .map_err(|e| to_error(format!("config parse error: {e}")))?;
        log(&format!("[classifier] Config parsed: hidden_size={}, num_labels={}",
            model_config.hidden_size, model_config.num_labels));

        // Extract labels from id2label or use defaults
        log("[classifier] Extracting labels...");
        let labels = if let Some(id2label) = &model_config.id2label {
            log(&format!("[classifier] Found id2label with {} entries", id2label.len()));
            // Convert id2label map to sorted vector
            let mut label_pairs: Vec<_> = id2label.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
            label_pairs.sort_by_key(|(k, _)| k.parse::<usize>().unwrap_or(0));
            label_pairs.into_iter().map(|(_, v)| v).collect()
        } else if model_config.num_labels == 2 {
            log("[classifier] No id2label found, using default binary labels");
            // Default binary labels for dev
            vec!["other".to_string(), "swarm".to_string()]
        } else {
            log(&format!("[classifier] No id2label found, generating {} numeric labels", model_config.num_labels));
            // Generate numeric labels: "0", "1", ...
            (0..model_config.num_labels)
                .map(|i| i.to_string())
                .collect()
        };
        log(&format!("[classifier] Labels extracted: {:?}", labels));

        // Parse full HuggingFace config for BERT
        log("[classifier] Parsing full BERT config...");
        let bert_config: Config = serde_json::from_slice(config_bytes)
            .map_err(|e| to_error(format!("bert config parse error: {e}")))?;
        log(&format!("[classifier] BERT config parsed: vocab_size={}, num_hidden_layers={}, num_attention_heads={}",
            bert_config.vocab_size, bert_config.num_hidden_layers, bert_config.num_attention_heads));

        // Load weights from safetensors
        log("[classifier] Loading weights from safetensors...");
        let vb = VarBuilder::from_buffered_safetensors(
            model_bytes.to_vec(),
            DType::F32,
            &device,
        ).map_err(|e| to_error(format!("weight load error: {e}")))?;
        log("[classifier] VarBuilder created successfully");

        // Load BERT encoder
        log("[classifier] Loading BERT encoder...");
        let model = BertModel::load(vb.pp("bert"), &bert_config)
            .map_err(|e| to_error(format!("model load error: {e}")))?;
        log("[classifier] BERT encoder loaded successfully");

        // Load pooler weights (optional - some models don't have pooler)
        log("[classifier] Loading pooler layer...");
        let (pooler_weight, pooler_bias) = match (
            vb.get(&[model_config.hidden_size, model_config.hidden_size], "bert.pooler.dense.weight"),
            vb.get(model_config.hidden_size, "bert.pooler.dense.bias")
        ) {
            (Ok(w), Ok(b)) => {
                log(&format!("[classifier] Pooler found: weight shape={:?}, bias shape={:?}",
                    w.shape(), b.shape()));
                (Some(w), Some(b))
            }
            _ => {
                log("[classifier] No pooler layer found - skipping pooling (some models don't have pooler)");
                (None, None)
            }
        };

        // Load classification head weights (or use random fallback for dev)
        // HuggingFace saves these as "classifier.weight" and "classifier.bias"
        log("[classifier] Loading classification head...");
        let (classifier_weight, classifier_bias) = match (
            vb.get(&[model_config.num_labels, model_config.hidden_size], "classifier.weight"),
            vb.get(model_config.num_labels, "classifier.bias")
        ) {
            (Ok(w), Ok(b)) => {
                log(&format!("[classifier] Classification head found: weight shape={:?}, bias shape={:?}",
                    w.shape(), b.shape()));
                (w, b)
            }
            _ => {
                // Model has no classification head - use random weights for dev
                log("[classifier] No classification head found - using random weights (dev mode)");

                let weight = Tensor::randn(
                    0f32,
                    1f32,
                    &[model_config.num_labels, model_config.hidden_size],
                    &device
                )?;
                let bias = Tensor::zeros(&[model_config.num_labels], DType::F32, &device)?;
                log(&format!("[classifier] Random weights created: weight shape={:?}, bias shape={:?}",
                    weight.shape(), bias.shape()));
                (weight, bias)
            }
        };

        // Load tokenizer
        log("[classifier] Loading tokenizer...");
        let tokenizer = Tokenizer::from_bytes(tokenizer_bytes)
            .map_err(|e| to_error(format!("tokenizer error: {e}")))?;

        // Log vocab size if available
        let vocab_size = tokenizer.get_vocab_size(true);
        log(&format!("[classifier] Tokenizer loaded: vocab_size={}", vocab_size));

        log("[classifier] Classifier initialization complete");
        Ok(Classifier {
            model,
            pooler_weight,
            pooler_bias,
            classifier_weight,
            classifier_bias,
            tokenizer,
            device,
            labels,
        })
    }

    /// Classify a single input string.
    /// Returns JSON: { "scores": { "general": 0.03, "swarm": 0.97 }, "label": "swarm", "score": 0.97 }
    pub fn classify(&self, text: &str) -> Result<String, ClassifierError> {
        log(&format!("[classify] Starting classification for text (len={}): {:?}", text.len(), text));

        // Tokenize
        log("[classify] Tokenizing...");
        let encoding = self.tokenizer.encode(text, true)
            .map_err(|e| to_error(format!("tokenize error: {e}")))?;

        let token_ids = encoding.get_ids();
        let type_ids = encoding.get_type_ids();
        let attention_mask = encoding.get_attention_mask();
        log(&format!("[classify] Tokenized: {} tokens", token_ids.len()));
        log(&format!("[classify] Token IDs (first 10): {:?}", &token_ids[..token_ids.len().min(10)]));

        log("[classify] Creating input tensors...");
        let token_ids = Tensor::new(token_ids, &self.device)?
            .unsqueeze(0)?;  // batch dim
        let type_ids = Tensor::new(type_ids, &self.device)?
            .unsqueeze(0)?;
        let attention_mask = Tensor::new(attention_mask, &self.device)?
            .unsqueeze(0)?;  // batch dim
        log(&format!("[classify] token_ids shape: {:?}", token_ids.shape()));
        log(&format!("[classify] type_ids shape: {:?}", type_ids.shape()));
        log(&format!("[classify] attention_mask shape: {:?}", attention_mask.shape()));

        // Forward pass through BERT
        log("[classify] Running BERT forward pass...");
        let output = self.model.forward(&token_ids, &type_ids, Some(&attention_mask))?;
        log(&format!("[classify] BERT output shape: {:?}", output.shape()));

        // Take [CLS] token embedding (first token)
        log("[classify] Extracting [CLS] token embedding...");
        let cls_output = output.get(0)?.get(0)?;  // [hidden_size]
        log(&format!("[classify] CLS output shape: {:?}", cls_output.shape()));

        // Pooler: dense + tanh (optional - some models don't have pooler)
        let pooled_output = if let (Some(pooler_w), Some(pooler_b)) = (&self.pooler_weight, &self.pooler_bias) {
            log("[classify] Running pooler layer...");
            let cls_unsqueezed = cls_output.unsqueeze(0)?;  // [1, hidden_size]
            let pooled = cls_unsqueezed
                .matmul(&pooler_w.t()?)?  // [1, hidden_size]
                .squeeze(0)?  // [hidden_size]
                .broadcast_add(pooler_b)?
                .tanh()?;
            log(&format!("[classify] Pooled output shape: {:?}", pooled.shape()));
            pooled
        } else {
            log("[classify] No pooler - using CLS output directly");
            cls_output
        };

        // Classification head: linear layer
        // Add batch dimension for matmul: [hidden_size] -> [1, hidden_size]
        log("[classify] Running classification head...");
        let pooled_output = pooled_output.unsqueeze(0)?;  // [1, hidden_size]
        log(&format!("[classify] Input to classifier shape: {:?}", pooled_output.shape()));
        log(&format!("[classify] Classifier weight shape: {:?}", self.classifier_weight.shape()));

        let logits = pooled_output
            .matmul(&self.classifier_weight.t()?)?  // [1, num_labels]
            .squeeze(0)?  // [num_labels]
            .broadcast_add(&self.classifier_bias)?;
        log(&format!("[classify] Logits shape: {:?}", logits.shape()));

        let logits_vec: Vec<f32> = logits.to_vec1()?;
        log(&format!("[classify] Raw logits: {:?}", logits_vec));

        // Softmax
        log("[classify] Applying softmax...");
        let probs = candle_nn::ops::softmax(&logits, 0)?;
        let probs_vec: Vec<f32> = probs.to_vec1()?;
        log(&format!("[classify] Softmax probs: {:?}", probs_vec));

        // Find best label
        log("[classify] Finding best label...");
        let (best_idx, &best_score) = probs_vec.iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap();
        log(&format!("[classify] Best label: {} (idx={}, score={:.4})", self.labels[best_idx], best_idx, best_score));

        // Build full scores map
        let scores: HashMap<String, f32> = self.labels.iter()
            .zip(probs_vec.iter())
            .map(|(label, &score)| (label.clone(), score))
            .collect();

        let result = ClassificationResult {
            scores,
            label: self.labels[best_idx].clone(),
            score: best_score,
        };

        log(&format!("[classify] Classification complete: label={}, score={:.4}", result.label, result.score));

        serde_json::to_string(&result)
            .map_err(|e| to_error(format!("json serialize error: {e}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::tensor::{Dtype, TensorView};
    use tokenizers::{
        models::wordpiece::WordPiece,
        normalizers::BertNormalizer, pre_tokenizers::bert::BertPreTokenizer,
        processors::bert::BertProcessing,
    };
    use std::collections::HashMap;

    /// Test dimensions: tiny model for fast tests
    const HIDDEN_SIZE: usize = 32;
    const INTERMEDIATE_SIZE: usize = 64;
    const NUM_LAYERS: usize = 1;
    const NUM_ATTENTION_HEADS: usize = 2;
    const VOCAB_SIZE: usize = 100;
    const MAX_POSITION_EMBEDDINGS: usize = 32;
    const TYPE_VOCAB_SIZE: usize = 2;
    const NUM_LABELS: usize = 4;

    /// Generate a tiny BERT model in safetensors format
    fn generate_dummy_model() -> Vec<u8> {
        // Store all tensor data to keep it alive
        let mut tensor_data: Vec<Vec<u8>> = Vec::new();
        let mut tensor_names: Vec<String> = Vec::new();
        let mut tensor_shapes: Vec<Vec<usize>> = Vec::new();

        // Simple pseudo-random generator for test weights
        let mut seed = 42u32;
        let mut next_f32 = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let val = (seed as f32 / u32::MAX as f32) * 0.02 - 0.01; // Range [-0.01, 0.01]
            val
        };

        // Helper to create a tensor
        let mut add_tensor = |name: &str, shape: &[usize]| {
            let size: usize = shape.iter().product();
            // Use pseudo-random values for better numerical stability
            let data_f32: Vec<f32> = (0..size).map(|_| next_f32()).collect();
            // Convert f32 to bytes
            let data_bytes: Vec<u8> = data_f32.iter()
                .flat_map(|f| f.to_le_bytes())
                .collect();
            tensor_data.push(data_bytes);
            tensor_names.push(name.to_string());
            tensor_shapes.push(shape.to_vec());
        };

        // Embeddings
        add_tensor("bert.embeddings.word_embeddings.weight", &[VOCAB_SIZE, HIDDEN_SIZE]);
        add_tensor("bert.embeddings.position_embeddings.weight", &[MAX_POSITION_EMBEDDINGS, HIDDEN_SIZE]);
        add_tensor("bert.embeddings.token_type_embeddings.weight", &[TYPE_VOCAB_SIZE, HIDDEN_SIZE]);
        add_tensor("bert.embeddings.LayerNorm.weight", &[HIDDEN_SIZE]);
        add_tensor("bert.embeddings.LayerNorm.bias", &[HIDDEN_SIZE]);

        // Encoder layers
        for i in 0..NUM_LAYERS {
            let prefix = format!("bert.encoder.layer.{i}");

            // Attention
            add_tensor(&format!("{prefix}.attention.self.query.weight"), &[HIDDEN_SIZE, HIDDEN_SIZE]);
            add_tensor(&format!("{prefix}.attention.self.query.bias"), &[HIDDEN_SIZE]);
            add_tensor(&format!("{prefix}.attention.self.key.weight"), &[HIDDEN_SIZE, HIDDEN_SIZE]);
            add_tensor(&format!("{prefix}.attention.self.key.bias"), &[HIDDEN_SIZE]);
            add_tensor(&format!("{prefix}.attention.self.value.weight"), &[HIDDEN_SIZE, HIDDEN_SIZE]);
            add_tensor(&format!("{prefix}.attention.self.value.bias"), &[HIDDEN_SIZE]);
            add_tensor(&format!("{prefix}.attention.output.dense.weight"), &[HIDDEN_SIZE, HIDDEN_SIZE]);
            add_tensor(&format!("{prefix}.attention.output.dense.bias"), &[HIDDEN_SIZE]);
            add_tensor(&format!("{prefix}.attention.output.LayerNorm.weight"), &[HIDDEN_SIZE]);
            add_tensor(&format!("{prefix}.attention.output.LayerNorm.bias"), &[HIDDEN_SIZE]);

            // Intermediate + output
            add_tensor(&format!("{prefix}.intermediate.dense.weight"), &[INTERMEDIATE_SIZE, HIDDEN_SIZE]);
            add_tensor(&format!("{prefix}.intermediate.dense.bias"), &[INTERMEDIATE_SIZE]);
            add_tensor(&format!("{prefix}.output.dense.weight"), &[HIDDEN_SIZE, INTERMEDIATE_SIZE]);
            add_tensor(&format!("{prefix}.output.dense.bias"), &[HIDDEN_SIZE]);
            add_tensor(&format!("{prefix}.output.LayerNorm.weight"), &[HIDDEN_SIZE]);
            add_tensor(&format!("{prefix}.output.LayerNorm.bias"), &[HIDDEN_SIZE]);
        }

        // Pooler layer
        add_tensor("bert.pooler.dense.weight", &[HIDDEN_SIZE, HIDDEN_SIZE]);
        add_tensor("bert.pooler.dense.bias", &[HIDDEN_SIZE]);

        // Classification head
        add_tensor("classifier.weight", &[NUM_LABELS, HIDDEN_SIZE]);
        add_tensor("classifier.bias", &[NUM_LABELS]);

        // Now build TensorViews from the stored data
        let tensor_views: Vec<(&str, TensorView)> = tensor_names.iter()
            .enumerate()
            .map(|(i, name)| {
                let view = TensorView::new(
                    Dtype::F32,
                    tensor_shapes[i].clone(),
                    &tensor_data[i]
                ).unwrap();
                (name.as_str(), view)
            })
            .collect();

        // Serialize to safetensors format
        safetensors::tensor::serialize(tensor_views, &None).unwrap()
    }

    /// Generate a minimal tokenizer
    fn generate_dummy_tokenizer() -> Vec<u8> {
        use tokenizers::{Tokenizer as TokenizerImpl, decoders::wordpiece::WordPiece as WordPieceDecoder};

        // Build a simple vocab
        let mut vocab = HashMap::new();
        vocab.insert("[PAD]".to_string(), 0);
        vocab.insert("[UNK]".to_string(), 1);
        vocab.insert("[CLS]".to_string(), 2);
        vocab.insert("[SEP]".to_string(), 3);
        vocab.insert("[MASK]".to_string(), 4);

        // Add some common tokens
        for i in 5..VOCAB_SIZE {
            vocab.insert(format!("word{i}"), i as u32);
        }

        let wordpiece = WordPiece::builder()
            .vocab(vocab)
            .unk_token("[UNK]".to_string())
            .build()
            .unwrap();

        let mut tokenizer = TokenizerImpl::new(wordpiece);
        tokenizer.with_normalizer(Some(BertNormalizer::default()));
        tokenizer.with_pre_tokenizer(Some(BertPreTokenizer));
        tokenizer.with_post_processor(Some(BertProcessing::new(
            ("[SEP]".to_string(), 3),
            ("[CLS]".to_string(), 2),
        )));
        tokenizer.with_decoder(Some(WordPieceDecoder::default()));

        serde_json::to_vec(&tokenizer).unwrap()
    }

    /// Generate a matching config.json
    fn generate_dummy_config() -> Vec<u8> {
        let config = serde_json::json!({
            "hidden_size": HIDDEN_SIZE,
            "intermediate_size": INTERMEDIATE_SIZE,
            "num_hidden_layers": NUM_LAYERS,
            "num_attention_heads": NUM_ATTENTION_HEADS,
            "vocab_size": VOCAB_SIZE,
            "max_position_embeddings": MAX_POSITION_EMBEDDINGS,
            "type_vocab_size": TYPE_VOCAB_SIZE,
            "num_labels": NUM_LABELS,
            "id2label": {
                "0": "other",
                "1": "swarm",
                "2": "time",
                "3": "weather"
            },
            "hidden_act": "gelu",
            "hidden_dropout_prob": 0.1,
            "attention_probs_dropout_prob": 0.1,
            "layer_norm_eps": 1e-12,
            "initializer_range": 0.02,
            "pad_token_id": 0,
        });

        serde_json::to_vec(&config).unwrap()
    }

    #[test]
    fn test_load_and_classify() {
        // Generate test data
        let model_bytes = generate_dummy_model();
        let config_bytes = generate_dummy_config();
        let tokenizer_bytes = generate_dummy_tokenizer();

        // Load classifier
        let classifier = Classifier::new(&model_bytes, &config_bytes, &tokenizer_bytes)
            .expect("Failed to create classifier");

        // Test classification
        let result_json = classifier.classify("hello world")
            .expect("Failed to classify");

        // Parse result
        let result: ClassificationResult = serde_json::from_str(&result_json)
            .expect("Failed to parse result JSON");

        // Verify structure
        assert!(result.scores.contains_key("other"), "Missing 'other' in scores");
        assert!(result.scores.contains_key("swarm"), "Missing 'swarm' in scores");
        assert!(result.scores.contains_key("time"), "Missing 'time' in scores");
        assert!(result.scores.contains_key("weather"), "Missing 'weather' in scores");
        assert!(
            result.label == "other" || result.label == "swarm" || result.label == "time" || result.label == "weather",
            "Invalid label: {}", result.label
        );
        assert!(result.score > 0.0 && result.score <= 1.0, "Score out of range");

        // Verify scores sum to ~1.0 (softmax output)
        let sum: f32 = result.scores.values().sum();
        assert!((sum - 1.0).abs() < 0.01, "Scores don't sum to 1.0: {}", sum);

        println!("✓ Classification successful: label={}, score={:.3}", result.label, result.score);
        println!("✓ Scores: {:?}", result.scores);
    }

    #[test]
    fn test_multiple_classifications() {
        // Generate test data
        let model_bytes = generate_dummy_model();
        let config_bytes = generate_dummy_config();
        let tokenizer_bytes = generate_dummy_tokenizer();

        let classifier = Classifier::new(&model_bytes, &config_bytes, &tokenizer_bytes)
            .expect("Failed to create classifier");

        // Test multiple inputs
        let inputs = vec![
            "test input one",
            "another test",
            "short",
            "a slightly longer test input with more tokens",
        ];

        for input in inputs {
            let result_json = classifier.classify(input)
                .expect(&format!("Failed to classify: {}", input));

            let result: ClassificationResult = serde_json::from_str(&result_json)
                .expect("Failed to parse result");

            assert!(result.score > 0.0, "Invalid score for input: {}", input);
            println!("✓ Classified '{}' as '{}' (score: {:.3})", input, result.label, result.score);
        }
    }

    #[test]
    fn test_empty_input() {
        let model_bytes = generate_dummy_model();
        let config_bytes = generate_dummy_config();
        let tokenizer_bytes = generate_dummy_tokenizer();

        let classifier = Classifier::new(&model_bytes, &config_bytes, &tokenizer_bytes)
            .expect("Failed to create classifier");

        // Empty string should still work (tokenizer adds [CLS] and [SEP])
        let result = classifier.classify("");
        assert!(result.is_ok(), "Empty input should not fail");
        println!("✓ Empty input handled correctly");
    }

    #[test]
    fn inspect_real_model() {
        use safetensors::SafeTensors;
        use std::fs;

        // Path to the real model file
        let model_path = concat!(env!("CARGO_MANIFEST_DIR"), "/../public/models/model.safetensors");

        println!("\n=== INSPECTING REAL MODEL FILE ===");
        println!("Path: {}", model_path);

        // Read the file
        let model_bytes = match fs::read(model_path) {
            Ok(bytes) => {
                println!("File size: {} bytes ({:.2} MB)", bytes.len(), bytes.len() as f64 / 1_048_576.0);
                bytes
            }
            Err(e) => {
                println!("⚠️  Could not read model file: {}", e);
                println!("This test only works if the real model file exists at {}", model_path);
                return;
            }
        };

        // Parse safetensors
        let tensors = SafeTensors::deserialize(&model_bytes)
            .expect("Failed to parse safetensors");

        println!("\n=== ALL TENSORS ({} total) ===", tensors.names().len());

        let mut tensor_names: Vec<_> = tensors.names().into_iter().collect();
        tensor_names.sort();

        let mut has_pooler_weight = false;
        let mut has_pooler_bias = false;

        for name in &tensor_names {
            let tensor_view = tensors.tensor(name).expect("Failed to get tensor");
            let shape = tensor_view.shape();
            println!("{:60} {:?}", name, shape);

            if name == &"bert.pooler.dense.weight" {
                has_pooler_weight = true;
            }
            if name == &"bert.pooler.dense.bias" {
                has_pooler_bias = true;
            }
        }

        println!("\n=== POOLER CHECK ===");
        println!("bert.pooler.dense.weight present: {}", has_pooler_weight);
        println!("bert.pooler.dense.bias present:   {}", has_pooler_bias);

        println!("\n=== CLASSIFICATION HEAD CHECK ===");
        let has_classifier_weight = tensor_names.iter().any(|n| n == &"classifier.weight");
        let has_classifier_bias = tensor_names.iter().any(|n| n == &"classifier.bias");
        println!("classifier.weight present: {}", has_classifier_weight);
        println!("classifier.bias present:   {}", has_classifier_bias);
    }
}
