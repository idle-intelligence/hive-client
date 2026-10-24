use candle_core::{Device, Tensor, DType};
use candle_nn::VarBuilder;
use candle_transformers::models::bert::{BertModel, Config};
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use tokenizers::{Tokenizer, TruncationParams};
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


// A Rust panic would otherwise surface in the browser as "unreachable".
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(start)]
fn start() {
    std::panic::set_hook(Box::new(|info| {
        web_sys::console::error_1(&wasm_bindgen::JsValue::from_str(&info.to_string()));
    }));
}

#[derive(Debug, Deserialize)]
struct ModelConfig {
    hidden_size: usize,
    num_labels: usize,
    id2label: HashMap<String, String>,
    temperature_domain: f32,
    temperature_sub: f32,
    max_length: usize,
}

/// Domains in the model, and subs in each: the cells are an 8 by 8 table.
const DOMAINS: usize = 8;
const SUBS: usize = 8;

fn softmax(logits: &[f32], temperature: f32) -> Vec<f32> {
    let scaled: Vec<f32> = logits.iter().map(|l| l / temperature).collect();
    let max = scaled.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = scaled.iter().map(|l| (l - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    exps.into_iter().map(|e| e / sum).collect()
}

/// The 64 cell scores, domain-major: the score at `domain * 8 + sub` is
/// p(domain) * p(sub | domain), the sub softmax taken over that domain's 8 subs.
fn cell_scores(
    domain_logits: &[f32],
    sub_logits: &[f32],
    temperature_domain: f32,
    temperature_sub: f32,
) -> Vec<f32> {
    let domains = softmax(domain_logits, temperature_domain);
    let mut scores = Vec::with_capacity(DOMAINS * SUBS);
    for (d, p_domain) in domains.iter().enumerate() {
        let subs = softmax(&sub_logits[d * SUBS..(d + 1) * SUBS], temperature_sub);
        scores.extend(subs.iter().map(|p_sub| p_domain * p_sub));
    }
    scores
}

/// Every tensor of the model file as f32. A tensor stored as int8 comes with a
/// tensor named `<name>.scale` holding one f32 scale per row, and its values are
/// int8 * the scale of their row. Tensors stored as f32 are read as they are.
fn load_tensors(bytes: &[u8], device: &Device) -> Result<HashMap<String, Tensor>, String> {
    let file = SafeTensors::deserialize(bytes).map_err(|e| format!("safetensors: {e}"))?;
    let mut tensors = HashMap::new();
    for (name, view) in file.tensors() {
        let shape = view.shape().to_vec();
        let tensor = match view.dtype() {
            Dtype::F32 => {
                if let Some(base) = name.strip_suffix(".scale") {
                    if file.tensor(base).map(|t| t.dtype() == Dtype::I8).unwrap_or(false) {
                        continue;
                    }
                }
                Tensor::from_raw_buffer(view.data(), DType::F32, &shape, device)
                    .map_err(|e| format!("{name}: {e}"))?
            }
            Dtype::I8 => {
                let scale = file
                    .tensor(&format!("{name}.scale"))
                    .map_err(|_| format!("{name} is int8 and has no {name}.scale"))?;
                let rows = shape[0];
                if scale.dtype() != Dtype::F32 || scale.shape() != [rows] {
                    return Err(format!("{name}.scale must be f32 with one value per row ({rows})"));
                }
                let cols = shape[1..].iter().product::<usize>();
                let scales = scale.data().chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
                let values: Vec<f32> = view
                    .data()
                    .chunks_exact(cols)
                    .zip(scales)
                    .flat_map(|(row, s)| row.iter().map(move |&q| q as i8 as f32 * s))
                    .collect();
                Tensor::from_vec(values, shape, device).map_err(|e| format!("{name}: {e}"))?
            }
            other => return Err(format!("{name} has dtype {other:?}, only f32 and int8 are read")),
        };
        tensors.insert(name, tensor);
    }
    Ok(tensors)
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
    pooler_weight: Tensor,
    pooler_bias: Tensor,
    domain_weight: Tensor,
    domain_bias: Tensor,
    sub_weight: Tensor,
    sub_bias: Tensor,
    temperature_domain: f32,
    temperature_sub: f32,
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

        if model_config.num_labels != DOMAINS * SUBS {
            return Err(to_error(format!(
                "num_labels is {}, the cells are {DOMAINS} by {SUBS}",
                model_config.num_labels
            )));
        }
        if !(model_config.temperature_domain > 0.0 && model_config.temperature_sub > 0.0) {
            return Err(to_error("temperature_domain and temperature_sub must be positive".to_string()));
        }

        // Labels come from id2label, which must name every class.
        let mut label_pairs = Vec::with_capacity(model_config.id2label.len());
        for (k, v) in &model_config.id2label {
            let id: usize = k.parse()
                .map_err(|_| to_error(format!("config id2label has a non-numeric id: {k}")))?;
            label_pairs.push((id, v.clone()));
        }
        label_pairs.sort_by_key(|(id, _)| *id);
        if label_pairs.len() != model_config.num_labels
            || label_pairs.iter().enumerate().any(|(i, (id, _))| i != *id)
        {
            return Err(to_error(format!(
                "config id2label does not give ids 0..{} for num_labels={}",
                model_config.num_labels, model_config.num_labels
            )));
        }
        let labels: Vec<String> = label_pairs.into_iter().map(|(_, v)| v).collect();
        log(&format!("[classifier] Labels extracted: {:?}", labels));

        // Parse full HuggingFace config for BERT
        log("[classifier] Parsing full BERT config...");
        // The exported config leaves out layer_norm_eps and pad_token_id; BERT's defaults are 1e-12 and 0.
        let mut bert_json: serde_json::Value = serde_json::from_slice(config_bytes)
            .map_err(|e| to_error(format!("bert config parse error: {e}")))?;
        if let Some(fields) = bert_json.as_object_mut() {
            fields.entry("layer_norm_eps").or_insert(serde_json::json!(1e-12));
            fields.entry("pad_token_id").or_insert(serde_json::json!(0));
        }
        let bert_config: Config = serde_json::from_value(bert_json)
            .map_err(|e| to_error(format!("bert config parse error: {e}")))?;
        log(&format!("[classifier] BERT config parsed: vocab_size={}, num_hidden_layers={}, num_attention_heads={}",
            bert_config.vocab_size, bert_config.num_hidden_layers, bert_config.num_attention_heads));

        // Load weights from safetensors
        log("[classifier] Loading weights from safetensors...");
        let tensors = load_tensors(model_bytes, &device)
            .map_err(|e| to_error(format!("weight load error: {e}")))?;
        let vb = VarBuilder::from_tensors(tensors, DType::F32, &device);
        log("[classifier] VarBuilder created successfully");

        // Load BERT encoder
        log("[classifier] Loading BERT encoder...");
        let model = BertModel::load(vb.pp("bert"), &bert_config)
            .map_err(|e| to_error(format!("model load error: {e}")))?;
        log("[classifier] BERT encoder loaded successfully");

        // Pooler and classification head must be in the file.
        let pooler_weight = vb.get(&[model_config.hidden_size, model_config.hidden_size], "bert.pooler.dense.weight")
            .map_err(|e| to_error(format!("pooler weight missing or wrong shape: {e}")))?;
        let pooler_bias = vb.get(model_config.hidden_size, "bert.pooler.dense.bias")
            .map_err(|e| to_error(format!("pooler bias missing or wrong shape: {e}")))?;
        let domain_weight = vb.get(&[DOMAINS, model_config.hidden_size], "domain_head.weight")
            .map_err(|e| to_error(format!("domain head weight missing or wrong shape: {e}")))?;
        let domain_bias = vb.get(DOMAINS, "domain_head.bias")
            .map_err(|e| to_error(format!("domain head bias missing or wrong shape: {e}")))?;
        let sub_weight = vb.get(&[DOMAINS * SUBS, model_config.hidden_size], "sub_head.weight")
            .map_err(|e| to_error(format!("sub head weight missing or wrong shape: {e}")))?;
        let sub_bias = vb.get(DOMAINS * SUBS, "sub_head.bias")
            .map_err(|e| to_error(format!("sub head bias missing or wrong shape: {e}")))?;

        // Load tokenizer
        log("[classifier] Loading tokenizer...");
        let mut tokenizer = Tokenizer::from_bytes(tokenizer_bytes)
            .map_err(|e| to_error(format!("tokenizer error: {e}")))?;
        // Inputs are cut to max_length tokens, [CLS] and [SEP] included, as in training.
        tokenizer
            .with_truncation(Some(TruncationParams { max_length: model_config.max_length, ..Default::default() }))
            .map_err(|e| to_error(format!("tokenizer truncation error: {e}")))?;

        // Log vocab size if available
        let vocab_size = tokenizer.get_vocab_size(true);
        log(&format!("[classifier] Tokenizer loaded: vocab_size={}", vocab_size));

        log("[classifier] Classifier initialization complete");
        Ok(Classifier {
            model,
            pooler_weight,
            pooler_bias,
            domain_weight,
            domain_bias,
            sub_weight,
            sub_bias,
            temperature_domain: model_config.temperature_domain,
            temperature_sub: model_config.temperature_sub,
            tokenizer,
            device,
            labels,
        })
    }

    /// Classify a single input string.
    /// Returns JSON: { "scores": { "world:geography": 0.96, ... 64 cells }, "label": "world:geography", "score": 0.96 }
    /// where each score is p(domain) * p(sub | domain) and the label is the best cell.
    pub fn classify(&self, text: &str) -> Result<String, ClassifierError> {
        // Tokenize
        let encoding = self.tokenizer.encode(text, true)
            .map_err(|e| to_error(format!("tokenize error: {e}")))?;

        let token_ids = encoding.get_ids();
        let type_ids = encoding.get_type_ids();
        let attention_mask = encoding.get_attention_mask();

        let token_ids = Tensor::new(token_ids, &self.device)?
            .unsqueeze(0)?;  // batch dim
        let type_ids = Tensor::new(type_ids, &self.device)?
            .unsqueeze(0)?;
        let attention_mask = Tensor::new(attention_mask, &self.device)?
            .unsqueeze(0)?;  // batch dim

        // Forward pass through BERT
        let output = self.model.forward(&token_ids, &type_ids, Some(&attention_mask))?;

        // Take [CLS] token embedding (first token)
        let cls_output = output.get(0)?.get(0)?;  // [hidden_size]

        // Pooler: dense + tanh
        let pooled_output = cls_output.unsqueeze(0)?  // [1, hidden_size]
            .matmul(&self.pooler_weight.t()?)?
            .squeeze(0)?  // [hidden_size]
            .broadcast_add(&self.pooler_bias)?
            .tanh()?;

        // Both heads: linear layers on the pooled vector
        let pooled_output = pooled_output.unsqueeze(0)?;  // [1, hidden_size]

        let domain_logits: Vec<f32> = pooled_output
            .matmul(&self.domain_weight.t()?)?
            .squeeze(0)?
            .broadcast_add(&self.domain_bias)?
            .to_vec1()?;
        let sub_logits: Vec<f32> = pooled_output
            .matmul(&self.sub_weight.t()?)?
            .squeeze(0)?
            .broadcast_add(&self.sub_bias)?
            .to_vec1()?;

        let probs_vec = cell_scores(&domain_logits, &sub_logits, self.temperature_domain, self.temperature_sub);

        // Find best label
        let (best_idx, &best_score) = probs_vec.iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap();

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
    const NUM_LABELS: usize = 64;

    /// Generate a tiny BERT model in safetensors format
    fn generate_dummy_model() -> Vec<u8> {
        generate_dummy_model_without(&[])
    }

    /// The same model with the named tensors left out
    fn generate_dummy_model_without(skip: &[&str]) -> Vec<u8> {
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
            if skip.contains(&name) {
                return;
            }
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

        // Domain and sub heads
        add_tensor("domain_head.weight", &[8, HIDDEN_SIZE]);
        add_tensor("domain_head.bias", &[8]);
        add_tensor("sub_head.weight", &[NUM_LABELS, HIDDEN_SIZE]);
        add_tensor("sub_head.bias", &[NUM_LABELS]);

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
        safetensors::tensor::serialize(tensor_views, None).unwrap()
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
            "id2label": (0..64)
                .map(|i| (i.to_string(), format!("d{}:s{}", i / 8, i % 8)))
                .collect::<HashMap<_, _>>(),
            "temperature_domain": 1.3,
            "temperature_sub": 1.1,
            "max_length": MAX_POSITION_EMBEDDINGS,
            "hidden_act": "gelu",
            "hidden_dropout_prob": 0.1,
            "attention_probs_dropout_prob": 0.1,
            "layer_norm_eps": 1e-12,
            "initializer_range": 0.02,
            "pad_token_id": 0,
        });

        serde_json::to_vec(&config).unwrap()
    }

    /// The f32 model with every 2-D tensor stored as int8 plus one f32 scale per row
    /// (scale = max |row| / 127), and the f32 model holding those same rounded weights.
    /// `keep_scales` false leaves the scales out.
    fn quantize_dummy_model(f32_model: &[u8], keep_scales: bool) -> (Vec<u8>, Vec<u8>) {
        let file = safetensors::SafeTensors::deserialize(f32_model).unwrap();
        let mut quantized: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut rounded: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
        for (name, view) in file.tensors() {
            let shape = view.shape().to_vec();
            let values: Vec<f32> = view.data().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
            if shape.len() != 2 {
                quantized.push((name.clone(), Dtype::F32, shape.clone(), view.data().to_vec()));
                rounded.push((name, Dtype::F32, shape, view.data().to_vec()));
                continue;
            }
            let (mut q, mut scales, mut dq) = (Vec::new(), Vec::new(), Vec::new());
            for row in values.chunks_exact(shape[1]) {
                let s = row.iter().fold(0.0f32, |m, v| m.max(v.abs())) / 127.0;
                for v in row {
                    let qi = (v / s).round().clamp(-127.0, 127.0) as i8;
                    q.push(qi as u8);
                    dq.extend((qi as f32 * s).to_le_bytes());
                }
                scales.extend(s.to_le_bytes());
            }
            if keep_scales {
                quantized.push((format!("{name}.scale"), Dtype::F32, vec![shape[0]], scales));
            }
            quantized.push((name.clone(), Dtype::I8, shape.clone(), q));
            rounded.push((name, Dtype::F32, shape, dq));
        }
        let write = |tensors: &Vec<(String, Dtype, Vec<usize>, Vec<u8>)>| {
            let views: Vec<(&str, TensorView)> = tensors
                .iter()
                .map(|(n, d, s, b)| (n.as_str(), TensorView::new(*d, s.clone(), b).unwrap()))
                .collect();
            safetensors::tensor::serialize(views, None).unwrap()
        };
        (write(&quantized), write(&rounded))
    }

    #[test]
    fn int8_model_reads_as_its_rounded_f32_weights() {
        let (int8_model, rounded_model) = quantize_dummy_model(&generate_dummy_model(), true);
        let int8 = Classifier::new(&int8_model, &generate_dummy_config(), &generate_dummy_tokenizer()).unwrap();
        let f32 = Classifier::new(&rounded_model, &generate_dummy_config(), &generate_dummy_tokenizer()).unwrap();
        for text in ["word5 word6 word7", "", "word42"] {
            let a: ClassificationResult = serde_json::from_str(&int8.classify(text).unwrap()).unwrap();
            let b: ClassificationResult = serde_json::from_str(&f32.classify(text).unwrap()).unwrap();
            assert_eq!(a.label, b.label);
            for (cell, score) in &a.scores {
                assert!((score - b.scores[cell]).abs() < 1e-6, "{cell}: {score} against {}", b.scores[cell]);
            }
        }
    }

    #[test]
    fn int8_tensor_without_scale_fails() {
        let (int8_model, _) = quantize_dummy_model(&generate_dummy_model(), false);
        let err = load_error(int8_model, generate_dummy_config());
        assert!(err.contains(".scale"), "{err}");
    }

    #[test]
    fn long_input_is_cut_to_max_length() {
        let classifier = Classifier::new(&generate_dummy_model(), &generate_dummy_config(), &generate_dummy_tokenizer()).unwrap();
        let long = vec!["word7"; 4 * MAX_POSITION_EMBEDDINGS].join(" ");
        assert!(classifier.classify(&long).is_ok());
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
        assert_eq!(result.scores.len(), 64);
        assert!(result.scores.contains_key(&result.label), "Invalid label: {}", result.label);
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

    fn load_error(model: Vec<u8>, config: Vec<u8>) -> String {
        match Classifier::new(&model, &config, &generate_dummy_tokenizer()) {
            Ok(_) => panic!("loading an incomplete model must fail"),
            Err(e) => e.to_string(),
        }
    }

    #[test]
    fn missing_pooler_fails() {
        let err = load_error(
            generate_dummy_model_without(&["bert.pooler.dense.weight", "bert.pooler.dense.bias"]),
            generate_dummy_config(),
        );
        assert!(err.contains("pooler"), "{err}");
    }

    #[test]
    fn missing_domain_head_fails() {
        let err = load_error(
            generate_dummy_model_without(&["domain_head.weight", "domain_head.bias"]),
            generate_dummy_config(),
        );
        assert!(err.contains("domain head"), "{err}");
    }

    #[test]
    fn missing_sub_head_fails() {
        let err = load_error(
            generate_dummy_model_without(&["sub_head.weight", "sub_head.bias"]),
            generate_dummy_config(),
        );
        assert!(err.contains("sub head"), "{err}");
    }

    #[test]
    fn missing_temperature_fails() {
        let mut config: serde_json::Value = serde_json::from_slice(&generate_dummy_config()).unwrap();
        config.as_object_mut().unwrap().remove("temperature_sub");
        let err = load_error(generate_dummy_model(), serde_json::to_vec(&config).unwrap());
        assert!(err.contains("temperature_sub"), "{err}");
    }

    #[test]
    fn a_single_head_model_is_refused() {
        let mut config: serde_json::Value = serde_json::from_slice(&generate_dummy_config()).unwrap();
        config["num_labels"] = serde_json::json!(4);
        config["id2label"] = serde_json::json!({"0": "a", "1": "b", "2": "c", "3": "d"});
        let err = load_error(generate_dummy_model(), serde_json::to_vec(&config).unwrap());
        assert!(err.contains("num_labels"), "{err}");
    }

    #[test]
    fn cell_scores_are_domain_times_sub_within_the_domain() {
        // Domain 1 is the likely one; within it, sub 3 is the likely one.
        let mut domain = vec![0.0f32; 8];
        domain[1] = 4.0;
        let mut sub = vec![0.0f32; 64];
        sub[8 + 3] = 4.0;
        let scores = cell_scores(&domain, &sub, 1.0, 1.0);
        assert_eq!(scores.len(), 64);
        assert!((scores.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        let best = scores.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
        assert_eq!(best, 8 + 3);
        // Each domain's block sums to that domain's probability.
        let p_domain = softmax(&domain, 1.0);
        for d in 0..8 {
            let block: f32 = scores[d * 8..(d + 1) * 8].iter().sum();
            assert!((block - p_domain[d]).abs() < 1e-5);
        }
    }

    #[test]
    fn missing_id2label_fails() {
        let mut config: serde_json::Value = serde_json::from_slice(&generate_dummy_config()).unwrap();
        config.as_object_mut().unwrap().remove("id2label");
        let err = load_error(generate_dummy_model(), serde_json::to_vec(&config).unwrap());
        assert!(err.contains("id2label"), "{err}");
    }

    #[test]
    fn missing_num_labels_fails() {
        let mut config: serde_json::Value = serde_json::from_slice(&generate_dummy_config()).unwrap();
        config.as_object_mut().unwrap().remove("num_labels");
        let err = load_error(generate_dummy_model(), serde_json::to_vec(&config).unwrap());
        assert!(err.contains("num_labels"), "{err}");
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

    /// The Python reference (the exported model scored the way a runtime reads it) against this
    /// classifier, on the same messages. Needs the exported model directory in HIVE_8X8_MODEL_DIR.
    #[test]
    fn real_model_agrees_with_the_python_reference() {
        let dir = match std::env::var("HIVE_8X8_MODEL_DIR") {
            Ok(d) => d,
            Err(_) => {
                println!("HIVE_8X8_MODEL_DIR is not set, skipping");
                return;
            }
        };
        let read = |name: &str| std::fs::read(format!("{dir}/{name}")).expect(name);
        let classifier = Classifier::new(&read("model.safetensors"), &read("config.json"), &read("tokenizer.json"))
            .expect("Failed to create classifier");

        #[derive(Deserialize)]
        struct Reference {
            text: String,
            cell: String,
            score: f32,
        }
        let reference: Vec<Reference> = serde_json::from_str(include_str!("../tests/fixtures/cell_reference.json"))
            .expect("fixture");

        let mut same_cell = 0;
        let mut worst_score_diff = 0.0f32;
        for r in &reference {
            let result: ClassificationResult = serde_json::from_str(&classifier.classify(&r.text).unwrap()).unwrap();
            if result.label == r.cell {
                same_cell += 1;
            } else {
                println!("cell differs on {:?}: rust {} {:.4}, python {} {:.4}", r.text, result.label, result.score, r.cell, r.score);
            }
            worst_score_diff = worst_score_diff.max((result.score - r.score).abs());
        }
        println!("same cell on {same_cell} of {}; largest score difference {worst_score_diff:.6}", reference.len());
        assert_eq!(same_cell, reference.len());
        assert!(worst_score_diff < 1e-3, "score differs by {worst_score_diff}");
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
