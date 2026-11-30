//! A Hive drone from the command line: the same job as a page that joined the
//! swarm, without a browser. It loads the model and the page's classifier
//! once, connects to the hub, and registers as a tagger and an answerer. As
//! the page runs each model in its own worker, each runs on its own thread,
//! one task at a time: the classifier answers a classify task with the best
//! of the 64 cells and its score, also while the language model answers
//! another task with the prompt the hub wrote. When the classifier files are
//! missing it registers as an answerer only, as a page does. The hub names
//! the drone when it registers, a new name on every connection. When the
//! connection drops it connects again every 5 seconds, keeping the models
//! loaded.
//!
//! Settings, as environment variables:
//!   HUB_URL    the hub's websocket (default ws://127.0.0.1:8080/ws)
//!   MODEL_DIR  where fetch-model.sh put the model files: one .gguf and its
//!              tokenizer.json and tokenizer_config.json (default models)

use std::error::Error;
use std::path::{Path, PathBuf};
use std::hash::{BuildHasher, RandomState};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;
use std::time::{Duration, Instant};

use lean::{Backend, GenParams, GgufSource, Lean, LoadOptions, TokenizerSource};
use lean_chat::{ChatTemplate, Message};
use serde::{Deserialize, Serialize};
use swarm_classifier::Classifier;
use tungstenite::stream::MaybeTlsStream;

const MAX_CTX: u32 = 2048;
const MAX_TOKENS: u32 = 512;
const DEFAULT_SYSTEM: &str = "You are a helpful assistant.";
const RECONNECT: Duration = Duration::from_secs(5);
/// The hub pings every 5 seconds; this long without a frame means it is gone.
const SILENCE: Duration = Duration::from_secs(90);
/// How often the connection, waiting for the hub, sends the replies that are ready.
const POLL: Duration = Duration::from_millis(20);
/// Where scripts/fetch-models.sh puts the classifier files the page loads,
/// from the drone's directory.
const CLASSIFIER_DIR: &str = "../web/models";

#[derive(Debug, Clone, PartialEq, Deserialize)]
struct ChatMessage {
    role: String,
    content: String,
}

/// A task from the hub. The hub's other field (message_id) is not needed here.
#[derive(Debug, PartialEq, Deserialize)]
struct Task {
    task_id: String,
    task_type: String,
    system: String,
    messages: Vec<ChatMessage>,
    max_tokens: u32,
    /// 0 is greedy; absent means the drone's own sampling.
    #[serde(default)]
    temperature: Option<f32>,
    /// The question to classify, in a classify task.
    #[serde(default)]
    text: String,
}

/// What the hub sends. Log lines and responses are for pages, not for a drone.
#[derive(Debug, PartialEq, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum HubMsg {
    Task(Task),
    /// The name the hub gave this drone for this connection.
    Registered {
        peer_id: String,
    },
    Error {
        text: String,
    },
    /// Answered with a pong, to show the hub this drone is still running.
    Ping,
    #[serde(other)]
    Other,
}

/// What the drone sends.
#[derive(Debug, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum DroneMsg {
    Register {
        model: String,
        model_size: String,
        capabilities: Vec<String>,
    },
    Result {
        task_id: String,
        text: String,
        tok_s: f64,
        tokens: u32,
        inference_ms: u64,
    },
    TaskFailed {
        task_id: String,
        reason: String,
    },
    Pong,
}

/// The one .gguf in the directory.
fn find_gguf(dir: &Path) -> Result<PathBuf, String> {
    let mut found = Vec::new();
    for entry in std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))? {
        let path = entry.map_err(|e| e.to_string())?.path();
        if path.extension().is_some_and(|x| x == "gguf") {
            found.push(path);
        }
    }
    match found.len() {
        1 => Ok(found.remove(0)),
        0 => Err(format!("no .gguf file in {}", dir.display())),
        n => {
            found.sort();
            let names: Vec<_> = found.iter().filter_map(|p| p.file_name()).map(|f| f.to_string_lossy()).collect();
            Err(format!("{n} .gguf files in {}, expected one: {}", dir.display(), names.join(", ")))
        }
    }
}

/// The model's name and size as the hub shows them, from the file name (the
/// lean engine exposes no GGUF metadata): "Qwen2.5-0.5B-Instruct-Q4_0.gguf"
/// is "Qwen2.5-0.5B-Instruct-Q4_0" of size "0.5B". The size is the first
/// dash-separated part like 1.7B or 360M, or "" when there is none.
fn model_identity(gguf: &Path) -> (String, String) {
    let name = gguf.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let size = name
        .split('-')
        .find(|p| {
            let digits = p.trim_end_matches(['B', 'M', 'b', 'm']);
            digits.len() < p.len() && p.len() - digits.len() == 1 && !digits.is_empty() && digits.chars().all(|c| c.is_ascii_digit() || c == '.')
        })
        .map(str::to_uppercase)
        .unwrap_or_default();
    (name, size)
}

/// Text in; out the text, its token count, and the time from its first generated token to its last.
trait Generate {
    fn generate(&mut self, prompt: &str, params: &GenParams) -> Result<(String, usize, Duration), String>;
}

impl Generate for Lean {
    fn generate(&mut self, prompt: &str, params: &GenParams) -> Result<(String, usize, Duration), String> {
        let mut first = None;
        let mut last = None;
        let on_text = |_: &str| {
            let now = Instant::now();
            first.get_or_insert(now);
            last = Some(now);
        };
        let text = pollster::block_on(Lean::generate(self, prompt, params, on_text, None)).map_err(|e| e.to_string())?;
        let tokens = self.token_count(&text).map_err(|e| e.to_string())?;
        let span = first.zip(last).map_or(Duration::ZERO, |(f, l)| l - f);
        Ok((text, tokens, span))
    }
}

/// The generation speed: the tokens after the first, over the time from the first to the last.
fn tok_s(tokens: usize, span: Duration) -> f64 {
    if tokens < 2 || span.is_zero() {
        return 0.0;
    }
    ((tokens - 1) as f64 / span.as_secs_f64() * 10.0).round() / 10.0
}

/// The page's sampling, unless the task carries its own temperature.
fn params(task: &Task, seed: u64) -> GenParams {
    GenParams {
        max_new_tokens: task.max_tokens.min(MAX_TOKENS),
        temperature: task.temperature.unwrap_or(0.7),
        top_k: 40,
        top_p: 0.9,
        repetition_penalty: 1.1,
        seed,
        mask_bits: None,
    }
}

fn answer(task: &Task, template: &ChatTemplate, engine: &mut impl Generate, seed: u64) -> DroneMsg {
    let system = if task.system.is_empty() { DEFAULT_SYSTEM } else { &task.system };
    let mut messages = vec![Message::system(system)];
    messages.extend(task.messages.iter().map(|m| Message::new(&m.role, &m.content)));
    let start = Instant::now();
    let out = lean_chat::render(template, &messages, None, true)
        .map_err(|e| e.to_string())
        .and_then(|prompt| engine.generate(&prompt, &params(task, seed)));
    let inference_ms = start.elapsed().as_millis() as u64;
    match out {
        Ok((text, tokens, span)) => DroneMsg::Result {
            task_id: task.task_id.clone(),
            text,
            tok_s: tok_s(tokens, span),
            tokens: tokens as u32,
            inference_ms,
        },
        Err(reason) => DroneMsg::TaskFailed {
            task_id: task.task_id.clone(),
            reason: reason.chars().take(200).collect(),
        },
    }
}

/// Text in, the classifier's JSON out: the 64 cell scores, the best cell and its score.
trait Classify {
    fn classify(&self, text: &str) -> Result<String, String>;
}

impl Classify for Classifier {
    fn classify(&self, text: &str) -> Result<String, String> {
        Classifier::classify(self, text).map_err(|e| e.to_string())
    }
}

fn load_classifier(dir: &Path) -> Result<Classifier, String> {
    let read = |name: &str| std::fs::read(dir.join(name)).map_err(|e| format!("{}: {e}", dir.join(name).display()));
    Classifier::new(&read("model.safetensors")?, &read("config.json")?, &read("tokenizer.json")?).map_err(|e| e.to_string())
}

/// The best cell and its score: what a page sends the hub for a classify task.
#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct Cell {
    label: String,
    score: f64,
}

fn classify(task: &Task, classifier: &impl Classify) -> DroneMsg {
    let start = Instant::now();
    let cell = classifier
        .classify(&task.text)
        .and_then(|json| serde_json::from_str::<Cell>(&json).map_err(|e| e.to_string()))
        .and_then(|cell| serde_json::to_string(&cell).map_err(|e| e.to_string()));
    let inference_ms = start.elapsed().as_millis() as u64;
    match cell {
        Ok(text) => DroneMsg::Result {
            task_id: task.task_id.clone(),
            text,
            tok_s: 0.0,
            tokens: 0,
            inference_ms,
        },
        Err(reason) => DroneMsg::TaskFailed {
            task_id: task.task_id.clone(),
            reason: reason.chars().take(200).collect(),
        },
    }
}

/// What the drone registers as: a tagger when its classifier loaded, and an answerer.
fn capabilities(tagger: bool) -> Vec<String> {
    let mut capabilities = Vec::new();
    if tagger {
        capabilities.push("tagger".to_string());
    }
    capabilities.push("answerer".to_string());
    capabilities
}

fn random_u64() -> u64 {
    RandomState::new().hash_one(Instant::now())
}

/// Runs the tasks it is sent on its own thread, one at a time, and sends each reply to `replies`.
fn spawn_worker(mut run: impl FnMut(&Task) -> DroneMsg + Send + 'static, replies: Sender<DroneMsg>) -> Sender<Task> {
    let (tasks, inbox) = mpsc::channel::<Task>();
    thread::spawn(move || {
        for task in inbox {
            if replies.send(run(&task)).is_err() {
                break;
            }
        }
    });
    tasks
}

/// The drone's workers: the language model, the classifier when it loaded, and their replies.
struct Workers {
    answer: Sender<Task>,
    classify: Option<Sender<Task>>,
    replies: Receiver<DroneMsg>,
}

/// One connection to the hub, until it drops.
fn serve(hub: &str, model: &(String, String), workers: &Workers) -> Result<(), Box<dyn Error>> {
    let (mut ws, _) = tungstenite::connect(hub)?;
    match ws.get_ref() {
        MaybeTlsStream::Plain(stream) => stream.set_read_timeout(Some(POLL))?,
        MaybeTlsStream::Rustls(stream) => stream.sock.set_read_timeout(Some(POLL))?,
        _ => {}
    }
    let register = DroneMsg::Register {
        model: model.0.clone(),
        model_size: model.1.clone(),
        capabilities: capabilities(workers.classify.is_some()),
    };
    ws.send(serde_json::to_string(&register)?.into())?;
    println!("[drone] connected to {hub}");
    let mut last_frame = Instant::now();
    loop {
        for reply in workers.replies.try_iter() {
            ws.send(serde_json::to_string(&reply)?.into())?;
        }
        let frame = match ws.read() {
            Ok(frame) => frame,
            Err(tungstenite::Error::Io(e)) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => {
                if last_frame.elapsed() > SILENCE {
                    return Err(format!("no frame from the hub in {} s", SILENCE.as_secs()).into());
                }
                continue;
            }
            Err(e) => return Err(e.into()),
        };
        last_frame = Instant::now();
        let Ok(text) = frame.to_text() else { continue };
        match serde_json::from_str::<HubMsg>(text) {
            Ok(HubMsg::Task(task)) if task.task_type == "classify" => {
                if let Some(classify) = &workers.classify {
                    classify.send(task)?;
                }
            }
            Ok(HubMsg::Task(task)) => workers.answer.send(task)?,
            Ok(HubMsg::Registered { peer_id }) => {
                println!("[drone] registered as {peer_id} ({})", capabilities(workers.classify.is_some()).join(", "))
            }
            Ok(HubMsg::Error { text }) => println!("[drone] hub error: {text}"),
            Ok(HubMsg::Ping) => ws.send(serde_json::to_string(&DroneMsg::Pong)?.into())?,
            _ => {}
        }
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let hub = std::env::var("HUB_URL").unwrap_or_else(|_| "ws://127.0.0.1:8080/ws".to_string());
    let dir = std::env::var("MODEL_DIR").unwrap_or_else(|_| "models".to_string());

    let start = Instant::now();
    let classifier = match load_classifier(Path::new(CLASSIFIER_DIR)) {
        Ok(classifier) => {
            println!("[drone] classifier loaded from {CLASSIFIER_DIR} in {} ms", start.elapsed().as_millis());
            Some(classifier)
        }
        Err(e) => {
            println!("[drone] classifier not loaded, answering only: {e}");
            None
        }
    };

    let gguf = find_gguf(Path::new(&dir))?;
    let model = model_identity(&gguf);
    let template = lean_chat::read_chat_template(&format!("{dir}/tokenizer_config.json"))?;
    let start = Instant::now();
    let mut engine = pollster::block_on(Lean::load(LoadOptions {
        gguf: GgufSource::Path(gguf.to_string_lossy().into_owned()),
        tokenizer: TokenizerSource::Path(format!("{dir}/tokenizer.json")),
        max_ctx: MAX_CTX,
        backend: Backend::Auto,
    }))?;
    println!("[drone] {} loaded on {} in {} ms", model.0, engine.backend(), start.elapsed().as_millis());

    let (reply_to, replies) = mpsc::channel();
    let answer_worker = spawn_worker(
        move |task| {
            let seed = random_u64();
            let reply = answer(task, &template, &mut engine, seed);
            let name = format!("{} {} at temperature {}", task.task_type, task.task_id, params(task, seed).temperature);
            match &reply {
                DroneMsg::Result { tokens, inference_ms, tok_s, .. } => {
                    println!("[drone] {name}: {tokens} tokens in {inference_ms} ms ({tok_s} tok/s)")
                }
                DroneMsg::TaskFailed { reason, .. } => println!("[drone] {name} failed: {reason}"),
                DroneMsg::Register { .. } | DroneMsg::Pong => {}
            }
            reply
        },
        reply_to.clone(),
    );
    let classify_worker = classifier.map(|classifier| {
        spawn_worker(
            move |task| {
                let reply = classify(task, &classifier);
                match &reply {
                    DroneMsg::Result { text, inference_ms, .. } => println!("[drone] classify {}: {text} in {inference_ms} ms", task.task_id),
                    DroneMsg::TaskFailed { reason, .. } => println!("[drone] classify {} failed: {reason}", task.task_id),
                    DroneMsg::Register { .. } | DroneMsg::Pong => {}
                }
                reply
            },
            reply_to,
        )
    });
    let workers = Workers { answer: answer_worker, classify: classify_worker, replies };

    loop {
        if let Err(e) = serve(&hub, &model, &workers) {
            println!("[drone] hub connection lost: {e}");
        }
        println!("[drone] reconnecting in {} s", RECONNECT.as_secs());
        thread::sleep(RECONNECT);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The JSON below is what hive-server's protocol.rs reads and writes.

    #[test]
    fn register_is_what_the_hub_reads() {
        let msg = DroneMsg::Register {
            model: "SmolLM2-1.7B-Instruct-Q4_0".to_string(),
            model_size: "1.7B".to_string(),
            capabilities: vec!["answerer".to_string()],
        };
        assert_eq!(
            serde_json::to_string(&msg).unwrap(),
            r#"{"type":"register","model":"SmolLM2-1.7B-Instruct-Q4_0","model_size":"1.7B","capabilities":["answerer"]}"#
        );
    }

    #[test]
    fn result_and_task_failed_are_what_the_hub_reads() {
        let result = DroneMsg::Result {
            task_id: "t1".to_string(),
            text: "hi".to_string(),
            tok_s: 42.5,
            tokens: 3,
            inference_ms: 70,
        };
        assert_eq!(
            serde_json::to_string(&result).unwrap(),
            r#"{"type":"result","task_id":"t1","text":"hi","tok_s":42.5,"tokens":3,"inference_ms":70}"#
        );
        let failed = DroneMsg::TaskFailed {
            task_id: "t1".to_string(),
            reason: "out of memory".to_string(),
        };
        assert_eq!(serde_json::to_string(&failed).unwrap(), r#"{"type":"task_failed","task_id":"t1","reason":"out of memory"}"#);
    }

    #[test]
    fn model_name_and_size_come_from_the_file_name() {
        let id = |f: &str| model_identity(Path::new(f));
        assert_eq!(id("models/SmolLM2-1.7B-Instruct-Q4_0.gguf"), ("SmolLM2-1.7B-Instruct-Q4_0".to_string(), "1.7B".to_string()));
        assert_eq!(id("Qwen2.5-0.5B-Instruct-Q4_0.gguf"), ("Qwen2.5-0.5B-Instruct-Q4_0".to_string(), "0.5B".to_string()));
        assert_eq!(id("SmolLM2-360m-Instruct.gguf").1, "360M");
        assert_eq!(id("model.gguf"), ("model".to_string(), String::new()));
    }

    #[test]
    fn loads_exactly_one_gguf() {
        let dir = std::env::temp_dir().join(format!("hive-drone-test-{}", random_u64()));
        std::fs::create_dir_all(&dir).unwrap();
        assert!(find_gguf(&dir).unwrap_err().starts_with("no .gguf"));
        std::fs::write(dir.join("tokenizer.json"), "{}").unwrap();
        std::fs::write(dir.join("a.gguf"), "").unwrap();
        assert_eq!(find_gguf(&dir).unwrap(), dir.join("a.gguf"));
        std::fs::write(dir.join("b.gguf"), "").unwrap();
        assert_eq!(find_gguf(&dir).unwrap_err(), format!("2 .gguf files in {}, expected one: a.gguf, b.gguf", dir.display()));
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(find_gguf(&dir).is_err());
    }

    fn hub_task(temperature: &str) -> String {
        format!(
            r#"{{"type":"task","task_id":"t1","message_id":"m_1","task_type":"arbiter","system":"s","messages":[{{"role":"user","content":"q"}}],"max_tokens":8{temperature}}}"#
        )
    }

    #[test]
    fn reads_the_hub_task_with_and_without_temperature() {
        let HubMsg::Task(greedy) = serde_json::from_str(&hub_task(r#","temperature":0.0"#)).unwrap() else { panic!() };
        assert_eq!(greedy.temperature, Some(0.0));
        assert_eq!(greedy.task_type, "arbiter");
        assert_eq!(greedy.messages, vec![ChatMessage { role: "user".into(), content: "q".into() }]);
        let HubMsg::Task(default) = serde_json::from_str(&hub_task("")).unwrap() else { panic!() };
        assert_eq!(default.temperature, None);
    }

    #[test]
    fn reads_other_hub_messages() {
        assert_eq!(serde_json::from_str::<HubMsg>(r#"{"type":"log","line":"x"}"#).unwrap(), HubMsg::Other);
        assert_eq!(
            serde_json::from_str::<HubMsg>(
                r#"{"type":"response","message_id":"m_1","text":"a","peer_id":"p","total_tokens":1,"total_ms":2,"peers_used":3}"#
            )
            .unwrap(),
            HubMsg::Other
        );
        assert_eq!(
            serde_json::from_str::<HubMsg>(r#"{"type":"error","text":"tok_s is out of range"}"#).unwrap(),
            HubMsg::Error { text: "tok_s is out of range".to_string() }
        );
        assert_eq!(
            serde_json::from_str::<HubMsg>(r#"{"type":"registered","peer_id":"drone_0123456789ab"}"#).unwrap(),
            HubMsg::Registered { peer_id: "drone_0123456789ab".to_string() }
        );
        assert_eq!(serde_json::from_str::<HubMsg>(r#"{"type":"ping"}"#).unwrap(), HubMsg::Ping);
        assert_eq!(serde_json::to_string(&DroneMsg::Pong).unwrap(), r#"{"type":"pong"}"#);
    }

    /// Records what it was asked and replies with a fixed outcome.
    struct Fake {
        reply: Result<(String, usize, Duration), String>,
        prompt: String,
        params: Option<GenParams>,
    }

    impl Fake {
        fn new(reply: Result<(String, usize, Duration), String>) -> Fake {
            Fake { reply, prompt: String::new(), params: None }
        }
    }

    impl Generate for Fake {
        fn generate(&mut self, prompt: &str, params: &GenParams) -> Result<(String, usize, Duration), String> {
            self.prompt = prompt.to_string();
            self.params = Some(params.clone());
            self.reply.clone()
        }
    }

    fn template() -> ChatTemplate {
        ChatTemplate::new("{% for m in messages %}<{{ m.role }}>{{ m.content }}{% endfor %}{% if add_generation_prompt %}<assistant>{% endif %}")
    }

    fn task(max_tokens: u32, temperature: Option<f32>) -> Task {
        Task {
            task_id: "t1".to_string(),
            task_type: "answer".to_string(),
            system: "Be brief.".to_string(),
            messages: vec![ChatMessage { role: "user".into(), content: "Why is the sky blue?".into() }],
            max_tokens,
            temperature,
            text: String::new(),
        }
    }

    #[test]
    fn answers_with_the_rendered_prompt_and_page_sampling() {
        let mut fake = Fake::new(Ok(("Rayleigh scattering.".to_string(), 4, Duration::from_millis(60))));
        let reply = answer(&task(256, None), &template(), &mut fake, 7);
        assert_eq!(fake.prompt, "<system>Be brief.<user>Why is the sky blue?<assistant>");
        let p = fake.params.unwrap();
        assert_eq!((p.max_new_tokens, p.temperature, p.top_k, p.top_p, p.repetition_penalty, p.seed), (256, 0.7, 40, 0.9, 1.1, 7));
        let DroneMsg::Result { task_id, text, tokens, tok_s, .. } = reply else { panic!("{reply:?}") };
        assert_eq!((task_id.as_str(), text.as_str(), tokens, tok_s), ("t1", "Rayleigh scattering.", 4, 50.0));
    }

    #[test]
    fn tok_s_counts_the_tokens_after_the_first_over_their_time() {
        assert_eq!(tok_s(11, Duration::from_millis(500)), 20.0);
        assert_eq!(tok_s(1, Duration::ZERO), 0.0);
        assert_eq!(tok_s(0, Duration::ZERO), 0.0);
    }

    #[test]
    fn an_engine_error_is_a_failed_task() {
        let mut fake = Fake::new(Err("context overflow: needed 3000 tokens, 2048 available".to_string()));
        let reply = answer(&task(256, None), &template(), &mut fake, 7);
        assert_eq!(
            reply,
            DroneMsg::TaskFailed {
                task_id: "t1".to_string(),
                reason: "context overflow: needed 3000 tokens, 2048 available".to_string()
            }
        );
    }

    #[test]
    fn max_tokens_is_capped() {
        let mut fake = Fake::new(Ok((String::new(), 0, Duration::ZERO)));
        answer(&task(4096, None), &template(), &mut fake, 7);
        assert_eq!(fake.params.unwrap().max_new_tokens, MAX_TOKENS);
    }

    #[test]
    fn temperature_zero_is_greedy() {
        let mut fake = Fake::new(Ok((String::new(), 0, Duration::ZERO)));
        answer(&task(8, Some(0.0)), &template(), &mut fake, 7);
        assert_eq!(fake.params.unwrap().temperature, 0.0);
    }

    #[test]
    fn a_drone_with_a_classifier_registers_as_tagger_and_answerer() {
        assert_eq!(capabilities(true), vec!["tagger", "answerer"]);
        assert_eq!(capabilities(false), vec!["answerer"]);
    }

    /// Replies with fixed classifier output.
    struct FakeClassifier(Result<String, String>);

    impl Classify for FakeClassifier {
        fn classify(&self, _text: &str) -> Result<String, String> {
            self.0.clone()
        }
    }

    /// A classify task as hive-server sends it, and the reply as it reads it.
    #[test]
    fn a_classify_task_is_answered_with_the_best_cell_and_its_score() {
        let hub = r#"{"type":"task","task_id":"cls_1","task_type":"classify","system":"","messages":[],"max_tokens":0,"text":"What is the tallest mountain in the world?"}"#;
        let HubMsg::Task(task) = serde_json::from_str(hub).unwrap() else { panic!() };
        assert_eq!((task.task_type.as_str(), task.text.as_str()), ("classify", "What is the tallest mountain in the world?"));
        let fake = FakeClassifier(Ok(r#"{"scores":{"world:geography":0.96,"swarm:weather":0.01},"label":"world:geography","score":0.96}"#.to_string()));
        let reply: serde_json::Value = serde_json::to_value(classify(&task, &fake)).unwrap();
        assert_eq!(reply["type"], "result");
        assert_eq!(reply["task_id"], "cls_1");
        assert_eq!(reply["text"], r#"{"label":"world:geography","score":0.96}"#);
        assert_eq!((reply["tokens"].as_u64(), reply["tok_s"].as_f64()), (Some(0), Some(0.0)));
        assert!(reply["inference_ms"].is_u64());
    }

    #[test]
    fn a_classifier_error_is_a_failed_task() {
        let mut task = task(0, None);
        task.task_type = "classify".to_string();
        let reply = classify(&task, &FakeClassifier(Err("tokenize error".to_string())));
        assert_eq!(reply, DroneMsg::TaskFailed { task_id: "t1".to_string(), reason: "tokenize error".to_string() });
    }

    /// The drone's classify answers against the reference cells and scores the
    /// page's classifier is checked on. Needs the classifier files in
    /// HIVE_8X8_MODEL_DIR (fetch-models.sh puts them in web/models).
    #[test]
    fn classify_answers_match_the_reference() {
        let Ok(dir) = std::env::var("HIVE_8X8_MODEL_DIR") else {
            println!("HIVE_8X8_MODEL_DIR is not set, skipping");
            return;
        };
        let classifier = load_classifier(Path::new(&dir)).unwrap();
        #[derive(Deserialize)]
        struct Reference {
            text: String,
            cell: String,
            score: f64,
        }
        let reference: Vec<Reference> = serde_json::from_str(include_str!("../../swarm-classifier/tests/fixtures/cell_reference.json")).unwrap();
        let mut worst = 0.0f64;
        for r in &reference {
            let mut task = task(0, None);
            task.task_type = "classify".to_string();
            task.text = r.text.clone();
            let DroneMsg::Result { text, .. } = classify(&task, &classifier) else { panic!("{:?}", r.text) };
            let cell: Cell = serde_json::from_str(&text).unwrap();
            assert_eq!(cell.label, r.cell, "{:?}", r.text);
            worst = worst.max((cell.score - r.score).abs());
        }
        println!("same cell on all {}; largest score difference {worst:.6}", reference.len());
        assert!(worst < 1e-3, "score differs by {worst}");
    }

    /// A language model that takes a while to answer.
    struct Slow;

    impl Generate for Slow {
        fn generate(&mut self, _prompt: &str, _params: &GenParams) -> Result<(String, usize, Duration), String> {
            thread::sleep(Duration::from_millis(800));
            Ok(("done".to_string(), 1, Duration::ZERO))
        }
    }

    /// Against a hub in the test: an answer task, then a classify task. The
    /// classify reply comes first, while the answer is still being generated.
    #[test]
    fn a_classify_task_is_answered_while_an_answer_is_generated() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let hub = format!("ws://{}/ws", listener.local_addr().unwrap());
        let (reply_to, replies) = mpsc::channel();
        let template = template();
        let mut slow = Slow;
        let answer_worker = spawn_worker(move |task| answer(task, &template, &mut slow, 7), reply_to.clone());
        let fake = FakeClassifier(Ok(r#"{"label":"world:geography","score":0.96}"#.to_string()));
        let classify_worker = spawn_worker(move |task| classify(task, &fake), reply_to);
        let workers = Workers { answer: answer_worker, classify: Some(classify_worker), replies };
        thread::spawn(move || {
            let _ = serve(&hub, &("m".to_string(), "1B".to_string()), &workers);
        });

        let (stream, _) = listener.accept().unwrap();
        stream.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        let mut ws = tungstenite::accept(stream).unwrap();
        let read = |ws: &mut tungstenite::WebSocket<std::net::TcpStream>| serde_json::from_str::<serde_json::Value>(ws.read().unwrap().to_text().unwrap()).unwrap();
        let register = read(&mut ws);
        assert_eq!(register["capabilities"], serde_json::json!(["tagger", "answerer"]));
        assert!(register.get("peer_id").is_none());
        ws.send(r#"{"type":"registered","peer_id":"drone_0123456789ab"}"#.into()).unwrap();
        let start = Instant::now();
        ws.send(hub_task("").into()).unwrap();
        ws.send(r#"{"type":"task","task_id":"cls_1","task_type":"classify","system":"","messages":[],"max_tokens":0,"text":"q"}"#.into()).unwrap();
        let first = read(&mut ws);
        assert_eq!((first["task_id"].as_str(), first["text"].as_str()), (Some("cls_1"), Some(r#"{"label":"world:geography","score":0.96}"#)));
        assert!(start.elapsed() < Duration::from_millis(800), "classified after {:?}", start.elapsed());
        let second = read(&mut ws);
        assert_eq!((second["task_id"].as_str(), second["text"].as_str()), (Some("t1"), Some("done")));
    }
}
