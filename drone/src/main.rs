//! A Hive drone from the command line: the same job as a page that joined the
//! swarm, without a browser. It loads the model once, connects to the hub,
//! registers as an answerer, and answers each task with the prompt the hub
//! wrote, one task at a time. When the connection drops it connects again
//! every 5 seconds, keeping the model loaded.
//!
//! Settings, as environment variables:
//!   HUB_URL    the hub's websocket (default ws://127.0.0.1:8080/ws)
//!   MODEL_DIR  where fetch-model.sh put the model files: one .gguf and its
//!              tokenizer.json and tokenizer_config.json (default models)
//!   PEER_ID    the drone's name (default drone_ and 12 random hex digits)

use std::error::Error;
use std::path::{Path, PathBuf};
use std::hash::{BuildHasher, RandomState};
use std::thread;
use std::time::{Duration, Instant};

use lean::{Backend, GenParams, GgufSource, Lean, LoadOptions, TokenizerSource};
use lean_chat::{ChatTemplate, Message};
use serde::{Deserialize, Serialize};
use tungstenite::stream::MaybeTlsStream;

const MAX_CTX: u32 = 2048;
const MAX_TOKENS: u32 = 512;
const DEFAULT_SYSTEM: &str = "You are a helpful assistant.";
const RECONNECT: Duration = Duration::from_secs(5);
/// The hub pings every 20 seconds; this long without a frame means it is gone.
const SILENCE: Duration = Duration::from_secs(90);

#[derive(Debug, Clone, PartialEq, Deserialize)]
struct ChatMessage {
    role: String,
    content: String,
}

/// A task from the hub. The hub's other fields (message_id, text) are not needed here.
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
}

/// What the hub sends. Log lines and responses are for pages, not for a drone.
#[derive(Debug, PartialEq, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum HubMsg {
    Task(Task),
    Error {
        text: String,
    },
    #[serde(other)]
    Other,
}

/// What the drone sends.
#[derive(Debug, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum DroneMsg {
    Register {
        peer_id: String,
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
        n => Err(format!("{n} .gguf files in {}, expected one", dir.display())),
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

/// Text in, text and its token count out.
trait Generate {
    fn generate(&mut self, prompt: &str, params: &GenParams) -> Result<(String, usize), String>;
}

impl Generate for Lean {
    fn generate(&mut self, prompt: &str, params: &GenParams) -> Result<(String, usize), String> {
        let text = pollster::block_on(Lean::generate(self, prompt, params, |_| {}, None)).map_err(|e| e.to_string())?;
        let tokens = self.token_count(&text).map_err(|e| e.to_string())?;
        Ok((text, tokens))
    }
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
        Ok((text, tokens)) => DroneMsg::Result {
            task_id: task.task_id.clone(),
            text,
            tok_s: (tokens as f64 / (inference_ms.max(1) as f64 / 1000.0) * 10.0).round() / 10.0,
            tokens: tokens as u32,
            inference_ms,
        },
        Err(reason) => DroneMsg::TaskFailed {
            task_id: task.task_id.clone(),
            reason: reason.chars().take(200).collect(),
        },
    }
}

fn random_u64() -> u64 {
    RandomState::new().hash_one(Instant::now())
}

/// One connection to the hub, until it drops.
fn serve(hub: &str, peer_id: &str, model: &(String, String), template: &ChatTemplate, engine: &mut impl Generate) -> Result<(), Box<dyn Error>> {
    let (mut ws, _) = tungstenite::connect(hub)?;
    if let MaybeTlsStream::Plain(stream) = ws.get_ref() {
        stream.set_read_timeout(Some(SILENCE))?;
    }
    let register = DroneMsg::Register {
        peer_id: peer_id.to_string(),
        model: model.0.clone(),
        model_size: model.1.clone(),
        capabilities: vec!["answerer".to_string()],
    };
    ws.send(serde_json::to_string(&register)?.into())?;
    println!("[drone] connected to {hub}, registered as {peer_id}");
    loop {
        let frame = ws.read()?;
        let Ok(text) = frame.to_text() else { continue };
        match serde_json::from_str::<HubMsg>(text) {
            Ok(HubMsg::Task(task)) => {
                let seed = random_u64();
                let reply = answer(&task, template, engine, seed);
                let name = format!("{} {} at temperature {}", task.task_type, task.task_id, params(&task, seed).temperature);
                match &reply {
                    DroneMsg::Result { tokens, inference_ms, tok_s, .. } => {
                        println!("[drone] {name}: {tokens} tokens in {inference_ms} ms ({tok_s} tok/s)")
                    }
                    DroneMsg::TaskFailed { reason, .. } => println!("[drone] {name} failed: {reason}"),
                    DroneMsg::Register { .. } => {}
                }
                ws.send(serde_json::to_string(&reply)?.into())?;
            }
            Ok(HubMsg::Error { text }) => println!("[drone] hub error: {text}"),
            _ => {}
        }
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let hub = std::env::var("HUB_URL").unwrap_or_else(|_| "ws://127.0.0.1:8080/ws".to_string());
    let dir = std::env::var("MODEL_DIR").unwrap_or_else(|_| "models".to_string());
    let peer_id = std::env::var("PEER_ID").unwrap_or_else(|_| format!("drone_{:012x}", random_u64() >> 16));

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

    loop {
        if let Err(e) = serve(&hub, &peer_id, &model, &template, &mut engine) {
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
            peer_id: "drone_0123456789ab".to_string(),
            model: "SmolLM2-1.7B-Instruct-Q4_0".to_string(),
            model_size: "1.7B".to_string(),
            capabilities: vec!["answerer".to_string()],
        };
        assert_eq!(
            serde_json::to_string(&msg).unwrap(),
            r#"{"type":"register","peer_id":"drone_0123456789ab","model":"SmolLM2-1.7B-Instruct-Q4_0","model_size":"1.7B","capabilities":["answerer"]}"#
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
        assert!(find_gguf(&dir).unwrap_err().starts_with("2 .gguf"));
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
            serde_json::from_str::<HubMsg>(r#"{"type":"error","text":"peer_id is already in use"}"#).unwrap(),
            HubMsg::Error { text: "peer_id is already in use".to_string() }
        );
    }

    /// Records what it was asked and replies with a fixed outcome.
    struct Fake {
        reply: Result<(String, usize), String>,
        prompt: String,
        params: Option<GenParams>,
    }

    impl Fake {
        fn new(reply: Result<(String, usize), String>) -> Fake {
            Fake { reply, prompt: String::new(), params: None }
        }
    }

    impl Generate for Fake {
        fn generate(&mut self, prompt: &str, params: &GenParams) -> Result<(String, usize), String> {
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
        }
    }

    #[test]
    fn answers_with_the_rendered_prompt_and_page_sampling() {
        let mut fake = Fake::new(Ok(("Rayleigh scattering.".to_string(), 4)));
        let reply = answer(&task(256, None), &template(), &mut fake, 7);
        assert_eq!(fake.prompt, "<system>Be brief.<user>Why is the sky blue?<assistant>");
        let p = fake.params.unwrap();
        assert_eq!((p.max_new_tokens, p.temperature, p.top_k, p.top_p, p.repetition_penalty, p.seed), (256, 0.7, 40, 0.9, 1.1, 7));
        let DroneMsg::Result { task_id, text, tokens, .. } = reply else { panic!("{reply:?}") };
        assert_eq!((task_id.as_str(), text.as_str(), tokens), ("t1", "Rayleigh scattering.", 4));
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
        let mut fake = Fake::new(Ok((String::new(), 0)));
        answer(&task(4096, None), &template(), &mut fake, 7);
        assert_eq!(fake.params.unwrap().max_new_tokens, MAX_TOKENS);
    }

    #[test]
    fn temperature_zero_is_greedy() {
        let mut fake = Fake::new(Ok((String::new(), 0)));
        answer(&task(8, Some(0.0)), &template(), &mut fake, 7);
        assert_eq!(fake.params.unwrap().temperature, 0.0);
    }
}
