//! What every live test file needs to talk to the real Messages API: the key, the
//! POST, and the two assertions on a status.
//!
//! One module shared by the live test files, each of which uses a part of it.

#![allow(dead_code)]

use anthropic::MESSAGES_PATH;
use anthropic::context::{Context, Opening};
use anthropic::request::Request;
use serde_json::Value;

pub fn read_key() -> Option<String> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(".key");
    std::fs::read_to_string(path).ok().map(|s| s.trim().to_owned()).filter(|s| !s.is_empty())
}

/// Bind the API key or bail out of the test as a skip.
macro_rules! key_or_skip {
    () => {
        match read_key() {
            Some(k) => k,
            None => {
                eprintln!("[skip] {}: no .key file in crate root", function_name());
                return;
            }
        }
    };
}

pub fn function_name() -> &'static str {
    // Best-effort label; not load-bearing.
    std::thread::current().name().unwrap_or("test").to_string().leak()
}

/// POST any serializable body to `path`, returning `(status, parsed_body)`.
/// Non-2xx is captured rather than thrown, so negative tests can inspect it.
/// Retries transport-level failures (e.g. connection resets) with backoff — a
/// real HTTP response, 4xx included, is the API's answer and returns at once.
pub fn post<T: serde::Serialize>(path: &str, body: &T, key: &str) -> (u16, Value) {
    post_with_beta(path, body, key, None)
}

pub fn post_request(body: &Request<'_>, key: &str) -> (u16, Value) {
    let beta = body.required_beta_features().map(|feature| feature.as_str()).collect::<Vec<_>>().join(",");
    post_with_beta(MESSAGES_PATH, body, key, (!beta.is_empty()).then_some(beta.as_str()))
}

pub fn post_with_beta<T: serde::Serialize>(path: &str, body: &T, key: &str, beta: Option<&str>) -> (u16, Value) {
    let url = format!("{}{}", anthropic::API_BASE, path);
    let payload = serde_json::to_string(body).expect("serialize body");
    let mut last = String::new();
    for attempt in 0..5u64 {
        if attempt > 0 {
            std::thread::sleep(std::time::Duration::from_millis(400 * attempt));
        }
        let mut request = ureq::post(&url)
            .set(anthropic::HEADER_API_KEY, key)
            .set(anthropic::HEADER_VERSION, anthropic::VERSION)
            .set("content-type", "application/json");
        if let Some(beta) = beta {
            request = request.set(anthropic::HEADER_BETA, beta);
        }
        match request.send_string(&payload) {
            Ok(resp) => {
                let code = resp.status();
                let text = resp.into_string().expect("read body");
                return (code, serde_json::from_str(&text).unwrap_or(Value::Null));
            }
            // A real HTTP status (incl. 4xx/5xx) — the API answered; don't retry.
            Err(ureq::Error::Status(code, resp)) => {
                let text = resp.into_string().unwrap_or_default();
                return (code, serde_json::from_str(&text).unwrap_or(Value::Null));
            }
            // Connection reset / DNS / TLS — transient; retry.
            Err(ureq::Error::Transport(t)) => last = t.to_string(),
        }
    }
    panic!("transport error after retries: {last}");
}

pub fn msg(path: &str, body: &Value, key: &str) -> (u16, Value) {
    post(path, body, key)
}

/// Assert a 200 and surface the error body otherwise.
pub fn assert_ok(code: u16, body: &Value) {
    assert_eq!(code, 200, "expected 200, got {code}: {body}");
}

/// Assert a 400 `invalid_request_error` and return the server message.
pub fn assert_400(code: u16, body: &Value) -> String {
    assert_eq!(code, 400, "expected 400, got {code}: {body}");
    assert_eq!(body["error"]["type"], "invalid_request_error", "body: {body}");
    body["error"]["message"].as_str().unwrap_or("").to_owned()
}

pub fn user_ctx(text: &str) -> Context {
    let mut c = Context::new(Opening::None);
    c.push_user_text(text);
    c
}

/// Fable 5 is access-gated at the org level. Where it isn't provisioned the API
/// answers every Fable 5 request — valid or not — with `404 not_found_error`
/// ("not available"), which would mask the 200/400 a Fable 5 test means to
/// check. Treat that as a skip, the same way a missing `.key` is, so the suite
/// stays green on orgs without access.
pub fn fable5_unavailable(code: u16, body: &Value) -> bool {
    if code == 404 && body["error"]["type"] == "not_found_error" {
        eprintln!("[skip] {}: requested Claude Fable model not available on this org", function_name());
        return true;
    }
    false
}
