//! The Python backend, owned as a child process and spoken to over stdio.
//!
//! One JSON object per line each way. Requests get a reply keyed by id; events
//! arrive unsolicited and are forwarded to the webview.
//!
//! The shell mediates two things the frontend must never do itself. It owns the
//! **filesystem** — a dialog produces a path, and only paths that reached the
//! shell through a dialog or a project root are opened. And it owns the
//! **process** — the frontend cannot spawn `tleap`, `sander`, `cpptraj`,
//! `reduce` or `propka`, because it cannot spawn anything at all. Every
//! scientific decision stays behind the sidecar.

use std::collections::HashMap;
use std::process::Stdio;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use tauri::{AppHandle, Emitter};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin};
use tokio::sync::{oneshot, Mutex};

/// Bumped together with `PROTOCOL_VERSION` in `session/protocol.py`. A shell and
/// a backend that disagree fail at the handshake rather than misreading fields.
pub const PROTOCOL_VERSION: u32 = 1;

#[derive(Debug, Serialize)]
pub struct Request {
    pub protocol_version: u32,
    pub id: String,
    pub method: String,
    pub params: Value,
}

#[derive(Debug, Deserialize, Clone)]
pub struct Response {
    #[serde(default)]
    pub protocol_version: u32,
    pub id: String,
    #[serde(default = "default_true")]
    pub ok: bool,
    #[serde(default)]
    pub result: Value,
    #[serde(default)]
    pub error: String,
    #[serde(default)]
    pub error_code: String,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, thiserror::Error)]
pub enum SidecarError {
    #[error("the backend is not running")]
    NotRunning,
    #[error("the backend closed the connection")]
    Closed,
    #[error("backend error [{code}]: {message}")]
    Backend { code: String, message: String },
    #[error(
        "protocol mismatch: the backend speaks v{found}, this shell speaks v{expected}. \
         Update them together."
    )]
    ProtocolMismatch { found: u32, expected: u32 },
    #[error("{0}")]
    Io(String),
}

impl serde::Serialize for SidecarError {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_string())
    }
}

type Pending = Arc<Mutex<HashMap<String, oneshot::Sender<Response>>>>;

/// A running backend process and the requests waiting on it.
pub struct Sidecar {
    stdin: Mutex<Option<ChildStdin>>,
    pending: Pending,
    child: Mutex<Option<Child>>,
    counter: Mutex<u64>,
}

impl Sidecar {
    pub fn new() -> Self {
        Self {
            stdin: Mutex::new(None),
            pending: Arc::new(Mutex::new(HashMap::new())),
            child: Mutex::new(None),
            counter: Mutex::new(0),
        }
    }

    /// Start the backend and begin forwarding its output.
    ///
    /// `python` and `backend_src` are configuration rather than discovery: the
    /// project already refuses to guess which interpreter is in play, and a
    /// shell that searched `PATH` would find whichever MD toolkit-polluted
    /// environment came first. See ADR 0001.
    pub async fn start(
        &self,
        app: AppHandle,
        python: &str,
        backend_src: &str,
    ) -> Result<(), SidecarError> {
        let mut command = tokio::process::Command::new(python);
        command
            .arg("-u") // unbuffered: a line-oriented protocol cannot wait for a flush
            .arg("-m")
            .arg("titan.session.sidecar")
            .env("PYTHONPATH", backend_src)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        let mut child = command.spawn().map_err(|e| SidecarError::Io(e.to_string()))?;
        let stdout = child.stdout.take().ok_or(SidecarError::Closed)?;
        let stderr = child.stderr.take().ok_or(SidecarError::Closed)?;
        *self.stdin.lock().await = child.stdin.take();

        let pending = Arc::clone(&self.pending);
        let handle = app.clone();
        tokio::spawn(async move {
            let mut lines = BufReader::new(stdout).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                let parsed: Value = match serde_json::from_str(&line) {
                    Ok(value) => value,
                    Err(_) => continue,
                };
                // A message with an `id` is a reply; anything else is an event.
                if parsed.get("id").is_some() && parsed.get("type").is_none() {
                    if let Ok(response) = serde_json::from_value::<Response>(parsed) {
                        if let Some(sender) = pending.lock().await.remove(&response.id) {
                            let _ = sender.send(response);
                        }
                    }
                } else {
                    let _ = handle.emit("titan://event", parsed);
                }
            }
            let _ = handle.emit("titan://closed", ());
        });

        // stderr is a log, never a protocol channel. A traceback must reach the
        // user rather than being swallowed by a parser that expected JSON.
        let handle = app.clone();
        tokio::spawn(async move {
            let mut lines = BufReader::new(stderr).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                let _ = handle.emit("titan://stderr", line);
            }
        });

        *self.child.lock().await = Some(child);

        let hello = self
            .call(
                "hello",
                serde_json::json!({ "protocol_version": PROTOCOL_VERSION }),
            )
            .await?;
        let found = hello
            .get("protocol_version")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as u32;
        if found != PROTOCOL_VERSION {
            return Err(SidecarError::ProtocolMismatch {
                found,
                expected: PROTOCOL_VERSION,
            });
        }
        Ok(())
    }

    pub async fn call(&self, method: &str, params: Value) -> Result<Value, SidecarError> {
        let id = {
            let mut counter = self.counter.lock().await;
            *counter += 1;
            format!("r{}", *counter)
        };

        let (sender, receiver) = oneshot::channel();
        self.pending.lock().await.insert(id.clone(), sender);

        let request = Request {
            protocol_version: PROTOCOL_VERSION,
            id: id.clone(),
            method: method.to_string(),
            params,
        };
        let mut line = serde_json::to_string(&request).map_err(|e| SidecarError::Io(e.to_string()))?;
        line.push('\n');

        {
            let mut guard = self.stdin.lock().await;
            let stdin = guard.as_mut().ok_or(SidecarError::NotRunning)?;
            stdin
                .write_all(line.as_bytes())
                .await
                .map_err(|e| SidecarError::Io(e.to_string()))?;
            stdin.flush().await.map_err(|e| SidecarError::Io(e.to_string()))?;
        }

        let response = receiver.await.map_err(|_| SidecarError::Closed)?;
        // Checked on every reply, not only at the handshake. The backend is a
        // separate process that could in principle be replaced under a running
        // shell, and a field that is never read is a contract that is not kept.
        if response.protocol_version != 0 && response.protocol_version != PROTOCOL_VERSION {
            return Err(SidecarError::ProtocolMismatch {
                found: response.protocol_version,
                expected: PROTOCOL_VERSION,
            });
        }
        if !response.ok {
            return Err(SidecarError::Backend {
                code: response.error_code,
                message: response.error,
            });
        }
        Ok(response.result)
    }

    pub async fn shutdown(&self) {
        if let Some(mut child) = self.child.lock().await.take() {
            let _ = child.kill().await;
        }
    }
}
