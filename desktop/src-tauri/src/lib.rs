//! The TITAN desktop shell.
//!
//! Everything scientific lives in the Python backend. This process owns the
//! window, the filesystem dialogs and the child process, and forwards typed
//! messages between them. There is deliberately no command here that runs an
//! MD toolkit tool: the frontend cannot reach one because nothing exposes one.

mod sidecar;

use serde_json::Value;
use tauri::{Manager, State};

use sidecar::{Sidecar, SidecarError};

pub struct AppState {
    pub sidecar: Sidecar,
}

/// Where the backend lives. Configuration, not discovery — this machine has
/// five MD toolkit installations and several Python environments, and a shell that
/// searched `PATH` would find whichever came first. ADR 0001.
#[derive(serde::Deserialize, serde::Serialize)]
pub struct BackendConfig {
    pub python: String,
    pub backend_src: String,
}

/// Where to find the interpreter and the backend, on whichever machine this is.
///
/// The frontend used to carry both as string constants naming the author's home directory, so a built app started on exactly
/// one computer. Resolved here instead, in this order, and the first that exists wins:
///
/// * `TITAN_PYTHON` / `TITAN_BACKEND_SRC` — an explicit choice (the installer writes them into the launcher);
/// * the backend of the checkout this binary was built from, which is where `install.sh` builds it;
/// * a conda environment called `titan` under the usual roots (miniforge, miniconda, mambaforge, anaconda, micromamba);
/// * `python3` on `PATH`, as a last resort the backend will then complain about by name if a library is missing.
///
/// Configuration with a fallback chain, not a search of `PATH` first: this is still the ADR 0001 rule, with the chain made
/// explicit so a lab machine with three Pythons gets the one the installer made.
#[tauri::command]
fn backend_config() -> Result<BackendConfig, String> {
    let backend_src = std::env::var("TITAN_BACKEND_SRC")
        .ok()
        .filter(|p| std::path::Path::new(p).join("titan").is_dir())
        .or_else(|| {
            let built_from = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../backend/src");
            built_from
                .join("titan")
                .is_dir()
                .then(|| built_from.canonicalize().ok())
                .flatten()
                .map(|p| p.to_string_lossy().into_owned())
        })
        .ok_or_else(|| {
            "TITAN cannot find its Python backend. Set TITAN_BACKEND_SRC to the backend/src directory of your checkout, \
             or run install.sh from the checkout the app was built in."
                .to_string()
        })?;

    let python = std::env::var("TITAN_PYTHON")
        .ok()
        .filter(|p| std::path::Path::new(p).is_file())
        .or_else(|| {
            let home = std::env::var("HOME").ok()?;
            ["miniforge3", "mambaforge", "miniconda3", "anaconda3", ".conda", "micromamba"]
                .iter()
                .flat_map(|root| {
                    [
                        format!("{home}/{root}/envs/titan/bin/python"),
                        format!("{home}/.local/share/{root}/envs/titan/bin/python"),
                    ]
                })
                .find(|candidate| std::path::Path::new(candidate).is_file())
        })
        .unwrap_or_else(|| "python3".to_string());

    Ok(BackendConfig { python, backend_src })
}

#[tauri::command]
async fn backend_start(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
    config: BackendConfig,
) -> Result<(), SidecarError> {
    state
        .sidecar
        .start(app, &config.python, &config.backend_src)
        .await
}

/// The single door to the backend.
///
/// One command rather than one per method: the method list belongs to the
/// protocol, and mirroring it in Rust would be a second contract to keep in
/// step with the first.
#[tauri::command]
async fn backend_call(
    state: State<'_, AppState>,
    method: String,
    params: Value,
) -> Result<Value, SidecarError> {
    state.sidecar.call(&method, params).await
}

#[tauri::command]
async fn backend_stop(state: State<'_, AppState>) -> Result<(), SidecarError> {
    state.sidecar.shutdown().await;
    Ok(())
}

/// The scripted plan for a smoke run, or `null`.
///
/// Read from `TITAN_SMOKE`, which nothing sets in a normal launch. The
/// application has no other automation entry point, and this one produces a
/// report file rather than changing what the interface does.
#[tauri::command]
fn smoke_plan() -> Option<Value> {
    std::env::var("TITAN_SMOKE")
        .ok()
        .and_then(|raw| serde_json::from_str(&raw).ok())
}

#[tauri::command]
fn smoke_report(path: String, body: String) -> Result<(), String> {
    std::fs::write(path, body).map_err(|e| e.to_string())
}

/// Read the recorder's marker file, so the scripted run can wait for it.
#[tauri::command]
fn smoke_marker(path: String) -> String {
    std::fs::read_to_string(path).unwrap_or_default()
}

/// End the process once the scripted run has reported, so the smoke test does
/// not need to kill a window it cannot see.
#[tauri::command]
async fn smoke_finish(app: tauri::AppHandle, state: State<'_, AppState>) -> Result<(), ()> {
    state.sidecar.shutdown().await;
    app.exit(0);
    Ok(())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .setup(|app| {
            app.manage(AppState {
                sidecar: Sidecar::new(),
            });
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            backend_config,
            backend_start,
            backend_call,
            backend_stop,
            smoke_plan,
            smoke_report,
            smoke_marker,
            smoke_finish
        ])
        .run(tauri::generate_context!())
        .expect("error while running TITAN");
}
