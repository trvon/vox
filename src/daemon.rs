use crate::config::{self, Config};
use crate::stt::SttEngine;
use crate::tts::TtsEngine;

use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

const DEFAULT_PORT: u16 = 3030;

/// Parsed PID file content: `<pid>:<port>`
#[derive(Debug, Clone, PartialEq)]
pub struct DaemonState {
    pub pid: u32,
    pub port: u16,
}

impl DaemonState {
    pub fn parse(s: &str) -> Option<Self> {
        let (pid_str, port_str) = s.trim().split_once(':')?;
        Some(Self {
            pid: pid_str.parse().ok()?,
            port: port_str.parse().ok()?,
        })
    }

    pub fn serialize(&self) -> String {
        format!("{}:{}", self.pid, self.port)
    }

    /// Check if the process is still alive via kill(pid, 0).
    pub fn is_running(&self) -> bool {
        // SAFETY: signal 0 doesn't send a signal, just checks if process exists
        unsafe { libc::kill(self.pid as i32, 0) == 0 }
    }
}

/// Resolve the PID file path.
/// Prefers `$XDG_RUNTIME_DIR/vox.pid`, falls back to `~/.local/share/vox/vox.pid`.
pub fn pid_file_path() -> PathBuf {
    if let Ok(runtime) = std::env::var("XDG_RUNTIME_DIR") {
        return PathBuf::from(runtime).join("vox.pid");
    }
    dirs::data_local_dir()
        .unwrap_or_else(|| {
            dirs::home_dir()
                .map(|h| h.join(".local").join("share"))
                .unwrap_or_else(|| PathBuf::from("."))
        })
        .join("vox")
        .join("vox.pid")
}

/// Read and validate the PID file. Removes stale files automatically.
pub fn read_state() -> Option<DaemonState> {
    let path = pid_file_path();
    let contents = fs::read_to_string(&path).ok()?;
    let state = DaemonState::parse(&contents)?;

    if state.is_running() {
        Some(state)
    } else {
        // Stale PID file — clean it up
        let _ = fs::remove_file(&path);
        None
    }
}

/// Write the PID file for the current process.
pub fn write_pid_file(port: u16) -> eyre::Result<()> {
    let path = pid_file_path();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let state = DaemonState {
        pid: std::process::id(),
        port,
    };
    fs::write(&path, state.serialize())?;
    Ok(())
}

/// Remove the PID file.
pub fn remove_pid_file() {
    let _ = fs::remove_file(pid_file_path());
}

/// Daemonize by re-executing the current binary as a detached child process.
///
/// This avoids `fork()`, which is unsafe on macOS when Objective-C frameworks
/// (CoreAudio via cpal) are in use — the ObjC runtime crashes if classes are
/// initialized in a forked child.
pub fn daemonize(port: Option<u16>) -> eyre::Result<()> {
    let exe = std::env::current_exe()?;
    let log_path = log_file_path();
    if let Some(parent) = log_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let log_file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)?;

    let mut cmd = std::process::Command::new(exe);
    cmd.args(["daemon", "start", "--foreground"]);
    if let Some(p) = port {
        cmd.args(["-p", &p.to_string()]);
    }
    cmd.stdin(std::process::Stdio::null());
    cmd.stdout(std::process::Stdio::null());
    cmd.stderr(log_file);

    let child = cmd.spawn()?;
    eprintln!("Vox daemon started (pid {})", child.id());
    Ok(())
}

/// Resolve the daemon log file path.
///
/// `VOX_LOG_FILE` wins when set, which is how the launchd plist and systemd
/// unit stay in sync with whatever this function chooses instead of each
/// guessing a directory. Otherwise the OS convention applies: macOS logs
/// belong under `~/Library/Logs` (Console.app surfaces them), and XDG puts
/// durable per-user state under `$XDG_STATE_HOME`, not `$XDG_DATA_HOME`.
pub fn log_file_path() -> PathBuf {
    if let Some(explicit) = std::env::var_os("VOX_LOG_FILE")
        && !explicit.is_empty()
    {
        return PathBuf::from(explicit);
    }

    if cfg!(target_os = "macos")
        && let Some(home) = dirs::home_dir()
    {
        return home
            .join("Library")
            .join("Logs")
            .join("vox")
            .join("vox-daemon.log");
    }

    let state_dir = std::env::var_os("XDG_STATE_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            dirs::home_dir()
                .map(|h| h.join(".local").join("state"))
                .unwrap_or_else(|| PathBuf::from("."))
        });
    state_dir.join("vox").join("vox-daemon.log")
}

/// Resolve port from CLI arg > VOX_PORT env > default 3030.
pub fn resolve_port(cli_port: Option<u16>) -> u16 {
    cli_port
        .or_else(|| std::env::var("VOX_PORT").ok().and_then(|p| p.parse().ok()))
        .unwrap_or(DEFAULT_PORT)
}

/// Build the `/mcp` HTTP router with origin validation enabled so browser pages
/// cannot drive the local microphone/speaker daemon via DNS-rebinding or CSRF.
pub(crate) fn build_mcp_router<S, F>(
    factory: F,
    ct: tokio_util::sync::CancellationToken,
) -> axum::Router
where
    S: rmcp::ServerHandler + Send + 'static,
    F: Fn() -> std::io::Result<S> + Send + Sync + 'static,
{
    use rmcp::transport::streamable_http_server::{
        StreamableHttpServerConfig, StreamableHttpService, session::local::LocalSessionManager,
    };

    let service = StreamableHttpService::new(
        factory,
        Arc::new(LocalSessionManager::default()),
        StreamableHttpServerConfig::default()
            // Legacy (< 2026-07-28) clients still get sessions; newer clients are stateless.
            .with_legacy_session_mode(true)
            .with_cancellation_token(ct.child_token())
            // The daemon controls the microphone: reject every browser Origin so a web
            // page cannot drive it (DNS-rebinding / CSRF). Non-browser clients send no Origin.
            .enforce_origin_validation(),
    );

    axum::Router::new().nest_service("/mcp", service)
}

/// Start the HTTP daemon.
pub async fn start(tts: TtsEngine, stt: SttEngine, config: Config, port: u16) -> eyre::Result<()> {
    let tts = Arc::new(Mutex::new(tts));
    let stt = Arc::new(Mutex::new(stt));
    let config = config.into_shared();
    let _watcher = config::start_config_watcher(config.clone());

    let ct = tokio_util::sync::CancellationToken::new();
    let runtime = crate::runtime::VoiceRuntime::with_shared(tts, stt, config.clone());

    let router = build_mcp_router(
        {
            // One runtime for the whole process: sessions are per-connection (or
            // per-request for stateless clients) but voice state must persist.
            let runtime = runtime.clone();
            move || Ok(crate::server::VoiceMcpServer::from_runtime(runtime.clone()))
        },
        ct.clone(),
    );
    let addr = format!("127.0.0.1:{port}");
    let listener = tokio::net::TcpListener::bind(&addr).await?;

    // Write PID file after successful bind
    write_pid_file(port)?;
    eprintln!("Vox MCP daemon listening on http://{addr}/mcp");

    let ct_shutdown = ct.clone();
    axum::serve(listener, router)
        .with_graceful_shutdown(async move {
            let mut sigterm =
                tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
                    .expect("failed to install SIGTERM handler");
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {
                    eprintln!("\nShutting down (SIGINT)...");
                }
                _ = sigterm.recv() => {
                    eprintln!("\nShutting down (SIGTERM)...");
                }
            }
            ct_shutdown.cancel();
        })
        .await?;

    // Finalize any running recordings so their WAV/transcript/manifest are complete.
    runtime.shutdown().await;

    remove_pid_file();
    Ok(())
}

/// Stop a running daemon by sending SIGTERM.
pub fn stop_daemon() -> eyre::Result<()> {
    stop_daemon_at(&pid_file_path())
}

/// Stop the tracked daemon if there is one.
///
/// A missing PID file means nothing to stop, which is not an error for callers
/// like `daemon restart`. A stop that times out *is* an error, so the caller can
/// abort instead of starting a second daemon beside the surviving one.
pub fn stop_daemon_if_running() -> eyre::Result<()> {
    let path = pid_file_path();
    if path.exists() {
        stop_daemon_at(&path)
    } else {
        Ok(())
    }
}

/// Stop the daemon described by `path`, which lets tests use a private PID file
/// instead of mutating `XDG_RUNTIME_DIR` while other tests run in parallel.
fn stop_daemon_at(path: &std::path::Path) -> eyre::Result<()> {
    let contents = fs::read_to_string(path)
        .map_err(|_| eyre::eyre!("No PID file found — daemon is not running"))?;
    let state = DaemonState::parse(&contents).ok_or_else(|| eyre::eyre!("Corrupt PID file"))?;

    if !state.is_running() {
        let _ = fs::remove_file(path);
        eprintln!("Daemon is not running (stale PID file cleaned up)");
        return Ok(());
    }

    eprintln!("Stopping vox daemon (pid {})...", state.pid);
    // SAFETY: sending SIGTERM to a known running process
    unsafe {
        libc::kill(state.pid as i32, libc::SIGTERM);
    }

    // Wait up to 5 seconds for the process to exit
    for _ in 0..50 {
        std::thread::sleep(std::time::Duration::from_millis(100));
        if !state.is_running() {
            let _ = fs::remove_file(path);
            eprintln!("Daemon stopped");
            return Ok(());
        }
    }

    eyre::bail!(
        "Daemon (pid {}) did not stop within 5 seconds. Run `kill {}` to force it to stop. The PID file was kept so `vox daemon status` can still report it.",
        state.pid,
        state.pid
    );
}

/// Tail the daemon log file for live viewing.
pub fn daemon_log() -> eyre::Result<()> {
    let path = log_file_path();
    if !path.exists() {
        eyre::bail!("No log file found at {}", path.display());
    }
    eprintln!("Tailing {}", path.display());
    let status = std::process::Command::new("tail")
        .args(["-f", &path.to_string_lossy()])
        .status()
        .map_err(|e| eyre::eyre!("Failed to run tail: {e}"))?;
    if !status.success() {
        eyre::bail!("tail exited with status {status}");
    }
    Ok(())
}

/// Print daemon status and return exit code (0 = running, 1 = not running).
pub fn daemon_status() -> i32 {
    match read_state() {
        Some(state) => {
            eprintln!(
                "Vox daemon is running (pid {}, port {})",
                state.pid, state.port
            );
            0
        }
        None => {
            eprintln!("Vox daemon is not running");
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;
    use std::io::{BufRead, BufReader};
    use std::process::{Command, Stdio};

    #[test]
    fn daemon_state_parse_valid() {
        let state = DaemonState::parse("12345:3030").unwrap();
        assert_eq!(state.pid, 12345);
        assert_eq!(state.port, 3030);
    }

    #[test]
    fn daemon_state_parse_with_whitespace() {
        let state = DaemonState::parse("  12345:3030  \n").unwrap();
        assert_eq!(state.pid, 12345);
        assert_eq!(state.port, 3030);
    }

    #[test]
    fn daemon_state_roundtrip() {
        let state = DaemonState {
            pid: 42,
            port: 8080,
        };
        let serialized = state.serialize();
        let parsed = DaemonState::parse(&serialized).unwrap();
        assert_eq!(state, parsed);
    }

    #[test]
    fn daemon_state_parse_invalid_no_colon() {
        assert!(DaemonState::parse("12345").is_none());
    }

    #[test]
    fn daemon_state_parse_invalid_not_numbers() {
        assert!(DaemonState::parse("abc:def").is_none());
    }

    #[test]
    fn daemon_state_parse_empty() {
        assert!(DaemonState::parse("").is_none());
    }

    static VOX_PORT_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn resolve_port_cli_takes_precedence() {
        let _guard = VOX_PORT_LOCK.lock().unwrap();
        unsafe { env::set_var("VOX_PORT", "9999") };
        assert_eq!(resolve_port(Some(4000)), 4000);
        unsafe { env::remove_var("VOX_PORT") };
    }

    #[test]
    fn resolve_port_env_fallback() {
        let _guard = VOX_PORT_LOCK.lock().unwrap();
        unsafe { env::set_var("VOX_PORT", "9999") };
        assert_eq!(resolve_port(None), 9999);
        unsafe { env::remove_var("VOX_PORT") };
    }

    #[test]
    fn resolve_port_default() {
        let _guard = VOX_PORT_LOCK.lock().unwrap();
        unsafe { env::remove_var("VOX_PORT") };
        assert_eq!(resolve_port(None), 3030);
    }

    #[test]
    fn pid_file_write_read_cleanup() {
        // Use a unique temp dir and write/read PID file directly to avoid
        // env var races with parallel tests.
        let tmp = tempfile::tempdir().unwrap();
        let pid_path = tmp.path().join("vox.pid");

        let state = DaemonState {
            pid: std::process::id(),
            port: 3030,
        };
        fs::write(&pid_path, state.serialize()).unwrap();
        assert!(pid_path.exists());

        // Read contents
        let contents = fs::read_to_string(&pid_path).unwrap();
        let parsed = DaemonState::parse(&contents).unwrap();
        assert_eq!(parsed.pid, std::process::id());
        assert_eq!(parsed.port, 3030);

        // Current process should be detected as running
        assert!(parsed.is_running());

        // Cleanup
        fs::remove_file(&pid_path).unwrap();
        assert!(!pid_path.exists());
    }

    #[test]
    fn stale_pid_file_detected() {
        // Write a PID file with a PID that definitely doesn't exist
        // and verify is_running returns false.
        let state = DaemonState {
            pid: 999_999_999,
            port: 3030,
        };
        assert!(!state.is_running());
    }

    #[test]
    fn stop_keeps_pid_file_when_process_ignores_sigterm() {
        let tmp = tempfile::tempdir().unwrap();
        let mut child = Command::new("sh")
            .args(["-c", "trap '' TERM; echo ready; sleep 30"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let pid = child.id();
        let mut ready = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut ready)
            .unwrap();
        assert_eq!(ready.trim(), "ready");

        // A private path keeps this test off the real daemon's PID file even
        // when tests run in parallel.
        let pid_path = tmp.path().join("vox.pid");
        fs::write(&pid_path, DaemonState { pid, port: 3030 }.serialize()).unwrap();

        let error = stop_daemon_at(&pid_path).unwrap_err().to_string();
        assert!(error.contains(&pid.to_string()));
        assert!(error.contains(&format!("kill {pid}")));
        assert_eq!(
            fs::read_to_string(&pid_path).unwrap(),
            format!("{pid}:3030")
        );

        unsafe {
            libc::kill(pid as i32, libc::SIGKILL);
        }
        child.wait().unwrap();
        fs::remove_file(pid_path).unwrap();
    }

    #[test]
    fn pid_file_path_uses_xdg_runtime() {
        let tmp = tempfile::tempdir().unwrap();
        unsafe { env::set_var("XDG_RUNTIME_DIR", tmp.path()) };
        let path = pid_file_path();
        assert_eq!(path, tmp.path().join("vox.pid"));
        unsafe { env::remove_var("XDG_RUNTIME_DIR") };
    }

    #[tokio::test]
    async fn mcp_http_rejects_disallowed_origin_and_accepts_local_requests() {
        let tmp = tempfile::tempdir().unwrap();
        let config = Config {
            recordings_dir: Some(tmp.path().join("recordings")),
            ..Config::default()
        }
        .into_shared();
        let runtime = crate::runtime::VoiceRuntime::stub(config);
        let ct = tokio_util::sync::CancellationToken::new();
        let router = build_mcp_router(
            {
                let runtime = runtime.clone();
                move || Ok(crate::server::VoiceMcpServer::from_runtime(runtime.clone()))
            },
            ct.clone(),
        );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server_task = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });

        let url = format!("http://{addr}/mcp");
        let client = reqwest::Client::new();
        let init_body = serde_json::json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-11-25",
                "capabilities": {},
                "clientInfo": { "name": "test", "version": "0.1.0" }
            }
        })
        .to_string();

        // Browser Origin headers must be rejected with 403 Forbidden (CSRF protection).
        for origin in ["https://evil.example", "http://localhost:3000"] {
            let resp = client
                .post(&url)
                .header("Content-Type", "application/json")
                .header("Accept", "application/json, text/event-stream")
                .header("Origin", origin)
                .body(init_body.clone())
                .send()
                .await
                .unwrap();
            assert_eq!(
                resp.status(),
                reqwest::StatusCode::FORBIDDEN,
                "Origin '{origin}' should be rejected with 403 Forbidden"
            );
        }

        // Non-browser local request without Origin succeeds.
        let ok_resp = client
            .post(&url)
            .header("Content-Type", "application/json")
            .header("Accept", "application/json, text/event-stream")
            .body(init_body)
            .send()
            .await
            .unwrap();
        assert!(
            ok_resp.status().is_success(),
            "local request without Origin should succeed, got {}",
            ok_resp.status()
        );
        assert!(
            ok_resp.headers().get("mcp-session-id").is_some(),
            "initialize should return Mcp-Session-Id header"
        );

        // End-to-end tool_client call over HTTP against the real MCP server.
        let res =
            crate::tool_client::call_tool(Some(&url), "tts_queue_status", serde_json::json!({}))
                .await
                .unwrap();
        assert!(res.ok);
        assert_eq!(res.result["pending_count"], 0);

        // End-to-end validation error from say propagates cleanly as MCP error.
        let err = crate::tool_client::call_tool(
            Some(&url),
            "say",
            serde_json::json!({"message": "hi", "voice": "not_a_real_voice"}),
        )
        .await
        .unwrap_err();
        let cli_err = crate::tool_client::map_error("say", &err);
        assert!(!cli_err.ok);
        assert!(cli_err.message.contains("not_a_real_voice"));

        ct.cancel();
        server_task.abort();
    }
}
