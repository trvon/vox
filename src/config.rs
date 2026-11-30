use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::{Arc, RwLock};

const APP_NAME: &str = "vox";

/// Thread-safe shared config: readable by many, writable on reload.
pub type SharedConfig = Arc<RwLock<Config>>;

#[derive(Debug, Deserialize, Serialize, Clone)]
#[serde(default)]
pub struct DspConfig {
    pub hpf_cutoff_hz: f64,
    pub noise_gate_rms: f32,
    pub noise_gate_window: usize,
    pub normalize_threshold: f32,
}

impl Default for DspConfig {
    fn default() -> Self {
        Self {
            hpf_cutoff_hz: 200.0,
            noise_gate_rms: 0.01,
            noise_gate_window: 512,
            normalize_threshold: 0.5,
        }
    }
}

#[derive(Debug, Deserialize, Serialize, Clone, Copy, Eq, PartialEq, clap::ValueEnum, Default)]
pub enum KokoroModel {
    #[serde(rename = "int8-v1_1")]
    #[value(name = "int8-v1_1")]
    #[default]
    Int8V11,
    #[serde(rename = "fp32-v1_1")]
    #[value(name = "fp32-v1_1")]
    Fp32V11,
}

impl KokoroModel {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Int8V11 => "int8-v1_1",
            Self::Fp32V11 => "fp32-v1_1",
        }
    }

    pub fn model_dir_name(self) -> &'static str {
        match self {
            Self::Int8V11 => "kokoro-int8-multi-lang-v1_1",
            Self::Fp32V11 => "kokoro-multi-lang-v1_1",
        }
    }

    pub fn model_file_name(self) -> &'static str {
        match self {
            Self::Int8V11 => "model.int8.onnx",
            Self::Fp32V11 => "model.onnx",
        }
    }
}

impl std::fmt::Display for KokoroModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for KokoroModel {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "int8-v1_1" | "int8" => Ok(Self::Int8V11),
            "fp32-v1_1" | "fp32" => Ok(Self::Fp32V11),
            other => Err(format!(
                "Invalid kokoro_model: {other}. Valid values: int8-v1_1, fp32-v1_1"
            )),
        }
    }
}

/// Speech-to-text model. Files live in `model_dir/<dir_name>`.
#[derive(Debug, Deserialize, Serialize, Clone, Copy, Eq, PartialEq, clap::ValueEnum, Default)]
#[serde(rename_all = "kebab-case")]
#[value(rename_all = "kebab-case")]
pub enum SttModel {
    /// Moonshine Base int8 (~60M params): fast, small, no token timestamps.
    #[default]
    MoonshineBase,
    /// NVIDIA Parakeet TDT 0.6B v2 int8 (English): punctuated, token timestamps.
    ParakeetTdtV2,
    /// NVIDIA Parakeet TDT 0.6B v3 int8 (25 European languages).
    ParakeetTdtV3,
}

impl SttModel {
    pub const ALL: [SttModel; 3] = [
        SttModel::MoonshineBase,
        SttModel::ParakeetTdtV2,
        SttModel::ParakeetTdtV3,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::MoonshineBase => "moonshine-base",
            Self::ParakeetTdtV2 => "parakeet-tdt-v2",
            Self::ParakeetTdtV3 => "parakeet-tdt-v3",
        }
    }

    pub fn dir_name(self) -> &'static str {
        match self {
            Self::MoonshineBase => "sherpa-onnx-moonshine-base-en-int8",
            Self::ParakeetTdtV2 => "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8",
            Self::ParakeetTdtV3 => "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8",
        }
    }

    pub fn archive_url(self) -> String {
        format!(
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/{}.tar.bz2",
            self.dir_name()
        )
    }

    /// Files that must exist for the model to load.
    pub fn required_files(self) -> &'static [&'static str] {
        match self {
            Self::MoonshineBase => &[
                "preprocess.onnx",
                "encode.int8.onnx",
                "uncached_decode.int8.onnx",
                "cached_decode.int8.onnx",
                "tokens.txt",
            ],
            Self::ParakeetTdtV2 | Self::ParakeetTdtV3 => &[
                "encoder.int8.onnx",
                "decoder.int8.onnx",
                "joiner.int8.onnx",
                "tokens.txt",
            ],
        }
    }

    /// Whether recognition results carry per-token timestamps.
    pub fn has_timestamps(self) -> bool {
        !matches!(self, Self::MoonshineBase)
    }
}

impl std::fmt::Display for SttModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for SttModel {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        let s = s.trim().to_ascii_lowercase();
        Self::ALL
            .into_iter()
            .find(|m| m.as_str() == s)
            .ok_or_else(|| {
                let valid: Vec<_> = Self::ALL.iter().map(|m| m.as_str()).collect();
                format!("Invalid stt_model: {s}. Valid values: {}", valid.join(", "))
            })
    }
}

#[derive(Debug, Deserialize, Serialize, Clone)]
#[serde(default)]
pub struct Config {
    pub model_dir: PathBuf,
    pub kokoro_model: KokoroModel,
    pub stt_model: SttModel,
    pub voice: String,
    pub speed: f32,
    pub log_level: String,
    pub tts_num_threads: Option<i32>,
    /// Where long-form recordings and file transcriptions are stored.
    /// Defaults to `$XDG_DATA_HOME/vox/recordings`.
    pub recordings_dir: Option<PathBuf>,
    /// Seconds of inactivity before unloading idle TTS/STT engines to reclaim RAM.
    /// Set to `0` to keep loaded engines resident indefinitely.
    pub idle_unload_secs: u64,
    pub dsp: DspConfig,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            model_dir: default_model_dir(),
            kokoro_model: KokoroModel::Int8V11,
            stt_model: SttModel::default(),
            voice: "af_heart".to_string(),
            speed: 1.4,
            log_level: "info".to_string(),
            tts_num_threads: None,
            recordings_dir: None,
            idle_unload_secs: 300,
            dsp: DspConfig::default(),
        }
    }
}

/// Resolve XDG_DATA_HOME or platform default for model storage
fn default_model_dir() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
        return PathBuf::from(xdg).join(APP_NAME).join("models");
    }
    dirs::data_local_dir()
        .unwrap_or_else(|| {
            dirs::home_dir()
                .map(|h| h.join(".local").join("share"))
                .unwrap_or_else(|| PathBuf::from("."))
        })
        .join(APP_NAME)
        .join("models")
}

/// Resolve XDG_CONFIG_HOME or platform default for config file
fn config_path() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
        return PathBuf::from(xdg).join(APP_NAME).join("config.toml");
    }
    dirs::config_dir()
        .unwrap_or_else(|| {
            dirs::home_dir()
                .map(|h| h.join(".config"))
                .unwrap_or_else(|| PathBuf::from("."))
        })
        .join(APP_NAME)
        .join("config.toml")
}

/// Keys `vox config set` accepts and `vox config get` reports.
pub const CONFIG_KEYS: &[&str] = &[
    "voice",
    "speed",
    "model_dir",
    "recordings_dir",
    "kokoro_model",
    "stt_model",
    "log_level",
    "idle_unload_secs",
    "dsp.hpf_cutoff_hz",
    "dsp.noise_gate_rms",
    "dsp.noise_gate_window",
    "dsp.normalize_threshold",
];

impl Config {
    /// Wrap this config in a SharedConfig (Arc<RwLock<Config>>).
    pub fn into_shared(self) -> SharedConfig {
        Arc::new(RwLock::new(self))
    }

    /// Reload config from disk and swap it into the shared handle.
    pub fn reload_into(shared: &SharedConfig) -> Result<(), String> {
        let new = Config::load();
        *shared
            .write()
            .map_err(|e| format!("Config lock poisoned: {e}"))? = new;
        tracing::info!("Config reloaded from disk");
        Ok(())
    }

    pub fn load() -> Self {
        let mut config = Self::default();

        // Load from TOML file if it exists
        let path = config_path();
        if path.exists()
            && let Ok(contents) = std::fs::read_to_string(&path)
        {
            if let Ok(mut file_config) = toml::from_str::<Config>(&contents) {
                let defaults = Self::default();
                if let Err(e) = crate::tts::resolve_voice_id(&file_config.voice) {
                    tracing::warn!("Invalid voice in config file: {e}; using default");
                    file_config.voice = defaults.voice;
                }
                if let Err(e) = crate::tts::validate_speed(file_config.speed) {
                    tracing::warn!("Invalid speed in config file: {e}; using default");
                    file_config.speed = defaults.speed;
                }
                config = file_config;
            } else {
                tracing::warn!("Failed to parse config file at {}", path.display());
            }
        }

        // Override with env vars (VOX_ prefix)
        if let Ok(val) = std::env::var("VOX_MODEL_DIR") {
            config.model_dir = PathBuf::from(val);
        }
        if let Ok(val) = std::env::var("VOX_KOKORO_MODEL") {
            match val.parse::<KokoroModel>() {
                Ok(model) => {
                    config.kokoro_model = model;
                }
                Err(e) => {
                    tracing::warn!("{e}");
                }
            }
        }
        if let Ok(val) = std::env::var("VOX_STT_MODEL") {
            match val.parse::<SttModel>() {
                Ok(m) => config.stt_model = m,
                Err(e) => tracing::warn!("{e}"),
            }
        }
        if let Ok(val) = std::env::var("VOX_RECORDINGS_DIR") {
            config.recordings_dir = Some(PathBuf::from(val));
        }
        if let Ok(val) = std::env::var("VOX_VOICE") {
            match crate::tts::resolve_voice_id(&val) {
                Ok(_) => config.voice = val,
                Err(e) => tracing::warn!("Ignoring invalid VOX_VOICE: {e}"),
            }
        }
        if let Ok(val) = std::env::var("VOX_SPEED") {
            match val
                .parse::<f32>()
                .map_err(|_| format!("invalid speed '{val}'"))
                .and_then(|s| crate::tts::validate_speed(s).map_err(|e| e.to_string()))
            {
                Ok(speed) => config.speed = speed,
                Err(e) => tracing::warn!("Ignoring invalid VOX_SPEED: {e}"),
            }
        }
        if let Ok(val) = std::env::var("VOX_LOG_LEVEL") {
            config.log_level = val;
        }
        if let Ok(val) = std::env::var("VOX_TTS_THREADS")
            && let Ok(threads) = val.parse()
        {
            config.tts_num_threads = Some(threads);
        }
        if let Ok(val) = std::env::var("VOX_IDLE_UNLOAD_SECS")
            && let Ok(secs) = val.parse()
        {
            config.idle_unload_secs = secs;
        }

        // DSP env overrides
        if let Ok(val) = std::env::var("VOX_DSP_HPF_CUTOFF_HZ")
            && let Ok(v) = val.parse()
        {
            config.dsp.hpf_cutoff_hz = v;
        }
        if let Ok(val) = std::env::var("VOX_DSP_NOISE_GATE_RMS")
            && let Ok(v) = val.parse()
        {
            config.dsp.noise_gate_rms = v;
        }
        if let Ok(val) = std::env::var("VOX_DSP_NOISE_GATE_WINDOW")
            && let Ok(v) = val.parse()
        {
            config.dsp.noise_gate_window = v;
        }
        if let Ok(val) = std::env::var("VOX_DSP_NORMALIZE_THRESHOLD")
            && let Ok(v) = val.parse()
        {
            config.dsp.normalize_threshold = v;
        }

        config
    }

    /// Return the config file path
    pub fn config_path() -> PathBuf {
        config_path()
    }

    /// Get a config value by key name
    pub fn get_value(&self, key: &str) -> Option<String> {
        match key {
            "voice" => Some(self.voice.clone()),
            "speed" => Some(self.speed.to_string()),
            "model_dir" => Some(self.model_dir.to_string_lossy().to_string()),
            "kokoro_model" => Some(self.kokoro_model.to_string()),
            "stt_model" => Some(self.stt_model.to_string()),
            "log_level" => Some(self.log_level.clone()),
            "recordings_dir" => Some(self.recordings_dir().to_string_lossy().to_string()),
            "idle_unload_secs" => Some(self.idle_unload_secs.to_string()),
            "dsp.hpf_cutoff_hz" => Some(self.dsp.hpf_cutoff_hz.to_string()),
            "dsp.noise_gate_rms" => Some(self.dsp.noise_gate_rms.to_string()),
            "dsp.noise_gate_window" => Some(self.dsp.noise_gate_window.to_string()),
            "dsp.normalize_threshold" => Some(self.dsp.normalize_threshold.to_string()),
            _ => None,
        }
    }

    /// Set a config value by key and persist to disk
    pub fn set_value(key: &str, value: &str) -> std::result::Result<(), String> {
        let path = config_path();

        // Read existing TOML table or start fresh
        let mut table = if path.exists() {
            let contents = std::fs::read_to_string(&path)
                .map_err(|e| format!("Failed to read config: {e}"))?;
            contents
                .parse::<toml::Table>()
                .map_err(|e| format!("Failed to parse config: {e}"))?
        } else {
            toml::Table::new()
        };

        // Validate and insert
        match key {
            "voice" => {
                crate::tts::resolve_voice_id(value).map_err(|e| e.to_string())?;
                table.insert(key.to_string(), toml::Value::String(value.to_string()));
            }
            "speed" => {
                let v: f32 = value
                    .parse()
                    .map_err(|_| format!("Invalid speed: {value}"))?;
                crate::tts::validate_speed(v).map_err(|e| e.to_string())?;
                table.insert(key.to_string(), toml::Value::Float(v as f64));
            }
            "model_dir" | "recordings_dir" => {
                table.insert(key.to_string(), toml::Value::String(value.to_string()));
            }
            "kokoro_model" => {
                let model = value.parse::<KokoroModel>()?;
                table.insert(key.to_string(), toml::Value::String(model.to_string()));
            }
            "stt_model" => {
                let model = value.parse::<SttModel>()?;
                table.insert(key.to_string(), toml::Value::String(model.to_string()));
            }
            "log_level" => {
                table.insert(key.to_string(), toml::Value::String(value.to_string()));
            }
            "idle_unload_secs" => {
                let v: i64 = value
                    .parse::<u64>()
                    .map_err(|_| format!("Invalid idle_unload_secs: {value}"))?
                    .try_into()
                    .map_err(|_| format!("Invalid idle_unload_secs: {value}"))?;
                table.insert(key.to_string(), toml::Value::Integer(v));
            }
            k if k.starts_with("dsp.") => {
                let dsp_table = table
                    .entry("dsp")
                    .or_insert_with(|| toml::Value::Table(toml::Table::new()))
                    .as_table_mut()
                    .ok_or_else(|| "dsp is not a table".to_string())?;
                let field = &k[4..];
                match field {
                    "hpf_cutoff_hz" => {
                        let v: f64 = value
                            .parse()
                            .map_err(|_| format!("Invalid hpf_cutoff_hz: {value}"))?;
                        dsp_table.insert(field.to_string(), toml::Value::Float(v));
                    }
                    "noise_gate_rms" => {
                        let v: f64 = value
                            .parse::<f32>()
                            .map_err(|_| format!("Invalid noise_gate_rms: {value}"))?
                            as f64;
                        dsp_table.insert(field.to_string(), toml::Value::Float(v));
                    }
                    "noise_gate_window" => {
                        let v: i64 = value
                            .parse()
                            .map_err(|_| format!("Invalid noise_gate_window: {value}"))?;
                        dsp_table.insert(field.to_string(), toml::Value::Integer(v));
                    }
                    "normalize_threshold" => {
                        let v: f64 = value
                            .parse::<f32>()
                            .map_err(|_| format!("Invalid normalize_threshold: {value}"))?
                            as f64;
                        dsp_table.insert(field.to_string(), toml::Value::Float(v));
                    }
                    _ => {
                        return Err(format!(
                            "Unknown DSP key: {field}\nValid DSP keys: hpf_cutoff_hz, noise_gate_rms, noise_gate_window, normalize_threshold"
                        ));
                    }
                }
            }
            _ => {
                return Err(format!(
                    "Unknown config key: {key}\nValid keys: {}",
                    CONFIG_KEYS.join(", ")
                ));
            }
        }

        // Write back
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create config dir: {e}"))?;
        }
        let out = toml::to_string_pretty(&table)
            .map_err(|e| format!("Failed to serialize config: {e}"))?;
        std::fs::write(&path, out).map_err(|e| format!("Failed to write config: {e}"))?;

        Ok(())
    }

    /// Remove the `[dsp]` section from the config file, reverting to defaults on next load.
    pub fn reset_dsp() -> std::result::Result<(), String> {
        let path = config_path();
        if !path.exists() {
            return Ok(()); // no config file = already defaults
        }
        let contents =
            std::fs::read_to_string(&path).map_err(|e| format!("Failed to read config: {e}"))?;
        let mut table: toml::Table = contents
            .parse()
            .map_err(|e| format!("Failed to parse config: {e}"))?;
        table.remove("dsp");
        let new_contents = toml::to_string_pretty(&table)
            .map_err(|e| format!("Failed to serialize config: {e}"))?;
        std::fs::write(&path, new_contents).map_err(|e| format!("Failed to write config: {e}"))?;
        Ok(())
    }

    /// Display all config values as valid TOML.
    pub fn display_all(&self) -> String {
        let s = |v: &str| toml::Value::String(v.to_string()).to_string();
        let model_dir = self.model_dir.display().to_string();
        let recordings_dir = self.recordings_dir().display().to_string();
        format!(
            "voice = {}\nspeed = {}\nmodel_dir = {}\nrecordings_dir = {}\nkokoro_model = {}\nstt_model = {}\nlog_level = {}\nidle_unload_secs = {}\n\n[dsp]\nhpf_cutoff_hz = {}\nnoise_gate_rms = {}\nnoise_gate_window = {}\nnormalize_threshold = {}",
            s(&self.voice),
            self.speed,
            s(&model_dir),
            s(&recordings_dir),
            s(self.kokoro_model.as_str()),
            s(self.stt_model.as_str()),
            s(&self.log_level),
            self.idle_unload_secs,
            self.dsp.hpf_cutoff_hz,
            self.dsp.noise_gate_rms,
            self.dsp.noise_gate_window,
            self.dsp.normalize_threshold,
        )
    }

    /// Resolve path for the Moonshine model directory
    pub fn moonshine_dir(&self) -> PathBuf {
        self.model_dir.join(SttModel::MoonshineBase.dir_name())
    }

    /// Resolve path for the configured STT model directory
    pub fn stt_dir(&self) -> PathBuf {
        self.model_dir.join(self.stt_model.dir_name())
    }

    /// Resolve path for the kokoro model directory
    pub fn kokoro_dir(&self) -> PathBuf {
        self.model_dir.join(self.kokoro_model.model_dir_name())
    }

    /// Resolve the recordings directory (config/env override or data dir default).
    pub fn recordings_dir(&self) -> PathBuf {
        if let Some(dir) = &self.recordings_dir {
            return dir.clone();
        }
        // Sibling of the default models dir: $XDG_DATA_HOME/vox/recordings
        default_model_dir()
            .parent()
            .map(|p| p.join("recordings"))
            .unwrap_or_else(|| PathBuf::from("recordings"))
    }

    /// Resolve path for the VAD model
    pub fn vad_model_path(&self) -> PathBuf {
        self.model_dir.join("silero_vad.onnx")
    }
}

/// Start a file watcher on the config TOML. Returns the watcher handle — caller
/// must keep it alive (drop stops watching). Returns `None` if the watcher
/// cannot be created (e.g. parent dir doesn't exist yet).
pub fn start_config_watcher(shared: SharedConfig) -> Option<notify::RecommendedWatcher> {
    use notify::{EventKind, RecursiveMode, Watcher};

    let config_file = config_path();
    let parent = config_file.parent()?.to_path_buf();
    let file_name = config_file.file_name()?.to_os_string();

    let (tx, rx) = std::sync::mpsc::channel();

    let mut watcher = notify::recommended_watcher(move |res: Result<notify::Event, _>| {
        if let Ok(event) = res {
            match event.kind {
                EventKind::Create(_) | EventKind::Modify(_) => {
                    // Only care about our config file (editors may rename temp files in parent dir)
                    let dominated = event
                        .paths
                        .iter()
                        .any(|p| p.file_name().map(|n| n == file_name).unwrap_or(false));
                    if dominated {
                        let _ = tx.send(());
                    }
                }
                _ => {}
            }
        }
    })
    .ok()?;

    // Watch parent dir (handles atomic renames from editors like vim/emacs)
    watcher.watch(&parent, RecursiveMode::NonRecursive).ok()?;

    // Background thread: debounce events and reload
    std::thread::Builder::new()
        .name("config-watcher".into())
        .spawn(move || {
            loop {
                // Block until first event
                if rx.recv().is_err() {
                    break; // sender dropped (watcher dropped)
                }
                // Debounce: drain for 500ms
                let deadline = std::time::Instant::now() + std::time::Duration::from_millis(500);
                loop {
                    let remaining = deadline.saturating_duration_since(std::time::Instant::now());
                    if remaining.is_zero() {
                        break;
                    }
                    if rx.recv_timeout(remaining).is_err() {
                        break; // timeout or sender dropped
                    }
                }
                // Reload
                if let Err(e) = Config::reload_into(&shared) {
                    tracing::error!("Config hot-reload failed: {e}");
                }
            }
        })
        .ok()?;

    Some(watcher)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stt_model_roundtrips() {
        for m in SttModel::ALL {
            assert_eq!(m.as_str().parse::<SttModel>().unwrap(), m);
            let toml = format!("stt_model = \"{m}\"");
            let c: Config = toml::from_str(&toml).unwrap();
            assert_eq!(c.stt_model, m);
            assert!(
                m.archive_url()
                    .ends_with(&format!("{}.tar.bz2", m.dir_name()))
            );
            assert!(m.required_files().contains(&"tokens.txt"));
        }
        assert!("nope".parse::<SttModel>().is_err());
        assert_eq!(Config::default().stt_model, SttModel::MoonshineBase);
    }

    #[test]
    fn default_config_values() {
        let config = Config::default();
        assert_eq!(config.voice, "af_heart");
        assert!((config.speed - 1.4).abs() < f32::EPSILON);
        assert_eq!(config.kokoro_model, KokoroModel::Int8V11);
        assert_eq!(config.log_level, "info");
    }

    #[test]
    fn moonshine_dir_path() {
        let config = Config::default();
        let dir = config.moonshine_dir();
        assert!(
            dir.to_string_lossy()
                .ends_with("sherpa-onnx-moonshine-base-en-int8"),
            "moonshine_dir should end with sherpa-onnx-moonshine-base-en-int8, got: {}",
            dir.display()
        );
    }

    #[test]
    fn kokoro_dir_path() {
        let config = Config::default();
        let dir = config.kokoro_dir();
        assert!(
            dir.to_string_lossy()
                .ends_with("kokoro-int8-multi-lang-v1_1"),
            "kokoro_dir should end with kokoro-int8-multi-lang-v1_1, got: {}",
            dir.display()
        );
    }

    #[test]
    fn vad_model_path_ends_with_onnx() {
        let config = Config::default();
        let path = config.vad_model_path();
        assert!(
            path.to_string_lossy().ends_with("silero_vad.onnx"),
            "vad_model_path should end with silero_vad.onnx, got: {}",
            path.display()
        );
    }

    #[test]
    fn toml_deserialization_with_partial_fields() {
        let toml_str = r#"
            voice = "am_michael"
            speed = 1.5
        "#;
        let config: Config = toml::from_str(toml_str).unwrap();
        assert_eq!(config.voice, "am_michael");
        assert!((config.speed - 1.5).abs() < f32::EPSILON);
        assert_eq!(config.kokoro_model, KokoroModel::Int8V11);
        assert_eq!(config.log_level, "info");
    }

    #[test]
    fn toml_deserialization_empty_uses_all_defaults() {
        let config: Config = toml::from_str("").unwrap();
        assert_eq!(config.voice, "af_heart");
        assert!((config.speed - 1.4).abs() < f32::EPSILON);
    }

    #[test]
    fn config_speed_tuning() {
        let toml_str = r#"speed = 1.5"#;
        let config: Config = toml::from_str(toml_str).unwrap();
        assert!((config.speed - 1.5).abs() < f32::EPSILON);
    }

    #[test]
    fn config_with_custom_model_dir() {
        let toml_str = r#"model_dir = "/tmp/vox-models""#;
        let config: Config = toml::from_str(toml_str).unwrap();
        assert_eq!(config.model_dir, PathBuf::from("/tmp/vox-models"));
        // Derived paths should use the custom dir
        assert!(config.moonshine_dir().starts_with("/tmp/vox-models"));
        assert!(config.kokoro_dir().starts_with("/tmp/vox-models"));
        assert!(config.vad_model_path().starts_with("/tmp/vox-models"));
    }

    #[test]
    fn toml_kokoro_model_variant_parses() {
        let toml_str = r#"kokoro_model = "fp32-v1_1""#;
        let config: Config = toml::from_str(toml_str).unwrap();
        assert_eq!(config.kokoro_model, KokoroModel::Fp32V11);
        assert!(
            config
                .kokoro_dir()
                .to_string_lossy()
                .ends_with("kokoro-multi-lang-v1_1")
        );
    }

    // --- DspConfig tests ---

    #[test]
    fn dsp_config_defaults() {
        let dsp = DspConfig::default();
        assert!((dsp.hpf_cutoff_hz - 200.0).abs() < f64::EPSILON);
        assert!((dsp.noise_gate_rms - 0.01).abs() < f32::EPSILON);
        assert_eq!(dsp.noise_gate_window, 512);
        assert!((dsp.normalize_threshold - 0.5).abs() < f32::EPSILON);
    }

    #[test]
    fn toml_with_dsp_section() {
        let toml_str = r#"
            [dsp]
            hpf_cutoff_hz = 300.0
            noise_gate_rms = 0.02
        "#;
        let config: Config = toml::from_str(toml_str).unwrap();
        assert!((config.dsp.hpf_cutoff_hz - 300.0).abs() < f64::EPSILON);
        assert!((config.dsp.noise_gate_rms - 0.02).abs() < f32::EPSILON);
        // Unset fields get defaults
        assert_eq!(config.dsp.noise_gate_window, 512);
        assert!((config.dsp.normalize_threshold - 0.5).abs() < f32::EPSILON);
    }

    #[test]
    fn toml_without_dsp_section_uses_defaults() {
        let toml_str = r#"voice = "am_michael""#;
        let config: Config = toml::from_str(toml_str).unwrap();
        assert!((config.dsp.hpf_cutoff_hz - 200.0).abs() < f64::EPSILON);
        assert!((config.dsp.noise_gate_rms - 0.01).abs() < f32::EPSILON);
        assert_eq!(config.dsp.noise_gate_window, 512);
        assert!((config.dsp.normalize_threshold - 0.5).abs() < f32::EPSILON);
    }

    #[test]
    fn get_value_dsp_keys() {
        let config = Config::default();
        assert_eq!(config.get_value("kokoro_model").unwrap(), "int8-v1_1");
        assert_eq!(config.get_value("dsp.hpf_cutoff_hz").unwrap(), "200");
        assert_eq!(config.get_value("dsp.noise_gate_rms").unwrap(), "0.01");
        assert_eq!(config.get_value("dsp.noise_gate_window").unwrap(), "512");
        assert_eq!(config.get_value("dsp.normalize_threshold").unwrap(), "0.5");
    }

    #[test]
    fn get_value_unknown_returns_none() {
        let config = Config::default();
        assert!(config.get_value("dsp.nonexistent").is_none());
        assert!(config.get_value("nonexistent").is_none());
    }

    /// Verify that reload_into swaps config in a SharedConfig.
    #[test]
    fn reload_into_updates_shared_config() {
        let config = Config::default();
        let shared = config.into_shared();

        // Before reload: default voice
        assert_eq!(shared.read().unwrap().voice, "af_heart");

        // reload_into re-reads from disk (or defaults if no file), so the
        // SharedConfig should still have valid data after reload.
        Config::reload_into(&shared).unwrap();
        let reloaded = shared.read().unwrap();
        // Voice should still be valid (either from disk or default)
        assert!(!reloaded.voice.is_empty());
    }

    #[test]
    fn display_all_escapes_tricky_paths_as_valid_toml() {
        let config = Config {
            model_dir: PathBuf::from("/tmp/we\"ird\\models\nline2"),
            recordings_dir: Some(PathBuf::from("/tmp/rec\"ord\\ings\nline2")),
            log_level: "info\"debug".to_string(),
            ..Config::default()
        };
        let rendered = config.display_all();
        let parsed: toml::Value =
            toml::from_str(&rendered).expect("display_all must produce valid TOML");
        assert_eq!(
            parsed["model_dir"].as_str().unwrap(),
            "/tmp/we\"ird\\models\nline2"
        );
        assert_eq!(
            parsed["recordings_dir"].as_str().unwrap(),
            "/tmp/rec\"ord\\ings\nline2"
        );
        assert_eq!(parsed["log_level"].as_str().unwrap(), "info\"debug");
        assert_eq!(parsed["voice"].as_str().unwrap(), "af_heart");
    }
}
