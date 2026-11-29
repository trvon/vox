use crate::config::{Config, KokoroModel};
use crate::error::{Result, VoiceError};
use sherpa_onnx::{
    GenerationConfig, OfflineTts, OfflineTtsConfig, OfflineTtsKokoroModelConfig,
    OfflineTtsModelConfig,
};
use std::borrow::Cow;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;

/// Voice name to speaker ID mapping for Kokoro
/// Full list at: https://github.com/k2-fsa/sherpa-onnx/blob/master/scripts/kokoro/voices.txt
const VOICE_MAP: &[(&str, i32)] = &[
    ("af_heart", 0),
    ("af_alloy", 1),
    ("af_aoede", 2),
    ("af_bella", 3),
    ("af_jessica", 4),
    ("af_kore", 5),
    ("af_nicole", 6),
    ("af_nova", 7),
    ("af_river", 8),
    ("af_sarah", 9),
    ("af_sky", 10),
    ("am_adam", 11),
    ("am_echo", 12),
    ("am_eric", 13),
    ("am_liam", 14),
    ("am_michael", 15),
    ("am_onyx", 16),
    ("am_puck", 17),
    ("am_santa", 18),
    ("bf_alice", 19),
    ("bf_emma", 20),
    ("bf_lily", 21),
    ("bm_daniel", 22),
    ("bm_fable", 23),
    ("bm_george", 24),
    ("bm_lewis", 25),
];

/// TTS audio output
#[derive(Debug)]
pub struct TtsAudio {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

pub struct TtsEngine {
    tts: OfflineTts,
    sample_rate: u32,
    kokoro_model: KokoroModel,
    default_voice: String,
    default_speed: f32,
}

/// Normalize Markdown, code blocks, URLs, hex hashes, and technical symbols into
/// clean spoken prose before handing text to Kokoro / espeak-ng.
///
/// Also strips interior NUL bytes because sherpa-onnx builds a `CString`.
pub fn normalize_for_speech(text: &str) -> String {
    let text: Cow<'_, str> = if text.contains('\0') {
        Cow::Owned(text.replace('\0', ""))
    } else {
        Cow::Borrowed(text)
    };
    let mut out = String::with_capacity(text.len());
    let mut in_code_fence = false;
    let mut prev_blank = false;

    for raw_line in text.lines() {
        let trimmed = raw_line.trim();
        if trimmed.starts_with("```") {
            if !in_code_fence {
                in_code_fence = true;
                if !out.is_empty() && !out.ends_with(' ') {
                    out.push(' ');
                }
                out.push_str("Code block.");
            } else {
                in_code_fence = false;
            }
            prev_blank = false;
            continue;
        }
        if in_code_fence {
            continue;
        }
        if trimmed.is_empty() {
            if !prev_blank && !out.is_empty() {
                if !out.ends_with(['.', '!', '?']) {
                    out.push('.');
                }
                out.push_str("\n\n");
                prev_blank = true;
            }
            continue;
        }
        prev_blank = false;

        let cleaned = normalize_line_for_speech(trimmed);
        if cleaned.is_empty() {
            continue;
        }
        if !out.is_empty() && !out.ends_with([' ', '\n']) {
            out.push(' ');
        }
        out.push_str(&cleaned);
    }

    out.trim().to_string()
}

fn normalize_line_for_speech(line: &str) -> String {
    // Strip heading prefixes, blockquotes, and Markdown task checkboxes.
    let mut s = line.trim_start_matches(['#', '>', ' ', '\t']);
    for prefix in [
        "- [x] ", "- [X] ", "- [ ] ", "* [x] ", "* [X] ", "* [ ] ", "- ", "* ",
    ] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest.trim_start();
            break;
        }
    }

    // Replace Markdown links `[label](url)` with `label`.
    let mut unlinked = String::with_capacity(s.len());
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'['
            && let Some(close_bracket) = s[i + 1..].find(']')
        {
            let after_bracket = i + 1 + close_bracket + 1;
            if after_bracket < bytes.len()
                && bytes[after_bracket] == b'('
                && let Some(close_paren) = s[after_bracket + 1..].find(')')
            {
                for ch in s[i + 1..i + 1 + close_bracket].chars() {
                    if ch != '\0' && ch != '`' && ch != '*' {
                        unlinked.push(ch);
                    }
                }
                i = after_bracket + 1 + close_paren + 1;
                continue;
            }
        }
        let ch = s[i..].chars().next().unwrap();
        if ch != '\0' && ch != '`' && ch != '*' {
            unlinked.push(ch);
        }
        i += ch.len_utf8();
    }

    // Replace common technical operators & normalize per-token URLs, hex hashes, snake_case.
    let replaced = unlinked
        .replace("->", " to ")
        .replace("=>", " to ")
        .replace(">=", " at least ")
        .replace("<=", " at most ");

    let mut tokens_out = String::with_capacity(replaced.len());
    for token in replaced.split_whitespace() {
        if !tokens_out.is_empty() {
            tokens_out.push(' ');
        }
        if let Some(rest) = token
            .strip_prefix("https://")
            .or_else(|| token.strip_prefix("http://"))
        {
            let host = rest.split(['/', '?', '#']).next().unwrap_or("");
            if !host.is_empty() {
                tokens_out.push_str("link to ");
                tokens_out.push_str(host);
            } else {
                tokens_out.push_str("link");
            }
        } else if is_hex_hash_token(token) {
            tokens_out.push_str("hash");
        } else if token.contains('_')
            && token.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        {
            tokens_out.push_str(&token.replace('_', " "));
        } else {
            tokens_out.push_str(token);
        }
    }

    tokens_out
}

fn is_hex_hash_token(token: &str) -> bool {
    let trimmed = token.trim_matches(|c: char| !c.is_ascii_alphanumeric());
    if trimmed.len() < 12 {
        return false;
    }
    let mut has_digit = false;
    let mut has_alpha = false;
    for b in trimmed.bytes() {
        if b.is_ascii_digit() {
            has_digit = true;
        } else if (b'a'..=b'f').contains(&b) || (b'A'..=b'F').contains(&b) {
            has_alpha = true;
        } else {
            return false;
        }
    }
    has_digit && has_alpha
}

/// Apply gentle RMS loudness leveling (-16 dBFS target, soft peak limiting) and
/// a 4 ms Hann fade-in/fade-out ramp to eliminate chunk-boundary clicks.
///
/// Non-finite samples (`NaN`/`Inf`) are sanitized to `0.0` before RMS/peak math.
pub fn polish_tts_pcm(samples: &mut [f32], sample_rate: u32) {
    if samples.is_empty() {
        return;
    }

    // 0. Sanitize non-finite samples so NaN/Inf cannot poison RMS or output.
    for s in samples.iter_mut() {
        if !s.is_finite() {
            *s = 0.0;
        }
    }

    // 1. RMS loudness leveling toward -16 dBFS (~0.1585) with bounded gain,
    //    plus soft peak limiting above 0.90 to avoid harsh digital clipping.
    let sum_sq: f64 = samples.iter().map(|&s| (s as f64) * (s as f64)).sum();
    let rms = (sum_sq / samples.len() as f64).sqrt();
    let gain = if rms.is_finite() && rms > 1e-4 {
        (0.1585_f64 / rms).clamp(0.5, 2.5) as f32
    } else {
        1.0
    };
    if gain != 1.0 || samples.iter().any(|s| s.abs() > 0.90) {
        for s in samples.iter_mut() {
            let scaled = *s * gain;
            // Soft peak limiter above 0.90 to avoid harsh digital clipping.
            *s = if scaled.abs() <= 0.90 {
                scaled
            } else {
                scaled.signum() * (0.90 + 0.08 * ((scaled.abs() - 0.90) / 0.10).tanh())
            };
        }
    }

    // 2. 4 ms Hann fade-in / fade-out at chunk boundaries.
    let fade_len = ((sample_rate as usize) * 4 / 1000).min(samples.len() / 4);
    if fade_len >= 2 {
        let denom = (fade_len - 1) as f32;
        let n = samples.len();
        for i in 0..fade_len {
            let phase = std::f32::consts::PI * (i as f32) / denom;
            let w = 0.5 * (1.0 - phase.cos());
            samples[i] *= w;
            samples[n - 1 - i] *= w;
        }
    }
}

/// sherpa-onnx's safe API builds a `CString` from the text and panics on an
/// interior NUL, so normalize and strip NULs before handing text over.
fn sanitize_text(text: &str) -> Cow<'_, str> {
    Cow::Owned(normalize_for_speech(text))
}

fn generation_config(sid: i32, speed: f32) -> GenerationConfig {
    GenerationConfig {
        sid,
        speed,
        // 1.0 = keep model pauses as-is (matches the pre-2.0 `silence_scale: 1.0`).
        silence_scale: 1.0,
        ..Default::default()
    }
}

/// Forward one synthesized chunk to the consumer.
/// Returns `true` to continue synthesis, `false` to stop (receiver dropped).
/// (sherpa-onnx maps this to the C convention 1 = continue, 0 = stop.)
pub(crate) fn forward_chunk(tx: &Sender<Vec<f32>>, samples: &[f32], sample_rate: u32) -> bool {
    if samples.is_empty() {
        return true; // continue, just skip empty chunk
    }
    let mut polished = samples.to_vec();
    polish_tts_pcm(&mut polished, sample_rate);
    tx.send(polished).is_ok()
}

type NoCallback = fn(&[f32], f32) -> bool;

impl TtsEngine {
    pub fn new(config: &Config) -> Result<Self> {
        let kokoro_dir = config.kokoro_dir();
        let path = |name: &str| kokoro_dir.join(name).to_string_lossy().into_owned();

        let lexicon_parts: Vec<String> = ["lexicon-us-en.txt", "lexicon-zh.txt"]
            .into_iter()
            .filter(|name| kokoro_dir.join(name).exists())
            .map(path)
            .collect();

        // espeak-ng-data is the out-of-lexicon G2P fallback (numbers, names, rare
        // words). sherpa-onnx 2.x removed espeak-ng and silently *skips* OOV words,
        // which is why vox pins sherpa-onnx 1.13.x — see Cargo.toml.
        let espeak_dir = kokoro_dir.join("espeak-ng-data");
        if !espeak_dir.is_dir() {
            return Err(VoiceError::Tts(format!(
                "Kokoro espeak-ng-data not found at {} (re-run `vox download-models`)",
                espeak_dir.display()
            )));
        }

        let model_path = kokoro_dir.join(config.kokoro_model.model_file_name());
        if !model_path.exists() {
            return Err(VoiceError::Tts(format!(
                "Kokoro model not found at {}",
                model_path.display()
            )));
        }

        let dict_dir = kokoro_dir.join("dict");

        // Determine thread count: config > env > default
        let num_threads = config
            .tts_num_threads
            .or_else(|| {
                std::env::var("VOX_TTS_THREADS")
                    .ok()
                    .and_then(|s| s.parse().ok())
            })
            .unwrap_or(2); // Default 2 for better latency on most modern CPUs

        let tts_config = OfflineTtsConfig {
            model: OfflineTtsModelConfig {
                kokoro: OfflineTtsKokoroModelConfig {
                    model: Some(model_path.to_string_lossy().into_owned()),
                    voices: Some(path("voices.bin")),
                    tokens: Some(path("tokens.txt")),
                    data_dir: Some(espeak_dir.to_string_lossy().into_owned()),
                    length_scale: 1.0,
                    dict_dir: dict_dir
                        .exists()
                        .then(|| dict_dir.to_string_lossy().into_owned()),
                    lexicon: (!lexicon_parts.is_empty()).then(|| lexicon_parts.join(",")),
                    lang: None,
                },
                num_threads,
                debug: false,
                provider: Some("cpu".to_string()),
                ..Default::default()
            },
            rule_fsts: None,
            max_num_sentences: 2,
            rule_fars: None,
            silence_scale: 1.0,
        };

        let tts = OfflineTts::create(&tts_config)
            .ok_or_else(|| VoiceError::Tts("Failed to create TTS engine".to_string()))?;

        let sample_rate = tts.sample_rate() as u32;

        // Warm up with the actual voice/speed we'll use (batch + streaming path)
        // so the ONNX Runtime session is hot for the first real request.
        let gen_config = generation_config(
            resolve_voice_id(&config.voice)?,
            validate_speed(config.speed)?,
        );
        let _ = tts.generate_with_config::<NoCallback>("hi", &gen_config, None);
        let (tx, _rx) = std::sync::mpsc::channel::<Vec<f32>>();
        let _ = tts.generate_with_config(
            "hi",
            &gen_config,
            Some(move |samples: &[f32], _progress: f32| forward_chunk(&tx, samples, sample_rate)),
        );

        tracing::debug!(
            sample_rate,
            num_threads,
            default_voice = %config.voice,
            default_speed = config.speed,
            "TTS engine initialized"
        );

        Ok(Self {
            tts,
            sample_rate,
            kokoro_model: config.kokoro_model,
            default_voice: config.voice.clone(),
            default_speed: config.speed,
        })
    }

    /// Get the native sample rate of the TTS engine.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub fn kokoro_model(&self) -> KokoroModel {
        self.kokoro_model
    }

    /// Synthesize text to audio samples (batch — waits for full synthesis).
    pub fn synthesize(
        &mut self,
        text: &str,
        voice: Option<&str>,
        speed: Option<f32>,
    ) -> Result<TtsAudio> {
        let voice_name = voice.unwrap_or(&self.default_voice);
        let speed = validate_speed(speed.unwrap_or(self.default_speed))?;
        let sid = resolve_voice_id(voice_name)?;

        tracing::debug!(
            voice = voice_name,
            sid,
            speed,
            text_len = text.len(),
            "Synthesizing speech"
        );

        let text = sanitize_text(text);
        let audio = self
            .tts
            .generate_with_config::<NoCallback>(&text, &generation_config(sid, speed), None)
            .ok_or_else(|| VoiceError::Tts("Synthesis returned null".to_string()))?;

        let samples = audio.samples();
        if samples.is_empty() {
            return Err(VoiceError::Tts("No audio samples generated".to_string()));
        }

        let mut pcm = samples.to_vec();
        let sr = audio.sample_rate() as u32;
        polish_tts_pcm(&mut pcm, sr);

        Ok(TtsAudio {
            samples: pcm,
            sample_rate: sr,
        })
    }

    /// Synthesize text with streaming callback — audio chunks are sent through `tx`
    /// as they are generated by the C library. Returns the sample rate.
    ///
    /// sherpa-onnx splits the text into sentence-sized chunks internally and fires
    /// the callback once per chunk; synthesis stops early if the receiver is dropped.
    ///
    /// The callback runs on the same thread as the C synthesis call, so this method
    /// must be called from a blocking context (e.g. `spawn_blocking`).
    pub fn synthesize_streaming(
        &mut self,
        text: &str,
        sid: i32,
        speed: f32,
        tx: Sender<Vec<f32>>,
    ) -> Result<u32> {
        tracing::debug!(sid, speed, text_len = text.len(), "Streaming synthesis");
        self.stream_one(text, sid, speed, tx);
        Ok(self.sample_rate)
    }

    /// Run one streaming generation. Returns `false` if the receiver hung up
    /// (synthesis was stopped early).
    fn stream_one(&self, text: &str, sid: i32, speed: f32, tx: Sender<Vec<f32>>) -> bool {
        let text = sanitize_text(text);
        let alive = Arc::new(AtomicBool::new(true));
        let alive_cb = Arc::clone(&alive);
        // The returned full-utterance buffer is dropped immediately; chunks were
        // already delivered through `tx`. The closure (and `tx`) is dropped when
        // generation returns, which signals end-of-stream to the receiver.
        let sample_rate = self.sample_rate;
        let _ = self.tts.generate_with_config(
            &text,
            &generation_config(sid, speed),
            Some(move |samples: &[f32], _progress: f32| {
                let ok = forward_chunk(&tx, samples, sample_rate);
                if !ok {
                    alive_cb.store(false, Ordering::Relaxed);
                }
                ok
            }),
        );
        alive.load(Ordering::Relaxed)
    }

    /// Synthesize sentences sequentially with streaming.
    /// Streams first sentence immediately, then subsequent sentences.
    /// Reduces time-to-first-audio for long prompts.
    pub fn synthesize_sentences_streaming(
        &mut self,
        text: &str,
        sid: i32,
        speed: f32,
        tx: Sender<Vec<f32>>,
    ) -> Result<u32> {
        let sentences = split_sentences(text);

        if sentences.len() <= 1 {
            // Fast path: single sentence or empty
            return self.synthesize_streaming(text, sid, speed, tx);
        }

        tracing::debug!(
            sentence_count = sentences.len(),
            total_chars = text.len(),
            "Multi-sentence streaming synthesis"
        );

        // 150 ms of silence between sentences (natural prosody)
        let silence_samples = (self.sample_rate as f32 * 0.15) as usize;

        for (i, sentence) in sentences.iter().enumerate() {
            if i == 0 {
                tracing::debug!("Streaming first sentence immediately");
            }

            if !self.stream_one(sentence, sid, speed, tx.clone()) {
                break; // receiver dropped — skip remaining sentences
            }

            if i < sentences.len() - 1 && tx.send(vec![0.0f32; silence_samples]).is_err() {
                break;
            }
        }

        drop(tx);
        Ok(self.sample_rate)
    }
}

pub const MAX_TTS_SPEED: f32 = 4.0;

pub fn validate_speed(speed: f32) -> Result<f32> {
    if speed.is_finite() && speed > 0.0 && speed <= MAX_TTS_SPEED {
        Ok(speed)
    } else {
        Err(VoiceError::Config(format!(
            "invalid speed {speed}: expected a finite number in (0.0, {MAX_TTS_SPEED}]"
        )))
    }
}

pub fn resolve_voice_id(name: &str) -> Result<i32> {
    if let Some((_, id)) = VOICE_MAP.iter().find(|(voice_name, _)| *voice_name == name) {
        return Ok(*id);
    }

    let min_id = VOICE_MAP.iter().map(|(_, id)| *id).min().unwrap_or(0);
    let max_id = VOICE_MAP.iter().map(|(_, id)| *id).max().unwrap_or(0);
    if let Ok(id) = name.parse::<i32>()
        && (min_id..=max_id).contains(&id)
    {
        return Ok(id);
    }

    let valid_names = VOICE_MAP
        .iter()
        .map(|(voice_name, _)| *voice_name)
        .collect::<Vec<_>>()
        .join(", ");
    Err(VoiceError::Config(format!(
        "invalid voice '{name}': expected a known name ({valid_names}) or speaker id {min_id}..={max_id}"
    )))
}

/// Split text into sentences on sentence-ending punctuation followed by whitespace.
/// Returns the original text as a single-element slice if no split points are found.
pub fn split_sentences(text: &str) -> Vec<&str> {
    let mut sentences = Vec::new();
    let mut start = 0;
    let bytes = text.as_bytes();

    for (i, &b) in bytes.iter().enumerate() {
        if (b == b'.' || b == b'!' || b == b'?')
            && i + 1 < bytes.len()
            && bytes[i + 1].is_ascii_whitespace()
        {
            let sentence = text[start..=i].trim();
            if !sentence.is_empty() {
                sentences.push(sentence);
            }
            start = i + 1;
        }
    }

    // Remaining tail
    let tail = text[start..].trim();
    if !tail.is_empty() {
        sentences.push(tail);
    }

    if sentences.is_empty() {
        sentences.push(text);
    }

    sentences
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn all_named_voices_resolve_correctly() {
        for &(name, expected_id) in VOICE_MAP {
            assert_eq!(
                resolve_voice_id(name).unwrap(),
                expected_id,
                "Voice '{name}' should resolve to {expected_id}"
            );
        }
    }

    #[test]
    fn voice_map_has_26_entries() {
        assert_eq!(VOICE_MAP.len(), 26);
    }

    #[test]
    fn valid_numeric_voice_ids_resolve() {
        assert_eq!(resolve_voice_id("5").unwrap(), 5);
        assert_eq!(resolve_voice_id("25").unwrap(), 25);
        assert_eq!(resolve_voice_id("0").unwrap(), 0);
    }

    #[test]
    fn unknown_voice_is_rejected_and_named() {
        let error = resolve_voice_id("nonexistent_voice")
            .unwrap_err()
            .to_string();
        assert!(error.contains("nonexistent_voice"));
        assert!(error.contains("af_heart"));
    }

    #[test]
    fn out_of_range_numeric_voice_ids_are_rejected() {
        for voice in ["-5", "26", "999"] {
            let error = resolve_voice_id(voice).unwrap_err().to_string();
            assert!(error.contains(voice));
            assert!(error.contains("0..=25"));
        }
    }

    #[test]
    fn voice_map_has_no_duplicate_ids() {
        let ids: Vec<i32> = VOICE_MAP.iter().map(|(_, id)| *id).collect();
        let unique: HashSet<i32> = ids.iter().copied().collect();
        assert_eq!(ids.len(), unique.len(), "VOICE_MAP contains duplicate IDs");
    }

    #[test]
    fn voice_map_has_no_duplicate_names() {
        let names: Vec<&str> = VOICE_MAP.iter().map(|(n, _)| *n).collect();
        let unique: HashSet<&str> = names.iter().copied().collect();
        assert_eq!(
            names.len(),
            unique.len(),
            "VOICE_MAP contains duplicate names"
        );
    }

    #[test]
    fn voice_ids_are_sequential_0_to_25() {
        for (i, &(_, id)) in VOICE_MAP.iter().enumerate() {
            assert_eq!(
                id, i as i32,
                "Voice at index {i} has non-sequential ID {id}"
            );
        }
    }

    #[test]
    fn split_sentences_single() {
        let result = split_sentences("Hello world");
        assert_eq!(result, vec!["Hello world"]);
    }

    #[test]
    fn split_sentences_two() {
        let result = split_sentences("Hello world. How are you?");
        assert_eq!(result, vec!["Hello world.", "How are you?"]);
    }

    #[test]
    fn split_sentences_three() {
        let result = split_sentences("First. Second! Third? Tail");
        assert_eq!(result, vec!["First.", "Second!", "Third?", "Tail"]);
    }

    #[test]
    fn split_sentences_trailing_period_no_space() {
        let result = split_sentences("Hello world.");
        assert_eq!(result, vec!["Hello world."]);
    }

    #[test]
    fn split_sentences_empty() {
        let result = split_sentences("");
        assert_eq!(result, vec![""]);
    }

    #[test]
    fn split_sentences_abbreviation_no_split() {
        // "Dr.Smith" has no space after period, should not split
        let result = split_sentences("Dr.Smith is here");
        assert_eq!(result, vec!["Dr.Smith is here"]);
    }

    #[test]
    fn forward_chunk_sends_chunks() {
        let (tx, rx) = std::sync::mpsc::channel();
        let samples: Vec<f32> = vec![0.1, 0.2, 0.3, 0.4];
        assert!(forward_chunk(&tx, &samples, 24_000));
        let received: Vec<f32> = rx.recv().unwrap();
        assert_eq!(received.len(), samples.len());
    }

    #[test]
    fn forward_chunk_stops_when_receiver_dropped() {
        let (tx, rx) = std::sync::mpsc::channel::<Vec<f32>>();
        drop(rx);
        assert!(!forward_chunk(&tx, &[0.1], 24_000)); // should signal stop
    }

    #[test]
    fn forward_chunk_skips_empty() {
        let (tx, rx) = std::sync::mpsc::channel::<Vec<f32>>();
        assert!(forward_chunk(&tx, &[], 24_000)); // continue, just skip
        drop(tx);
        assert!(rx.recv().is_err(), "empty chunk must not be forwarded");
    }

    #[test]
    fn sanitize_text_strips_nul() {
        assert_eq!(sanitize_text("a\0b"), "ab");
        assert_eq!(sanitize_text("plain"), "plain");
        assert_eq!(sanitize_text("[a\0b](https://example.com)"), "ab");
    }

    #[test]
    fn polish_tts_pcm_sanitizes_nan_and_inf() {
        let mut pcm = vec![
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.2,
            -0.2,
            0.2,
            -0.2,
            0.2,
        ];
        polish_tts_pcm(&mut pcm, 24_000);
        assert!(pcm.iter().all(|s| s.is_finite() && s.abs() <= 0.98 + 1e-5));
        assert!(pcm[0].abs() < 1e-6);
        assert!(pcm[pcm.len() - 1].abs() < 1e-6);
    }

    #[test]
    fn validate_speed_accepts_valid_and_rejects_invalid() {
        assert_eq!(validate_speed(0.5).unwrap(), 0.5);
        assert_eq!(validate_speed(1.0).unwrap(), 1.0);
        assert_eq!(validate_speed(4.0).unwrap(), 4.0);
        for bad in [0.0, -1.0, 4.01, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(
                validate_speed(bad).is_err(),
                "speed {bad} should be rejected"
            );
        }
    }

    #[test]
    fn normalize_for_speech_cleans_markdown_code_urls_and_hashes() {
        let md = "# Sprint Notes\n\n\
            - [x] Ship `simeon_v1_384` -> 16ms on [YAMS](https://yamsmemory.ai)\n\
            Commit 5d084475f9a01b2c3d4e\n\
            ```rust\nfn hidden() {}\n```\n\
            See https://github.com/trvon/yams";
        let spoken = normalize_for_speech(md);
        assert!(!spoken.contains("```"));
        assert!(!spoken.contains("fn hidden"));
        assert!(spoken.contains("Code block."));
        assert!(spoken.contains("simeon v1 384"));
        assert!(spoken.contains("YAMS"));
        assert!(spoken.contains("link to github.com"));
        assert!(spoken.contains("hash"));
        assert!(!spoken.contains("5d084475f9a01b2c3d4e"));
    }

    #[test]
    fn polish_tts_pcm_applies_hann_fade_and_bounds_peaks() {
        let mut pcm: Vec<f32> = vec![0.05; 1024];
        polish_tts_pcm(&mut pcm, 24_000);
        // Edge samples faded to 0 to eliminate boundary clicks
        assert!(pcm[0].abs() < 1e-6);
        assert!(pcm[pcm.len() - 1].abs() < 1e-6);
        // Interior leveled upward toward target RMS without clipping
        assert!(pcm[512] > 0.08 && pcm[512] <= 0.98);
    }

    #[test]
    fn generation_config_keeps_silence() {
        let g = generation_config(3, 1.25);
        assert_eq!(g.sid, 3);
        assert!((g.speed - 1.25).abs() < f32::EPSILON);
        assert!((g.silence_scale - 1.0).abs() < f32::EPSILON);
    }
}
