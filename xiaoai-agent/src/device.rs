use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures::StreamExt;
use tokio::io::AsyncWriteExt;
use tokio::process::Command;
use tokio::sync::{mpsc, Mutex};
use tokio::task::JoinHandle;
use tokio::time::{sleep, timeout};
use tracing::{debug, info, warn};
use url::Url;

use crate::config::DeviceConfig;
use crate::shell::run_shell;

const TTS_PIDS_FILE: &str = "/tmp/xiaoai-tts.pids";
const TIP_WAIT_AUDIO: &str = "/data/sound/tip_qingshaodeng.opus";
const CHIME_AUDIO: &str = "/data/sound/hourly_chime.opus";

#[derive(Debug, Default, Clone, Copy)]
pub struct SpeakStreamStats {
    pub sentences: usize,
    pub ttfa_ms: u64,
    pub total_ms: u64,
}

struct PnsSpeakingGuard {
    active: bool,
}

impl PnsSpeakingGuard {
    async fn start() -> Self {
        let _ = run_shell(r#"ubus call pnshelper event_notify '{"src":3,"event":14}' >/dev/null 2>&1 || true"#).await;
        Self { active: true }
    }

    async fn finish(mut self) {
        self.active = false;
        let _ = std::fs::remove_file(TTS_PIDS_FILE);
        let _ = run_shell(r#"ubus call pnshelper event_notify '{"src":3,"event":15}' >/dev/null 2>&1 || true"#).await;
    }
}

impl Drop for PnsSpeakingGuard {
    fn drop(&mut self) {
        if self.active {
            let _ = std::fs::remove_file(TTS_PIDS_FILE);
            tokio::spawn(async {
                let _ = run_shell(
                    r#"ubus call pnshelper event_notify '{"src":3,"event":15}' >/dev/null 2>&1 || true"#,
                )
                .await;
            });
        }
    }
}

#[derive(Clone)]
pub struct Device {
    config: DeviceConfig,
    tts_http: reqwest::Client,
    tts_stream_url: Option<String>,
}

impl Device {
    pub fn new(config: DeviceConfig, asr_base_url: &str) -> Self {
        let tts_http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(3))
            .timeout(Duration::from_secs(60))
            .pool_idle_timeout(Duration::from_secs(90))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());

        let tts_stream_url = if config.tts_command.contains("tts_local.sh") {
            std::env::var("XIAOAI_TTS_URL")
                .ok()
                .filter(|s| !s.trim().is_empty())
                .or_else(|| derive_local_tts_url(asr_base_url))
        } else {
            None
        };

        Self {
            config,
            tts_http,
            tts_stream_url,
        }
    }

    pub async fn speak(&self, text: &str) -> anyhow::Result<()> {
        if text.trim().is_empty() {
            return Ok(());
        }
        self.run_template(&self.config.tts_command, &[("text", text)])
            .await
    }

    pub fn spawn_tip_wait(&self) -> JoinHandle<()> {
        tokio::spawn(async {
            if std::path::Path::new(TIP_WAIT_AUDIO).exists() {
                let cmd = format!("miplayer -f {TIP_WAIT_AUDIO} >/dev/null 2>&1");
                let _ = run_shell(&cmd).await;
            }
        })
    }

    pub async fn play_chime(&self) {
        if std::path::Path::new(CHIME_AUDIO).exists() {
            let cmd = format!("miplayer -f {CHIME_AUDIO} >/dev/null 2>&1");
            let _ = run_shell(&cmd).await;
        }
    }

    pub async fn speak_stream(
        &self,
        mut rx: mpsc::Receiver<String>,
        tip_handle: Arc<Mutex<Option<JoinHandle<()>>>>,
        on_start_speaking: impl FnOnce() + Send,
    ) -> anyhow::Result<SpeakStreamStats> {
        let mut first_sentence = None;
        while let Some(s) = rx.recv().await {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                first_sentence = Some(trimmed.to_string());
                break;
            }
        }
        let Some(first) = first_sentence else {
            return Ok(SpeakStreamStats::default());
        };

        // Wait cleanly for any in-flight "请稍等" tip so it never talks over sentence #1
        if let Some(handle) = tip_handle.lock().await.take() {
            let _ = timeout(Duration::from_millis(1800), handle).await;
        }

        let t_start = Instant::now();
        on_start_speaking();

        let Some(ref stream_url) = self.tts_stream_url else {
            // Fallback to configured tts_command per sentence
            self.speak(&first).await?;
            let mut sentences = 1usize;
            while let Some(s) = rx.recv().await {
                let trimmed = s.trim();
                if !trimmed.is_empty() {
                    self.speak(trimmed).await?;
                    sentences += 1;
                }
            }
            return Ok(SpeakStreamStats {
                sentences,
                ttfa_ms: 0,
                total_ms: t_start.elapsed().as_millis() as u64,
            });
        };

        let guard = PnsSpeakingGuard::start().await;
        let mut child = Command::new("/usr/bin/aplay")
            .args(["-q", "-t", "raw", "-f", "S16_LE", "-r", "24000", "-c", "1", "-D", "default"])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()?;

        if let Some(pid) = child.id() {
            let _ = std::fs::write(TTS_PIDS_FILE, format!("{pid}\n"));
        }

        let mut stdin = child
            .stdin
            .take()
            .ok_or_else(|| anyhow::anyhow!("failed to open aplay stdin"))?;

        let mut sentences = 0usize;
        let mut ttfa_ms: u64 = 0;
        let mut next_sentence = Some(first);
        let pause_silence = vec![0u8; 4800]; // 100ms silence at 24kHz S16_LE mono

        while let Some(sentence) = next_sentence {
            if sentences > 0 {
                let _ = stdin.write_all(&pause_silence).await;
            }
            match self
                .tts_http
                .post(stream_url)
                .header("Content-Type", "text/plain; charset=utf-8")
                .body(sentence.clone())
                .send()
                .await
            {
                Ok(resp) if resp.status().is_success() => {
                    let mut byte_stream = resp.bytes_stream();
                    while let Some(chunk_res) = byte_stream.next().await {
                        match chunk_res {
                            Ok(chunk) if !chunk.is_empty() => {
                                if ttfa_ms == 0 {
                                    ttfa_ms = t_start.elapsed().as_millis() as u64;
                                }
                                if stdin.write_all(&chunk).await.is_err() {
                                    break;
                                }
                            }
                            Ok(_) => {}
                            Err(err) => {
                                warn!("TTS stream chunk error: {err}");
                                break;
                            }
                        }
                    }
                    sentences += 1;
                }
                Ok(resp) => {
                    warn!(status = resp.status().as_u16(), "TTS stream HTTP error");
                }
                Err(err) => {
                    warn!("TTS stream request failed: {err}");
                }
            }

            next_sentence = loop {
                match rx.recv().await {
                    Some(s) => {
                        let trimmed = s.trim();
                        if !trimmed.is_empty() {
                            break Some(trimmed.to_string());
                        }
                    }
                    None => break None,
                }
            };
        }

        drop(stdin);
        let _ = child.wait().await;
        guard.finish().await;

        let total_ms = t_start.elapsed().as_millis() as u64;
        info!(sentences, ttfa_ms, total_ms, "TTS_STREAM done");
        Ok(SpeakStreamStats {
            sentences,
            ttfa_ms,
            total_ms,
        })
    }

    pub async fn play_url(&self, url: &str) -> anyhow::Result<()> {
        self.run_template(&self.config.play_url_command, &[("url", url)])
            .await
    }

    pub async fn stop_audio(&self) -> anyhow::Result<()> {
        self.run_script(&self.config.stop_audio_command).await
    }

    pub async fn pause_audio(&self) -> anyhow::Result<()> {
        self.run_script(&self.config.pause_audio_command).await
    }

    pub async fn resume_audio(&self) -> anyhow::Result<()> {
        self.run_script(&self.config.resume_audio_command).await
    }

    pub async fn duck_audio(&self) -> anyhow::Result<()> {
        self.run_script(&self.config.duck_audio_command).await
    }

    pub async fn unduck_audio(&self) -> anyhow::Result<()> {
        self.run_script(&self.config.unduck_audio_command).await
    }

    pub async fn abort_current_output(&self) {
        if let Err(err) = self.run_script(&self.config.abort_command).await {
            warn!("failed to abort current device output: {err:?}");
        }
    }

    pub async fn show_led(&self, id: u8) {
        if !self.config.led_enabled || id == 0 {
            return;
        }
        if let Err(err) = self
            .run_script(&format!("/bin/show_led {id} >/dev/null 2>&1"))
            .await
        {
            warn!("failed to show LED {id}: {err:?}");
        }
    }

    pub async fn shut_led(&self, id: u8) {
        if !self.config.led_enabled || id == 0 {
            return;
        }
        if let Err(err) = self
            .run_script(&format!("/bin/shut_led {id} >/dev/null 2>&1"))
            .await
        {
            warn!("failed to shut LED {id}: {err:?}");
        }
    }

    pub async fn blink_ready(&self, id: u8, duration: Duration) {
        self.show_led(id).await;
        sleep(duration).await;
        self.shut_led(id).await;
    }

    async fn run_template(&self, template: &str, values: &[(&str, &str)]) -> anyhow::Result<()> {
        let mut script = template.to_string();
        for (key, value) in values {
            let quoted = shell_words::quote(value);
            script = script.replace(&format!("{{{key}}}"), quoted.as_ref());
        }
        self.run_script(&script).await
    }

    async fn run_script(&self, script: &str) -> anyhow::Result<()> {
        let result = run_shell(script)
            .await
            .map_err(|err| anyhow::anyhow!("{err}"))?;
        if result.exit_code != 0 {
            anyhow::bail!(
                "command failed exit={} stderr={}",
                result.exit_code,
                result.stderr.trim()
            );
        }
        debug!(
            "device command ok: {}",
            script.lines().next().unwrap_or(script)
        );
        Ok(())
    }
}

fn derive_local_tts_url(asr_base_url: &str) -> Option<String> {
    let parsed = Url::parse(asr_base_url).ok()?;
    let host = parsed.host_str()?;
    Some(format!(
        "http://{host}:8091/v1/audio/speech/raw?format=pcm"
    ))
}

impl std::fmt::Debug for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Device").finish_non_exhaustive()
    }
}
