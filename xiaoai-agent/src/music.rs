use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Context;
use rand::RngCore;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::Mutex;
use tokio::time::MissedTickBehavior;
use tracing::{info, warn};
use url::Url;

use crate::config::{require_music_enabled, timeout_duration, AppConfig};
use crate::device::Device;
use crate::shell::run_shell;

/// How often the auto-advance watcher probes the player process.
const AUTO_ADVANCE_POLL: Duration = Duration::from_secs(1);
/// A freshly started player needs a moment before its process can be probed.
const AUTO_ADVANCE_GRACE: Duration = Duration::from_secs(3);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Song {
    pub id: String,
    pub name: String,
    pub artists: Vec<String>,
    pub album: String,
    pub duration_ms: Option<u64>,
    pub fee: Option<Value>,
}

#[derive(Debug, Clone, Serialize)]
struct QueueItem {
    song: Song,
    url: String,
}

#[derive(Debug, Default)]
struct MusicState {
    current: Option<QueueItem>,
    queue: Vec<QueueItem>,
    history: Vec<QueueItem>,
    paused: bool,
    interruption: Option<InterruptionAction>,
    /// When the current track was handed to the player; `None` when idle.
    started_at: Option<Instant>,
    /// Bumped on every playback change so the auto-advance watcher never acts
    /// on a state it did not observe.
    generation: u64,
    /// A wake-word conversation is in progress (from wake until the session
    /// ends). Music started meanwhile waits for the spoken reply.
    in_turn: bool,
    /// `current` should start playing once the conversation ends.
    pending_start: bool,
    /// A playback command asked to close the conversation after the reply so
    /// the music can start instead of waiting in the follow-up window.
    end_requested: bool,
}

impl MusicState {
    fn mark_started(&mut self) {
        self.started_at = Some(Instant::now());
        self.generation = self.generation.wrapping_add(1);
    }

    fn mark_idle(&mut self) {
        self.started_at = None;
        self.generation = self.generation.wrapping_add(1);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InterruptionAction {
    Pause,
    Duck,
    None,
}

pub struct MusicService {
    config: Arc<AppConfig>,
    device: Device,
    client: Client,
    state: Mutex<MusicState>,
    netease_cookie: Mutex<Option<String>>,
}

impl MusicService {
    pub fn new(config: Arc<AppConfig>, device: Device) -> anyhow::Result<Self> {
        Ok(Self {
            config,
            device,
            client: Client::new(),
            state: Mutex::new(MusicState::default()),
            netease_cookie: Mutex::new(None),
        })
    }

    pub async fn search(&self, query: &str, limit: usize) -> Value {
        match self.search_inner(query.trim(), limit.clamp(1, 20)).await {
            Ok(songs) => json!(songs),
            Err(err) => json!({"error": err.to_string()}),
        }
    }

    pub async fn request_login_code(&self) -> Value {
        match self
            .netease_request("/captcha/sent", &[("phone", self.netease_phone())])
            .await
        {
            Ok(data) => data,
            Err(err) => json!({"error": err.to_string()}),
        }
    }

    pub async fn submit_login_code(&self, code: &str) -> Value {
        let phone = self.netease_phone();
        let verified = self
            .netease_request(
                "/captcha/verify",
                &[("phone", phone.clone()), ("captcha", code.to_string())],
            )
            .await;
        if let Err(err) = verified {
            return json!({"error": err.to_string(), "verified": false});
        }
        let data = self
            .netease_request(
                "/login/cellphone",
                &[("phone", phone), ("captcha", code.to_string())],
            )
            .await;
        match data {
            Ok(data) => {
                self.remember_cookie_from_response(&data).await;
                data
            }
            Err(err) => json!({"error": err.to_string(), "verified": true}),
        }
    }

    pub async fn play_query(&self, query: &str, song_id: &str) -> Value {
        match self.resolve_one(query, song_id).await {
            Ok(item) => {
                {
                    let mut state = self.state.lock().await;
                    state.current = Some(item.clone());
                    state.queue.clear();
                    state.history.clear();
                    state.paused = false;
                    state.mark_started();
                }
                match self.start_current(&item.url).await {
                    Ok(deferred) => json!({
                        "playing": true,
                        "starts_after_reply": deferred,
                        "song": item.song,
                        "queue_size": 0,
                    }),
                    Err(err) => json!({"error": err.to_string(), "song": item.song}),
                }
            }
            Err(err) => json!({"error": err.to_string()}),
        }
    }

    pub async fn add_to_queue(&self, queries: &str, song_ids: &str) -> Value {
        let mut added = Vec::new();
        for id in split_many(song_ids) {
            if let Ok(item) = self.resolve_one("", &id).await {
                added.push(item);
            }
        }
        for query in split_many(queries) {
            if let Ok(item) = self.resolve_one(&query, "").await {
                added.push(item);
            }
        }
        if added.is_empty() {
            return json!({"error": "no playable songs resolved"});
        }
        let start_now;
        {
            let mut state = self.state.lock().await;
            start_now = state.current.is_none();
            state.queue.extend(added.clone());
        }
        if start_now {
            if let Err(err) = self.play_next_from_queue().await {
                return json!({"error": err.to_string()});
            }
        }
        json!({"added": added.iter().map(|item| &item.song).collect::<Vec<_>>()})
    }

    pub async fn add_random(&self, count: usize) -> Value {
        match self.random_queue_items(count).await {
            Ok(items) => {
                let mut state = self.state.lock().await;
                let start_now = state.current.is_none();
                state.queue.extend(items.clone());
                drop(state);
                if start_now {
                    if let Err(err) = self.play_next_from_queue().await {
                        return json!({"error": err.to_string()});
                    }
                }
                json!({"added": items.iter().map(|item| &item.song).collect::<Vec<_>>()})
            }
            Err(err) => json!({"error": err.to_string()}),
        }
    }

    pub async fn play_random(&self, count: usize) -> Value {
        match self.random_queue_items(count).await {
            Ok(items) => {
                {
                    let mut state = self.state.lock().await;
                    state.current = None;
                    state.history.clear();
                    state.queue = items;
                    state.paused = false;
                }

                match self.play_next_from_queue().await {
                    Ok(item) => {
                        let state = self.state.lock().await;
                        json!({
                            "playing": true,
                            "song": item.song,
                            "queue_size": state.queue.len(),
                        })
                    }
                    Err(err) => json!({"error": err.to_string()}),
                }
            }
            Err(err) => json!({"error": err.to_string()}),
        }
    }

    pub async fn next(&self) -> Value {
        match self.play_next_from_queue().await {
            Ok(item) => json!({"playing": true, "song": item.song}),
            Err(err) => json!({"error": err.to_string()}),
        }
    }

    pub async fn previous(&self) -> Value {
        match self.play_previous_from_history().await {
            Ok(item) => json!({"playing": true, "song": item.song}),
            Err(err) => json!({"error": err.to_string()}),
        }
    }

    pub async fn pause(&self) -> Value {
        if !self.has_current().await {
            return json!({"paused": false, "error": "no current song"});
        }
        // An explicit pause wins over the wake-word interruption. Without
        // clearing it, restore_after_interruption() would resume playback as
        // soon as the conversation ends.
        let interruption = {
            let mut state = self.state.lock().await;
            state.pending_start = false;
            state.end_requested = state.in_turn;
            state.interruption.take()
        };
        if interruption == Some(InterruptionAction::Pause) {
            // The wake word already paused the player. Signalling again would
            // also freeze the "请稍等" tip that is playing through miplayer
            // while this tool runs, and it would replay on the next resume.
            self.state.lock().await.paused = true;
            return json!({"paused": true});
        }
        if interruption == Some(InterruptionAction::Duck) {
            if let Err(err) = self.device.unduck_audio().await {
                warn!("failed to restore music volume before pausing: {err:?}");
            }
        }
        let paused = self.device.pause_audio().await;
        match paused {
            Ok(()) => {
                self.state.lock().await.paused = true;
                json!({"paused": true})
            }
            Err(err) => json!({"paused": false, "error": err.to_string()}),
        }
    }

    pub async fn resume(&self) -> Value {
        let (current, interruption, in_turn) = {
            let mut state = self.state.lock().await;
            (
                state.current.clone(),
                state.interruption.take(),
                state.in_turn,
            )
        };
        let Some(current) = current else {
            return json!({"playing": false, "error": "no current song"});
        };
        if interruption == Some(InterruptionAction::Duck) {
            if let Err(err) = self.device.unduck_audio().await {
                warn!("failed to restore music volume before resuming: {err:?}");
            }
        }
        // The paused player may be gone (killed by another audio command, or
        // stopped by the system); restart the current track in that case
        // instead of reporting success over silence.
        let restarted = !self.player_alive().await;
        if in_turn {
            // Resume once the reply has been spoken: a live (stopped) player is
            // continued by restore_after_interruption(), a dead one restarted.
            let mut state = self.state.lock().await;
            state.paused = false;
            state.end_requested = true;
            if restarted {
                state.pending_start = true;
                state.started_at = None;
            } else {
                state.interruption = Some(InterruptionAction::Pause);
            }
            return json!({
                "playing": true,
                "starts_after_reply": true,
                "restarted_from_beginning": restarted,
            });
        }
        let resumed = if restarted {
            self.device.play_url(&current.url).await
        } else {
            self.device.resume_audio().await
        };
        match resumed {
            Ok(()) => {
                let mut state = self.state.lock().await;
                state.paused = false;
                if restarted {
                    state.mark_started();
                }
                json!({"playing": true, "restarted_from_beginning": restarted})
            }
            Err(err) => json!({"playing": false, "error": err.to_string()}),
        }
    }

    pub async fn stop(&self) -> Value {
        {
            let mut state = self.state.lock().await;
            state.pending_start = false;
            state.end_requested = state.in_turn;
        }
        // Continue a wake-paused player first so the kill below takes effect.
        self.release_interruption().await;
        let stopped = self.device.stop_audio().await;
        let mut state = self.state.lock().await;
        state.current = None;
        state.queue.clear();
        state.history.clear();
        state.paused = false;
        state.interruption = None;
        state.mark_idle();
        match stopped {
            Ok(()) => json!({"stopped": true}),
            Err(err) => json!({"stopped": false, "error": err.to_string()}),
        }
    }

    pub async fn interrupt_for_wake(&self) -> bool {
        let mode = self.interruption_mode();
        {
            let mut state = self.state.lock().await;
            state.in_turn = true;
            state.end_requested = false;
            if state.interruption.is_some() {
                return true;
            }
            if state.current.is_none() || state.paused {
                return false;
            }
        }

        match mode {
            InterruptionAction::Pause => {
                if let Err(err) = self.device.pause_audio().await {
                    warn!("failed to pause music for wake interruption: {err:?}");
                    return false;
                }
            }
            InterruptionAction::Duck => {
                if let Err(err) = self.device.duck_audio().await {
                    warn!("failed to duck music for wake interruption: {err:?}");
                    return false;
                }
            }
            InterruptionAction::None => {}
        }

        let mut state = self.state.lock().await;
        if state.current.is_none() {
            return false;
        }
        if mode == InterruptionAction::Pause {
            state.paused = true;
        }
        state.interruption = Some(mode);
        true
    }

    /// Called when the conversation ends: starts music that was requested
    /// during it, then undoes the wake-word interruption.
    pub async fn restore_after_interruption(&self) {
        let pending_url = {
            let mut state = self.state.lock().await;
            state.in_turn = false;
            state.end_requested = false;
            if std::mem::take(&mut state.pending_start) {
                state.current.as_ref().map(|item| item.url.clone())
            } else {
                None
            }
        };
        if let Some(url) = pending_url {
            // play_url_command replaces any player paused by the wake word; the
            // release below continues it so the pending kill completes.
            match self.device.play_url(&url).await {
                Ok(()) => {
                    let mut state = self.state.lock().await;
                    state.paused = false;
                    state.mark_started();
                    info!("music started after the reply");
                }
                Err(err) => warn!("failed to start music after the reply: {err:?}"),
            }
        }
        self.release_interruption().await;
    }

    /// Whether a playback command asked to end the conversation after the
    /// current reply. Clears the request.
    pub async fn take_end_request(&self) -> bool {
        std::mem::take(&mut self.state.lock().await.end_requested)
    }

    async fn release_interruption(&self) {
        let action = {
            let mut state = self.state.lock().await;
            state.interruption.take()
        };
        match action {
            Some(InterruptionAction::Pause) => {
                if let Err(err) = self.device.resume_audio().await {
                    warn!("failed to resume music after wake interruption: {err:?}");
                    return;
                }
                let mut state = self.state.lock().await;
                if state.current.is_some() {
                    state.paused = false;
                }
            }
            Some(InterruptionAction::Duck) => {
                if let Err(err) = self.device.unduck_audio().await {
                    warn!("failed to restore music volume after wake interruption: {err:?}");
                }
            }
            Some(InterruptionAction::None) | None => {}
        }
    }

    pub async fn status(&self) -> Value {
        let state = self.state.lock().await;
        json!({
            "playing": state.current.is_some(),
            "paused": state.paused,
            "interrupted": state.interruption.is_some(),
            "current": state.current.as_ref().map(|item| &item.song),
            "queue_size": state.queue.len(),
            "queue": state.queue.iter().take(10).map(|item| &item.song).collect::<Vec<_>>(),
        })
    }

    async fn resolve_one(&self, query: &str, song_id: &str) -> anyhow::Result<QueueItem> {
        let song = if !song_id.trim().is_empty() {
            self.song_detail(song_id.trim()).await?
        } else {
            self.search_inner(query, 1)
                .await?
                .into_iter()
                .next()
                .context("no songs found")?
        };
        let url = self.song_url(&song.id).await?;
        Ok(QueueItem { song, url })
    }

    async fn search_inner(&self, query: &str, limit: usize) -> anyhow::Result<Vec<Song>> {
        require_music_enabled(&self.config)?;
        match self.config.music.provider.as_str() {
            "netease" => self.search_netease(query, limit).await,
            "navidrome" => self.search_navidrome(query, limit).await,
            other => anyhow::bail!("Unsupported music provider: {other}"),
        }
    }

    async fn random_songs(&self, limit: usize) -> anyhow::Result<Vec<Song>> {
        require_music_enabled(&self.config)?;
        match self.config.music.provider.as_str() {
            "navidrome" => {
                let data = self
                    .navidrome_request("/rest/getRandomSongs.view", &[("size", limit.to_string())])
                    .await?;
                let songs = data
                    .get("randomSongs")
                    .and_then(|value| value.get("song"))
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                Ok(songs.iter().map(parse_navidrome_song).collect())
            }
            _ => self.search_netease("", limit).await,
        }
    }

    async fn random_queue_items(&self, count: usize) -> anyhow::Result<Vec<QueueItem>> {
        let songs = self.random_songs(count.clamp(1, 100)).await?;
        let mut items = Vec::new();
        for song in songs {
            if let Ok(url) = self.song_url(&song.id).await {
                items.push(QueueItem { song, url });
            }
        }
        if items.is_empty() {
            anyhow::bail!("no playable random songs resolved");
        }
        Ok(items)
    }

    async fn song_detail(&self, song_id: &str) -> anyhow::Result<Song> {
        match self.config.music.provider.as_str() {
            "navidrome" => {
                let data = self
                    .navidrome_request("/rest/getSong.view", &[("id", song_id.to_string())])
                    .await?;
                let item = data.get("song").context("song detail not found")?;
                Ok(parse_navidrome_song(item))
            }
            _ => Ok(Song {
                id: song_id.to_string(),
                name: song_id.to_string(),
                artists: vec![],
                album: String::new(),
                duration_ms: None,
                fee: None,
            }),
        }
    }

    async fn song_url(&self, song_id: &str) -> anyhow::Result<String> {
        match self.config.music.provider.as_str() {
            "navidrome" => self.navidrome_stream_url(song_id),
            _ => {
                let data = self
                    .netease_request(
                        "/song/url/v1",
                        &[
                            ("id", song_id.to_string()),
                            ("level", self.config.music.netease.default_level.clone()),
                        ],
                    )
                    .await?;
                data.get("data")
                    .and_then(Value::as_array)
                    .and_then(|items| items.first())
                    .and_then(|item| item.get("url"))
                    .and_then(Value::as_str)
                    .map(ToString::to_string)
                    .context("song has no playable url")
            }
        }
    }

    async fn play_next_from_queue(&self) -> anyhow::Result<QueueItem> {
        let item = {
            let mut state = self.state.lock().await;
            let item = state.queue.first().cloned().context("queue is empty")?;
            state.queue.remove(0);
            if let Some(current) = state.current.take() {
                state.history.push(current);
            }
            state.current = Some(item.clone());
            state.paused = false;
            state.mark_started();
            item
        };
        self.start_current(&item.url).await?;
        Ok(item)
    }

    async fn has_current(&self) -> bool {
        self.state.lock().await.current.is_some()
    }

    async fn play_previous_from_history(&self) -> anyhow::Result<QueueItem> {
        let item = {
            let mut state = self.state.lock().await;
            let item = state.history.pop().context("history is empty")?;
            if let Some(current) = state.current.take() {
                state.queue.insert(0, current);
            }
            state.current = Some(item.clone());
            state.paused = false;
            state.mark_started();
            item
        };
        self.start_current(&item.url).await?;
        Ok(item)
    }

    /// Plays `url` (already set as `current`) now, or, during a conversation,
    /// defers it until the reply has been spoken. Returns whether it deferred.
    async fn start_current(&self, url: &str) -> anyhow::Result<bool> {
        {
            let mut state = self.state.lock().await;
            if state.in_turn {
                state.pending_start = true;
                state.end_requested = true;
                state.started_at = None;
                return Ok(true);
            }
        }
        self.device.play_url(url).await?;
        Ok(false)
    }

    /// Spawns the watcher that moves to the next queued track when the player
    /// process exits at the end of a song.
    pub fn spawn_auto_advance(self: Arc<Self>) {
        tokio::spawn(async move {
            let mut tick = tokio::time::interval(AUTO_ADVANCE_POLL);
            tick.set_missed_tick_behavior(MissedTickBehavior::Delay);
            loop {
                tick.tick().await;
                self.auto_advance_tick().await;
            }
        });
    }

    async fn auto_advance_tick(&self) {
        let generation = {
            let state = self.state.lock().await;
            let settled = state
                .started_at
                .is_some_and(|started| started.elapsed() >= AUTO_ADVANCE_GRACE);
            if state.current.is_none() || state.paused || state.interruption.is_some() || !settled {
                return;
            }
            state.generation
        };
        if self.player_alive().await {
            return;
        }
        let has_next = {
            let mut state = self.state.lock().await;
            // A tool call may have changed playback while the probe ran.
            if state.generation != generation || state.paused || state.interruption.is_some() {
                return;
            }
            if state.queue.is_empty() {
                if let Some(finished) = state.current.take() {
                    state.history.push(finished);
                }
                state.mark_idle();
                info!("music queue finished");
                false
            } else {
                true
            }
        };
        if has_next {
            match self.play_next_from_queue().await {
                Ok(item) => info!(song = %item.song.name, "music auto-advanced to next track"),
                Err(err) => warn!("music auto-advance failed: {err:?}"),
            }
        }
    }

    /// Whether the player process is still running. Probe failures count as
    /// alive so a broken probe never skips through the queue.
    async fn player_alive(&self) -> bool {
        let probe = self.config.music.player_alive_command.trim();
        if probe.is_empty() {
            return true;
        }
        match run_shell(probe).await {
            Ok(result) => result.exit_code == 0,
            Err(err) => {
                warn!("music player probe failed: {err}");
                true
            }
        }
    }

    fn interruption_mode(&self) -> InterruptionAction {
        match self.config.music.interruption.mode.trim() {
            "duck" | "lower_volume" | "volume" => InterruptionAction::Duck,
            "none" | "keep_playing" => InterruptionAction::None,
            _ => InterruptionAction::Pause,
        }
    }

    async fn search_netease(&self, query: &str, limit: usize) -> anyhow::Result<Vec<Song>> {
        let data = self
            .netease_request(
                "/cloudsearch",
                &[
                    ("keywords", query.to_string()),
                    ("limit", limit.to_string()),
                ],
            )
            .await?;
        let songs = data
            .get("result")
            .and_then(|value| value.get("songs"))
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        Ok(songs.iter().map(parse_netease_song).collect())
    }

    async fn search_navidrome(&self, query: &str, limit: usize) -> anyhow::Result<Vec<Song>> {
        for candidate in navidrome_query_candidates(query) {
            let songs = self.search_navidrome_once(&candidate, limit).await?;
            if !songs.is_empty() {
                return Ok(songs);
            }
        }
        Ok(Vec::new())
    }

    async fn search_navidrome_once(&self, query: &str, limit: usize) -> anyhow::Result<Vec<Song>> {
        let data = self
            .navidrome_request(
                "/rest/search3.view",
                &[
                    ("query", query.to_string()),
                    ("songCount", limit.to_string()),
                    ("artistCount", "3".to_string()),
                    ("albumCount", "3".to_string()),
                ],
            )
            .await?;
        let songs = data
            .get("searchResult3")
            .and_then(|value| value.get("song"))
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        Ok(songs.iter().map(parse_navidrome_song).collect())
    }

    async fn netease_request(
        &self,
        path: &str,
        params: &[(&str, String)],
    ) -> anyhow::Result<Value> {
        require_music_enabled(&self.config)?;
        self.ensure_netease_server().await?;
        let cookie = self.read_cookie().await;
        let mut url = Url::parse(&self.config.music.netease.api_base_url)?;
        url.set_path(path);
        {
            let mut pairs = url.query_pairs_mut();
            for (key, value) in params {
                if !value.is_empty() {
                    pairs.append_pair(key, value);
                }
            }
            if let Some(cookie) = cookie {
                pairs.append_pair("cookie", &cookie);
            }
        }
        Ok(self
            .client
            .get(url)
            .timeout(timeout_duration(self.config.music.netease.timeout_s))
            .send()
            .await?
            .json::<Value>()
            .await?)
    }

    async fn navidrome_request(
        &self,
        path: &str,
        params: &[(&str, String)],
    ) -> anyhow::Result<Value> {
        let mut url = Url::parse(&self.config.music.navidrome.base_url)?;
        url.set_path(path);
        let (salt, token) = subsonic_token(&self.config.music.navidrome.password);
        {
            let mut pairs = url.query_pairs_mut();
            pairs
                .append_pair("u", &self.config.music.navidrome.username)
                .append_pair("t", &token)
                .append_pair("s", &salt)
                .append_pair("v", &self.config.music.navidrome.api_version)
                .append_pair("c", "xiaoai-agent")
                .append_pair("f", "json");
            for (key, value) in params {
                pairs.append_pair(key, value);
            }
        }
        let data = self
            .client
            .get(url)
            .timeout(timeout_duration(self.config.music.navidrome.timeout_s))
            .send()
            .await?
            .json::<Value>()
            .await?;
        let response = data
            .get("subsonic-response")
            .context("Invalid Navidrome response")?;
        if response.get("status").and_then(Value::as_str) != Some("ok") {
            anyhow::bail!(
                "{}",
                response
                    .get("error")
                    .and_then(|err| err.get("message"))
                    .and_then(Value::as_str)
                    .unwrap_or("Navidrome request failed")
            );
        }
        Ok(response.clone())
    }

    fn navidrome_stream_url(&self, song_id: &str) -> anyhow::Result<String> {
        let mut url = Url::parse(&self.config.music.navidrome.base_url)?;
        url.set_path("/rest/stream.view");
        let (salt, token) = subsonic_token(&self.config.music.navidrome.password);
        url.query_pairs_mut()
            .append_pair("u", &self.config.music.navidrome.username)
            .append_pair("t", &token)
            .append_pair("s", &salt)
            .append_pair("v", &self.config.music.navidrome.api_version)
            .append_pair("c", "xiaoai-agent")
            .append_pair("f", "json")
            .append_pair("id", song_id);
        Ok(url.to_string())
    }

    async fn ensure_netease_server(&self) -> anyhow::Result<()> {
        if self
            .client
            .get(format!(
                "{}/login/status",
                self.config.music.netease.api_base_url.trim_end_matches('/')
            ))
            .timeout(timeout_duration(3.0))
            .send()
            .await
            .is_ok()
        {
            return Ok(());
        }
        anyhow::bail!(
            "Netease API is not reachable at {}; run the API service externally and set music.netease.api_base_url",
            self.config.music.netease.api_base_url
        );
    }

    async fn read_cookie(&self) -> Option<String> {
        if let Some(cookie) = self.netease_cookie.lock().await.clone() {
            return Some(cookie);
        }
        let path = self.config.music.netease.cookie_file.as_ref()?;
        let text = tokio::fs::read_to_string(path).await.ok()?;
        serde_json::from_str::<Value>(&text)
            .ok()
            .and_then(|value| {
                value
                    .get("cookie")
                    .and_then(Value::as_str)
                    .map(ToString::to_string)
            })
            .or_else(|| Some(text.trim().to_string()))
            .filter(|text| !text.is_empty())
    }

    async fn remember_cookie_from_response(&self, data: &Value) {
        let Some(cookie) = data.get("cookie").and_then(Value::as_str) else {
            return;
        };
        *self.netease_cookie.lock().await = Some(cookie.to_string());
    }

    fn netease_phone(&self) -> String {
        if !self.config.music.netease.phone.trim().is_empty() {
            self.config.music.netease.phone.trim().to_string()
        } else {
            self.config.music.netease.account.trim().to_string()
        }
    }
}

/// Queries to try in order until Navidrome returns a match. The LLM sometimes
/// passes spoken phrasing ("林间鸟的竹林听雨", trailing "。") that the
/// word-based search cannot match, so fall back to looser variants.
fn navidrome_query_candidates(query: &str) -> Vec<String> {
    let collapse = |text: &str| text.split_whitespace().collect::<Vec<_>>().join(" ");
    let original = collapse(query);
    let cleaned = collapse(
        &query
            .chars()
            .map(|c| {
                if c.is_alphanumeric() || c == '\'' {
                    c
                } else {
                    ' '
                }
            })
            .collect::<String>(),
    );
    let without_de = collapse(&cleaned.replace('的', " "));
    let longest = without_de
        .split(' ')
        .max_by_key(|token| token.chars().count())
        .unwrap_or("")
        .to_string();
    let mut candidates: Vec<String> = Vec::new();
    for candidate in [original, cleaned, without_de, longest] {
        if !candidate.is_empty() && !candidates.contains(&candidate) {
            candidates.push(candidate);
        }
    }
    candidates
}

fn split_many(text: &str) -> Vec<String> {
    text.split(['\n', ';', '；'])
        .map(str::trim)
        .filter(|item| !item.is_empty())
        .map(ToString::to_string)
        .collect()
}

fn parse_netease_song(item: &Value) -> Song {
    Song {
        id: value_string(&item["id"]),
        name: value_string(&item["name"]),
        artists: item
            .get("ar")
            .or_else(|| item.get("artists"))
            .and_then(Value::as_array)
            .map(|artists| {
                artists
                    .iter()
                    .filter_map(|artist| artist.get("name").and_then(Value::as_str))
                    .map(ToString::to_string)
                    .collect()
            })
            .unwrap_or_default(),
        album: item
            .get("al")
            .or_else(|| item.get("album"))
            .and_then(|album| album.get("name"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
        duration_ms: item
            .get("dt")
            .or_else(|| item.get("duration"))
            .and_then(Value::as_u64),
        fee: item.get("fee").cloned(),
    }
}

fn parse_navidrome_song(item: &Value) -> Song {
    let mut artists = item
        .get("artists")
        .and_then(Value::as_array)
        .map(|artists| {
            artists
                .iter()
                .filter_map(|artist| artist.get("name").and_then(Value::as_str))
                .map(ToString::to_string)
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    if artists.is_empty() {
        if let Some(artist) = item.get("artist").and_then(Value::as_str) {
            artists.push(artist.to_string());
        }
    }
    Song {
        id: value_string(&item["id"]),
        name: item
            .get("title")
            .or_else(|| item.get("name"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
        artists,
        album: item
            .get("album")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
        duration_ms: item
            .get("duration")
            .and_then(Value::as_u64)
            .map(|seconds| seconds * 1000),
        fee: None,
    }
}

fn value_string(value: &Value) -> String {
    value
        .as_str()
        .map(ToString::to_string)
        .unwrap_or_else(|| value.to_string().trim_matches('"').to_string())
}

fn subsonic_token(password: &str) -> (String, String) {
    let mut bytes = [0_u8; 8];
    rand::thread_rng().fill_bytes(&mut bytes);
    let salt = bytes
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    let token = format!("{:x}", md5::compute(format!("{password}{salt}")));
    (salt, token)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::config::DeviceConfig;

    static NEXT_ID: AtomicUsize = AtomicUsize::new(0);

    /// MusicService whose device commands only append to a log file; the
    /// player counts as alive while `alive` exists.
    struct Harness {
        dir: PathBuf,
        log: PathBuf,
        alive: PathBuf,
        music: Arc<MusicService>,
    }

    impl Harness {
        fn new() -> Self {
            let dir = std::env::temp_dir().join(format!(
                "xiaoai-music-test-{}-{}",
                std::process::id(),
                NEXT_ID.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&dir).unwrap();
            let log = dir.join("log");
            let alive = dir.join("alive");
            let (l, a) = (log.display(), alive.display());
            let mut config = AppConfig::default();
            config.music.enabled = true;
            config.music.player_alive_command = format!("test -f {a}");
            config.device = DeviceConfig {
                play_url_command: format!("echo play {{url}} >> {l}; touch {a}"),
                pause_audio_command: format!("echo pause >> {l}"),
                resume_audio_command: format!("echo resume >> {l}"),
                stop_audio_command: format!("echo stop >> {l}; rm -f {a}"),
                duck_audio_command: format!("echo duck >> {l}"),
                unduck_audio_command: format!("echo unduck >> {l}"),
                ..DeviceConfig::default()
            };
            let device = Device::new(config.device.clone(), "http://127.0.0.1:1/v1");
            let music = Arc::new(MusicService::new(Arc::new(config), device).unwrap());
            Self {
                dir,
                log,
                alive,
                music,
            }
        }

        fn log(&self) -> Vec<String> {
            std::fs::read_to_string(&self.log)
                .unwrap_or_default()
                .lines()
                .map(ToString::to_string)
                .collect()
        }

        fn player_exits(&self) {
            let _ = std::fs::remove_file(&self.alive);
        }

        async fn queue(&self, ids: &[&str]) {
            self.music.state.lock().await.queue = ids.iter().map(|id| item(id)).collect();
        }

        /// Pretend the current track started long enough ago to be probed.
        async fn age_current_track(&self) {
            self.music.state.lock().await.started_at =
                Instant::now().checked_sub(Duration::from_secs(10));
        }

        async fn current(&self) -> Option<String> {
            self.music
                .state
                .lock()
                .await
                .current
                .as_ref()
                .map(|item| item.song.id.clone())
        }
    }

    impl Drop for Harness {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    fn item(id: &str) -> QueueItem {
        QueueItem {
            song: Song {
                id: id.to_string(),
                name: id.to_string(),
                artists: Vec::new(),
                album: String::new(),
                duration_ms: None,
                fee: None,
            },
            url: format!("http://music.test/{id}"),
        }
    }

    #[test]
    fn query_candidates_fall_back_to_looser_variants() {
        assert_eq!(navidrome_query_candidates("  晚风  "), vec!["晚风"]);
        assert_eq!(
            navidrome_query_candidates("春日序曲。"),
            vec!["春日序曲。", "春日序曲"]
        );
        assert_eq!(
            navidrome_query_candidates("林间鸟的竹林听雨"),
            vec!["林间鸟的竹林听雨", "林间鸟 竹林听雨", "竹林听雨"]
        );
        assert_eq!(
            navidrome_query_candidates("Don't Stop"),
            vec!["Don't Stop", "Don't"]
        );
        assert!(navidrome_query_candidates(" 。 ")
            .iter()
            .all(|c| !c.is_empty()));
    }

    #[tokio::test]
    async fn music_requested_in_conversation_starts_after_the_reply() {
        let h = Harness::new();
        h.queue(&["a", "b"]).await;
        assert!(!h.music.interrupt_for_wake().await);
        let result = h.music.next().await;
        assert_eq!(result["playing"], true);
        assert!(h.log().is_empty(), "nothing may play over the reply");
        assert!(h.music.take_end_request().await);
        assert!(!h.music.take_end_request().await);

        h.music.restore_after_interruption().await;
        assert_eq!(h.log(), vec!["play http://music.test/a"]);
        assert!(h.music.state.lock().await.started_at.is_some());
    }

    #[tokio::test]
    async fn next_during_wake_pause_switches_after_the_reply() {
        let h = Harness::new();
        h.queue(&["a", "b"]).await;
        h.music.next().await;
        assert!(h.music.interrupt_for_wake().await);
        h.music.next().await;
        assert_eq!(h.log(), vec!["play http://music.test/a", "pause"]);

        h.music.restore_after_interruption().await;
        // The new track starts, then the wake-paused player is continued so
        // its pending kill from play_url_command completes.
        assert_eq!(
            h.log(),
            vec![
                "play http://music.test/a",
                "pause",
                "play http://music.test/b",
                "resume",
            ]
        );
        assert_eq!(h.current().await.as_deref(), Some("b"));
        assert!(!h.music.state.lock().await.paused);
    }

    #[tokio::test]
    async fn resume_in_conversation_waits_for_the_reply() {
        let h = Harness::new();
        h.queue(&["a"]).await;
        h.music.next().await;
        h.music.pause().await;
        assert!(!h.music.interrupt_for_wake().await);
        let result = h.music.resume().await;
        assert_eq!(result["starts_after_reply"], true);
        assert_eq!(h.log(), vec!["play http://music.test/a", "pause"]);
        assert!(h.music.take_end_request().await);

        h.music.restore_after_interruption().await;
        assert_eq!(h.log(), vec!["play http://music.test/a", "pause", "resume"]);
    }

    #[tokio::test]
    async fn stop_in_conversation_cancels_the_pending_start() {
        let h = Harness::new();
        h.queue(&["a"]).await;
        h.music.interrupt_for_wake().await;
        h.music.next().await;
        h.music.stop().await;
        h.music.restore_after_interruption().await;
        assert_eq!(h.log(), vec!["stop"]);
        assert_eq!(h.current().await, None);
    }

    #[tokio::test]
    async fn explicit_pause_survives_end_of_conversation() {
        let h = Harness::new();
        h.queue(&["a", "b"]).await;
        h.music.next().await;
        assert!(h.music.interrupt_for_wake().await);
        h.music.pause().await;
        h.music.restore_after_interruption().await;
        // The wake already paused the player; the tool must not signal again.
        assert_eq!(h.log(), vec!["play http://music.test/a", "pause"]);
        assert!(h.music.state.lock().await.paused);
    }

    #[tokio::test]
    async fn resume_continues_live_player_and_restarts_dead_one() {
        let h = Harness::new();
        h.queue(&["a"]).await;
        h.music.next().await;
        h.music.pause().await;
        let resumed = h.music.resume().await;
        assert_eq!(resumed["restarted_from_beginning"], false);

        h.music.pause().await;
        h.player_exits();
        let resumed = h.music.resume().await;
        assert_eq!(resumed["restarted_from_beginning"], true);
        assert_eq!(
            h.log(),
            vec![
                "play http://music.test/a",
                "pause",
                "resume",
                "pause",
                "play http://music.test/a",
            ]
        );
        assert!(!h.music.state.lock().await.paused);
    }

    #[tokio::test]
    async fn auto_advance_walks_the_queue_then_goes_idle() {
        let h = Harness::new();
        h.queue(&["a", "b"]).await;
        h.music.next().await;

        // Still playing, or too fresh to probe: nothing happens.
        h.music.auto_advance_tick().await;
        h.player_exits();
        h.music.auto_advance_tick().await;
        assert_eq!(h.current().await.as_deref(), Some("a"));

        h.age_current_track().await;
        h.music.auto_advance_tick().await;
        assert_eq!(h.current().await.as_deref(), Some("b"));

        h.player_exits();
        h.age_current_track().await;
        h.music.auto_advance_tick().await;
        assert_eq!(h.current().await, None);
        assert_eq!(h.music.state.lock().await.history.len(), 2);
        assert_eq!(
            h.log(),
            vec!["play http://music.test/a", "play http://music.test/b"]
        );

        // "Previous" still works after the queue finished.
        assert_eq!(h.music.previous().await["playing"], true);
        assert_eq!(h.current().await.as_deref(), Some("b"));
    }

    #[tokio::test]
    async fn auto_advance_leaves_paused_and_interrupted_music_alone() {
        let h = Harness::new();
        h.queue(&["a", "b"]).await;
        h.music.next().await;
        h.age_current_track().await;
        h.player_exits();

        h.music.state.lock().await.paused = true;
        h.music.auto_advance_tick().await;
        assert_eq!(h.current().await.as_deref(), Some("a"));

        {
            let mut state = h.music.state.lock().await;
            state.paused = false;
            state.interruption = Some(InterruptionAction::Duck);
        }
        h.music.auto_advance_tick().await;
        assert_eq!(h.current().await.as_deref(), Some("a"));
    }
}
