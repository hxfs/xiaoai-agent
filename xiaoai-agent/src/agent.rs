use std::sync::Arc;
use std::time::Duration;

use anyhow::Context;
use chrono::{Datelike, Weekday};
use chrono_tz::Tz;
use futures::StreamExt;
use rig_core::agent::MultiTurnStreamItem;
use rig_core::client::CompletionClient;
use rig_core::streaming::{StreamedAssistantContent, StreamingPrompt};
use rig_core::tool::server::{ToolServer, ToolServerHandle};
use rig_core::providers::{anthropic, openai};
use serde_json::{json, Value};
use tokio::sync::{mpsc, Mutex};
use tokio::task::JoinHandle;
use tracing::{debug, info, warn};

use crate::config::{timeout_duration, AppConfig, LlmProtocol, LlmThinkingMode};
use crate::device::Device;
use crate::mcp::McpConnections;
use crate::music::MusicService;
use crate::tools::*;

fn weather_enabled(config: &AppConfig) -> bool {
    !config.agent.weather.qweather_url.trim().is_empty()
}

fn web_search_enabled(config: &AppConfig) -> bool {
    config.agent.web_search.enabled && !config.agent.web_search.api_key.trim().is_empty()
}

fn daily_news_enabled(config: &AppConfig) -> bool {
    !config.asr.open_ai.base_url.trim().is_empty()
}

fn music_enabled(config: &AppConfig) -> bool {
    config.music.enabled
}

fn netease_music_enabled(config: &AppConfig) -> bool {
    config.music.enabled && config.music.provider.eq_ignore_ascii_case("netease")
}

fn mcp_enabled(config: &AppConfig) -> bool {
    config.mcp.home_assistant.enabled || config.mcp.servers.iter().any(|server| server.enabled)
}

fn format_current_time(timezone: &str) -> String {
    let tz: Tz = timezone.parse().unwrap_or(chrono_tz::Asia::Shanghai);
    let now = chrono::Utc::now().with_timezone(&tz);
    let weekday = match now.weekday() {
        Weekday::Mon => "星期一",
        Weekday::Tue => "星期二",
        Weekday::Wed => "星期三",
        Weekday::Thu => "星期四",
        Weekday::Fri => "星期五",
        Weekday::Sat => "星期六",
        Weekday::Sun => "星期日",
    };
    format!(
        "{} {} {}（{}）",
        now.format("%Y-%m-%d"),
        weekday,
        now.format("%H:%M"),
        tz.name()
    )
}

fn build_instructions(config: &AppConfig) -> String {
    let mut parts = vec![
        "你是小爱同学，一个运行在小爱音箱上的中文语音助手。".to_string(),
        "你负责根据用户文本请求完成任务并返回适合朗读的文本。".to_string(),
        "直接给最终答案，不要输出思考过程。".to_string(),
        "回答要自然、口语化、简短、适合直接朗读；日常问答通常 1 到 2 句话、尽量控制在 40 字以内，除非用户明确要求详细解释或播报新闻。".to_string(),
        "不要使用 Markdown、星号、编号符号或网址。".to_string(),
        format!(
            "当前时间：{}。用户询问时间或日期时直接根据此时间回答，无需调用工具。",
            format_current_time(&config.agent.timezone)
        ),
    ];

    if weather_enabled(config) {
        parts.push("当用户询问实时天气或预报时，调用 1 次 get_weather 工具获得实时信息后直接口语回答。".to_string());
    } else {
        parts.push("当前未接入实时天气服务；用户询问实时天气或预报时，简短说明暂未接入天气服务，不要编造。".to_string());
    }

    if daily_news_enabled(config) {
        parts.push(concat!(
            "当用户询问今日要闻、今天有什么新闻、财经或科技新闻时，优先只调用 1 次 get_daily_news 工具（不要再重复调用 web_search），",
            "不受 40 字限制，用自然口语播报 4 到 5 条今日要闻（每条简明 1 句话，共约 150 到 220 字，用“第一条、第二条…”自然衔接），",
            "播完可简短问一句是否想了解某条详情。"
        ).to_string());
    }

    if web_search_enabled(config) {
        parts.push(concat!(
            "当用户询问特定事件最新进展、实时资料或明确要求上网搜索时，调用 web_search 工具；",
            "每轮最多只调用 1 次 web_search，拿到首次结果后立刻整理口语回答，严禁连续多次重复搜索；信息不足时直接说明无法确认。"
        ).to_string());
    } else {
        parts.push(
            "当前未开启联网搜索；遇到超出知识范围的实时资料时，简短说明未联网无法确认，不要编造。"
                .to_string(),
        );
    }

    if mcp_enabled(config) {
        parts.push(concat!(
            "当用户要求控制智能家居设备时，调用 Home Assistant 或 MCP 工具；",
            "控制前优先调用 ha_search 查找目标，返回后使用完整 entity_id；",
            "查询状态调用 ha_get_state，控制设备调用 ha_call_service，多设备调用 ha_bulk_control；",
            "目标 state 为 unavailable 或 unknown 时如实告知，只有明确成功才说操作完成。"
        ).to_string());
    }

    if music_enabled(config) {
        parts.push(concat!(
            "当用户要求播放、搜索、停止音乐或询问当前播放内容时，调用音乐工具：",
            "播放指定歌曲或歌手优先调用 play_music_query；随机播放调用 play_random_music；",
            "加入队列调用 add_music_to_play_queue 或 add_random_music_to_play_queue；",
            "下一首、上一首、暂停、继续播放调用对应播控工具。"
        ).to_string());
        if netease_music_enabled(config) {
            parts.push(
                "需要网易云验证码登录时，先调用 request_music_login_code，再调用 submit_music_login_code。"
                    .to_string(),
            );
        }
    } else {
        parts.push("当前未启用点歌服务；用户要求播放或控制音乐时，简短说明暂未接入音乐库。".to_string());
    }

    parts.push(
        "当用户表达再见、拜拜、不用了、退下、结束对话等结束意图时，调用 end_conversation 工具，然后用一句简短自然的告别作为最终回复。"
            .to_string(),
    );
    parts.push("只调用实际提供的工具；如果工具返回错误或信息不足，坦率说明无法确认，不要假装成功。".to_string());
    parts.join("")
}

#[derive(Debug, Clone)]
pub struct AgentTurnResult {
    pub text: String,
    pub should_end: bool,
    pub end_reason: String,
    pub first_token_ms: u64,
}

#[derive(Default)]
pub struct AgentControl {
    pub should_end: bool,
    pub end_reason: String,
}

struct SentenceSplitter {
    buf: String,
    emitted_count: usize,
}

impl SentenceSplitter {
    fn new() -> Self {
        Self {
            buf: String::new(),
            emitted_count: 0,
        }
    }

    fn push(&mut self, delta: &str) -> Vec<String> {
        let mut ready = Vec::new();
        for ch in delta.chars() {
            // Strip stray Markdown formatting chars
            if matches!(ch, '*' | '#' | '`') {
                continue;
            }
            self.buf.push(ch);
            let len = self.buf.chars().count();
            let is_strong = matches!(ch, '。' | '！' | '？' | '!' | '?' | '；' | ';' | '\n');
            let is_soft = matches!(ch, '，' | ',' | '：' | ':');

            let should_flush = if self.emitted_count == 0 {
                // First sentence: flush aggressively to minimize time-to-first-audio
                (is_strong && len >= 6) || (is_soft && len >= 10) || len >= 28
            } else {
                // Subsequent sentences: flush on natural sentence boundaries for smooth prosody
                (is_strong && len >= 12) || (is_soft && len >= 36) || len >= 56
            };

            if should_flush {
                let s = self.buf.trim().to_string();
                self.buf.clear();
                if !s.is_empty() {
                    self.emitted_count += 1;
                    ready.push(s);
                }
            }
        }
        ready
    }

    fn finish(&mut self) -> Option<String> {
        let s = self.buf.trim().to_string();
        self.buf.clear();
        if s.is_empty() {
            None
        } else {
            self.emitted_count += 1;
            Some(s)
        }
    }
}

pub struct AgentRuntime {
    config: Arc<AppConfig>,
    http_client: reqwest::Client,
    tool_server: ToolServerHandle,
    _mcp: McpConnections,
    history: Mutex<Vec<(String, String)>>,
    control: Arc<Mutex<AgentControl>>,
}

impl AgentRuntime {
    pub async fn new(
        config: Arc<AppConfig>,
        device: Device,
        music: Arc<MusicService>,
    ) -> anyhow::Result<Self> {
        let control = Arc::new(Mutex::new(AgentControl::default()));
        let http_client = reqwest::Client::builder()
            .timeout(timeout_duration(config.llm.timeout_s))
            .pool_idle_timeout(Duration::from_secs(90))
            .tcp_keepalive(Duration::from_secs(30))
            .build()
            .context("failed to create LLM HTTP client")?;

        let tool_server = ToolServer::new()
            .tool(EndConversation::new(control.clone()))
            .run();

        let has_weather = weather_enabled(&config);
        let has_daily_news = daily_news_enabled(&config);
        let has_search = web_search_enabled(&config);
        let has_music = music_enabled(&config);
        let has_netease = netease_music_enabled(&config);

        if has_weather {
            tool_server
                .add_tool(GetWeather::new(config.clone()))
                .await
                .context("failed to register get_weather tool")?;
        }
        if has_daily_news {
            tool_server
                .add_tool(GetDailyNews::new(config.clone()))
                .await
                .context("failed to register get_daily_news tool")?;
        }
        if has_search {
            tool_server
                .add_tool(WebSearch::new(config.clone()))
                .await
                .context("failed to register web_search tool")?;
        }
        if has_music {
            tool_server
                .add_tool(SearchMusic::new(music.clone()))
                .await
                .context("failed to register search_music tool")?;
            if has_netease {
                tool_server
                    .add_tool(RequestMusicLoginCode::new(music.clone()))
                    .await
                    .context("failed to register request_music_login_code tool")?;
                tool_server
                    .add_tool(SubmitMusicLoginCode::new(music.clone()))
                    .await
                    .context("failed to register submit_music_login_code tool")?;
            }
            tool_server
                .add_tool(PlayMusicQuery::new(music.clone()))
                .await
                .context("failed to register play_music_query tool")?;
            tool_server
                .add_tool(AddMusicToQueue::new(music.clone()))
                .await
                .context("failed to register add_music_to_queue tool")?;
            tool_server
                .add_tool(AddRandomMusicToQueue::new(music.clone()))
                .await
                .context("failed to register add_random_music_to_queue tool")?;
            tool_server
                .add_tool(PlayRandomMusic::new(music.clone()))
                .await
                .context("failed to register play_random_music tool")?;
            tool_server
                .add_tool(StopMusicPlayback::new(music.clone()))
                .await
                .context("failed to register stop_music_playback tool")?;
            tool_server
                .add_tool(PauseMusicPlayback::new(music.clone()))
                .await
                .context("failed to register pause_music_playback tool")?;
            tool_server
                .add_tool(ResumeMusicPlayback::new(music.clone()))
                .await
                .context("failed to register resume_music_playback tool")?;
            tool_server
                .add_tool(PlayNextMusic::new(music.clone()))
                .await
                .context("failed to register play_next_music tool")?;
            tool_server
                .add_tool(PlayPreviousMusic::new(music.clone()))
                .await
                .context("failed to register play_previous_music tool")?;
            tool_server
                .add_tool(GetMusicStatus::new(music))
                .await
                .context("failed to register get_music_status tool")?;
        }

        let mcp = McpConnections::connect(config.clone(), tool_server.clone()).await;
        if let Err(err) = device.stop_audio().await {
            warn!("initial stop_audio failed, continuing: {err:?}");
        }
        info!(
            protocol = ?config.llm.protocol,
            thinking = ?config.llm.thinking.mode,
            model = %config.llm.model,
            weather_enabled = has_weather,
            daily_news_enabled = has_daily_news,
            web_search_enabled = has_search,
            music_enabled = has_music,
            netease_login_enabled = has_netease,
            "LLM client configured"
        );

        Ok(Self {
            config,
            http_client,
            tool_server,
            _mcp: mcp,
            history: Mutex::new(Vec::new()),
            control,
        })
    }

    pub fn warmup_connection(&self) {
        let client = self.http_client.clone();
        let url = self.config.llm.base_url.clone();
        tokio::spawn(async move {
            match client
                .head(&url)
                .timeout(Duration::from_secs(2))
                .send()
                .await
            {
                Ok(resp) => debug!(status = resp.status().as_u16(), "LLM TLS pre-warmed"),
                Err(err) => debug!("LLM TLS pre-warm ignored: {err}"),
            }
        });
    }

    pub async fn run_turn_streaming(
        &self,
        message: &str,
        sentence_tx: mpsc::Sender<String>,
        device: &Device,
        tip_handle: Arc<Mutex<Option<JoinHandle<()>>>>,
    ) -> anyhow::Result<AgentTurnResult> {
        {
            let mut control = self.control.lock().await;
            control.should_end = false;
            control.end_reason.clear();
        }

        let prompt = self.prompt_with_history(message).await;
        let (text, first_token_ms) = self
            .stream_once(prompt, sentence_tx, device, tip_handle)
            .await?;

        let control = self.control.lock().await;
        self.push_history(message, &text).await;
        Ok(AgentTurnResult {
            text,
            should_end: control.should_end,
            end_reason: control.end_reason.clone(),
            first_token_ms,
        })
    }

    async fn stream_once(
        &self,
        prompt: String,
        sentence_tx: mpsc::Sender<String>,
        device: &Device,
        tip_handle: Arc<Mutex<Option<JoinHandle<()>>>>,
    ) -> anyhow::Result<(String, u64)> {
        let instructions = build_instructions(&self.config);
        let http_client = self.http_client.clone();

        match self.config.llm.protocol {
            LlmProtocol::OpenAiChat => {
                self.stream_openai(http_client, &instructions, prompt, sentence_tx, device, tip_handle)
                    .await
            }
            LlmProtocol::Anthropic => {
                self.stream_anthropic(http_client, &instructions, prompt, sentence_tx, device, tip_handle)
                    .await
            }
        }
    }

    async fn stream_openai(
        &self,
        http_client: reqwest::Client,
        instructions: &str,
        prompt: String,
        sentence_tx: mpsc::Sender<String>,
        device: &Device,
        tip_handle: Arc<Mutex<Option<JoinHandle<()>>>>,
    ) -> anyhow::Result<(String, u64)> {
        let client = openai::Client::builder()
            .api_key(self.config.llm.api_key.as_str())
            .base_url(self.config.llm.base_url.as_str())
            .http_client(http_client)
            .build()
            .context("failed to create OpenAI-compatible Rig client")?
            .completions_api();

        let agent = client
            .agent(self.config.llm.model.as_str())
            .preamble(instructions)
            .temperature(self.config.llm.temperature)
            .max_tokens(self.config.llm.max_tokens)
            .default_max_turns(2)
            .additional_params(openai_thinking_params(&self.config.llm.thinking.mode))
            .tool_server_handle(self.tool_server.clone())
            .build();

        let stream = agent.stream_prompt(prompt).await;
        consume_stream(stream, sentence_tx, device, tip_handle).await
    }

    async fn stream_anthropic(
        &self,
        http_client: reqwest::Client,
        instructions: &str,
        prompt: String,
        sentence_tx: mpsc::Sender<String>,
        device: &Device,
        tip_handle: Arc<Mutex<Option<JoinHandle<()>>>>,
    ) -> anyhow::Result<(String, u64)> {
        if self.config.llm.thinking.mode == LlmThinkingMode::Enabled {
            anyhow::ensure!(
                self.config.llm.thinking.budget_tokens < self.config.llm.max_tokens,
                "llm.thinking.budget_tokens ({}) must be lower than llm.max_tokens ({})",
                self.config.llm.thinking.budget_tokens,
                self.config.llm.max_tokens
            );
        }

        let client = anthropic::Client::builder()
            .api_key(self.config.llm.api_key.as_str())
            .base_url(self.config.llm.base_url.as_str())
            .http_client(http_client)
            .anthropic_version("2023-06-01")
            .build()
            .context("failed to create Anthropic-compatible Rig client")?;

        let mut builder = client
            .agent(self.config.llm.model.as_str())
            .preamble(instructions)
            .max_tokens(self.config.llm.max_tokens)
            .default_max_turns(2)
            .additional_params(anthropic_thinking_params(
                &self.config.llm.thinking.mode,
                self.config.llm.thinking.budget_tokens,
            ));
        if self.config.llm.thinking.mode != LlmThinkingMode::Enabled {
            builder = builder.temperature(self.config.llm.temperature);
        }
        let agent = builder.tool_server_handle(self.tool_server.clone()).build();

        let stream = agent.stream_prompt(prompt).await;
        consume_stream(stream, sentence_tx, device, tip_handle).await
    }

    pub async fn reset_session(&self, reason: &str) {
        self.history.lock().await.clear();
        let mut control = self.control.lock().await;
        control.should_end = false;
        control.end_reason = reason.to_string();
    }

    async fn prompt_with_history(&self, message: &str) -> String {
        let history = self.history.lock().await;
        if history.is_empty() {
            return message.to_string();
        }
        let mut prompt = String::from("最近对话历史：\n");
        for (role, text) in history.iter() {
            prompt.push_str(role);
            prompt.push('：');
            prompt.push_str(text);
            prompt.push('\n');
        }
        prompt.push_str("当前用户：");
        prompt.push_str(message);
        prompt
    }

    async fn push_history(&self, user: &str, assistant: &str) {
        let mut history = self.history.lock().await;
        history.push(("用户".to_string(), user.to_string()));
        history.push(("助手".to_string(), assistant.to_string()));
    }
}

async fn consume_stream<R, E>(
    mut stream: std::pin::Pin<Box<dyn futures::Stream<Item = Result<MultiTurnStreamItem<R>, E>> + Send>>,
    sentence_tx: mpsc::Sender<String>,
    device: &Device,
    tip_handle: Arc<Mutex<Option<JoinHandle<()>>>>,
) -> anyhow::Result<(String, u64)>
where
    E: std::error::Error + Send + Sync + 'static,
{
    let t_start = std::time::Instant::now();
    let mut splitter = SentenceSplitter::new();
    let mut full_text = String::new();
    let mut final_fallback = String::new();
    let mut first_token_ms: u64 = 0;
    let mut tip_played = false;

    while let Some(item_res) = stream.next().await {
        let item = item_res.map_err(|err| anyhow::anyhow!("LLM stream error: {err}"))?;
        match item {
            MultiTurnStreamItem::StreamAssistantItem(StreamedAssistantContent::Text(t)) => {
                if !t.text.is_empty() {
                    if first_token_ms == 0 {
                        first_token_ms = t_start.elapsed().as_millis() as u64;
                    }
                    full_text.push_str(&t.text);
                    for sentence in splitter.push(&t.text) {
                        let _ = sentence_tx.send(sentence).await;
                    }
                }
            }
            MultiTurnStreamItem::StreamAssistantItem(StreamedAssistantContent::ToolCall {
                tool_call,
                ..
            }) => {
                let name = tool_call.function.name.as_str();
                info!(tool = name, args = %tool_call.function.arguments, "TOOL_CALL");
                if !tip_played && matches!(name, "web_search" | "get_weather") {
                    tip_played = true;
                    let handle = device.spawn_tip_wait();
                    *tip_handle.lock().await = Some(handle);
                }
            }
            MultiTurnStreamItem::FinalResponse(resp) => {
                let r = resp.response().trim();
                if !r.is_empty() {
                    final_fallback = r.to_string();
                }
            }
            _ => {}
        }
    }

    if let Some(tail) = splitter.finish() {
        let _ = sentence_tx.send(tail).await;
    } else if full_text.trim().is_empty() && !final_fallback.is_empty() {
        full_text = final_fallback.clone();
        let _ = sentence_tx.send(final_fallback).await;
    }

    Ok((full_text.trim().to_string(), first_token_ms))
}

fn openai_thinking_params(mode: &LlmThinkingMode) -> Value {
    match mode {
        LlmThinkingMode::Auto => json!({}),
        LlmThinkingMode::Disabled => json!({
            "reasoning_effort": "low",
            "enable_thinking": false,
            "chat_template_kwargs": {"enable_thinking": false}
        }),
        LlmThinkingMode::Enabled => json!({
            "enable_thinking": true,
            "chat_template_kwargs": {"enable_thinking": true}
        }),
    }
}

fn anthropic_thinking_params(mode: &LlmThinkingMode, budget_tokens: u64) -> Value {
    match mode {
        LlmThinkingMode::Auto => json!({}),
        LlmThinkingMode::Disabled => json!({"thinking": {"type": "disabled"}}),
        LlmThinkingMode::Enabled => {
            json!({"thinking": {"type": "enabled", "budget_tokens": budget_tokens}})
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{anthropic_thinking_params, openai_thinking_params, SentenceSplitter};
    use crate::config::LlmThinkingMode;
    use serde_json::json;

    #[test]
    fn disables_thinking_for_anthropic_messages() {
        assert_eq!(
            anthropic_thinking_params(&LlmThinkingMode::Disabled, 1024),
            json!({"thinking": {"type": "disabled"}})
        );
    }

    #[test]
    fn enables_thinking_with_budget_for_anthropic_messages() {
        assert_eq!(
            anthropic_thinking_params(&LlmThinkingMode::Enabled, 2048),
            json!({"thinking": {"type": "enabled", "budget_tokens": 2048}})
        );
    }

    #[test]
    fn disables_thinking_for_openai_chat() {
        let params = openai_thinking_params(&LlmThinkingMode::Disabled);
        assert_eq!(params["enable_thinking"], false);
        assert_eq!(params["chat_template_kwargs"]["enable_thinking"], false);
    }

    #[test]
    fn splits_first_sentence_early_and_flushes_tail() {
        let mut sp = SentenceSplitter::new();
        let mut out = sp.push("今天杭州多云转晴，气温六到十五度非常舒适，今天特别适合出门散步走走。明天有小雨");
        if let Some(tail) = sp.finish() {
            out.push(tail);
        }
        assert!(out.len() >= 2);
        assert!(out[0].contains("今天杭州多云转晴"));
        assert_eq!(out.last().unwrap(), "明天有小雨");
    }
}
