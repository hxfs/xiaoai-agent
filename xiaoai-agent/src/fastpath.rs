use std::sync::Arc;
use std::time::Duration;

use chrono::{Datelike, Timelike, Weekday};
use chrono_tz::Tz;
use tokio::sync::Mutex;
use tokio::task::JoinHandle;
use tracing::{info, warn};

use crate::config::AppConfig;
use crate::device::Device;
use crate::shell::run_shell;

#[derive(Debug, Clone)]
pub struct FastPathOutcome {
    pub reply: String,
    pub should_end: bool,
    pub action: &'static str,
}

#[derive(Clone, Default)]
pub struct TimerManager {
    handles: Arc<Mutex<Vec<JoinHandle<()>>>>,
}

impl TimerManager {
    pub fn new() -> Self {
        Self::default()
    }

    pub async fn schedule(&self, duration: Duration, label: Option<String>, device: Device) {
        let handle = tokio::spawn(async move {
            tokio::time::sleep(duration).await;
            device.play_chime().await;
            let text = match label {
                Some(ref s) if !s.is_empty() => format!("时间到了，提醒你：{s}。"),
                _ => "倒计时结束，时间到了。".to_string(),
            };
            if let Err(err) = device.speak(&text).await {
                warn!("timer reminder speak failed: {err:?}");
            }
        });
        let mut guard = self.handles.lock().await;
        guard.retain(|h| !h.is_finished());
        guard.push(handle);
    }

    pub async fn cancel_all(&self) -> usize {
        let mut guard = self.handles.lock().await;
        let mut count = 0;
        for h in guard.drain(..) {
            if !h.is_finished() {
                h.abort();
                count += 1;
            }
        }
        count
    }
}

pub async fn try_handle(
    raw_command: &str,
    config: &AppConfig,
    device: &Device,
    timers: &TimerManager,
) -> Option<FastPathOutcome> {
    let norm = normalize(raw_command);
    if norm.is_empty() {
        return None;
    }

    // 1. Instant exit / silence
    if let Some(outcome) = match_exit(&norm) {
        return Some(outcome);
    }

    // 2. Local time / date
    if let Some(outcome) = match_time_date(&norm, &config.agent.timezone) {
        return Some(outcome);
    }

    // 3. Hardware volume control
    if let Some(outcome) = match_volume(&norm).await {
        return Some(outcome);
    }

    // 4. Countdown timer / reminder
    if let Some(outcome) = match_timer(&norm, device, timers).await {
        return Some(outcome);
    }

    None
}

fn normalize(s: &str) -> String {
    s.chars()
        .filter(|ch| {
            !ch.is_whitespace()
                && !matches!(
                    ch,
                    '。' | '，' | '！' | '？' | '、' | '.' | ',' | '!' | '?' | ';' | '；' | ':' | '：'
                        | '“' | '”' | '"' | '\'' | '~' | '～' | '《' | '》'
                )
        })
        .collect()
}

fn match_exit(norm: &str) -> Option<FastPathOutcome> {
    const SILENT_EXITS: &[&str] = &["闭嘴", "安静", "别说了", "不要说了", "停嘴"];
    if SILENT_EXITS.contains(&norm) {
        return Some(FastPathOutcome {
            reply: String::new(),
            should_end: true,
            action: "exit_silent",
        });
    }

    const POLITE_EXITS: &[&str] = &[
        "再见",
        "拜拜",
        "退下",
        "退下吧",
        "先这样",
        "先这样吧",
        "先这样退下",
        "先这样退下吧",
        "没事了",
        "没别的事了",
        "不用了",
        "不用了谢谢",
        "结束对话",
        "退出对话",
        "好了",
        "好了谢谢",
        "辛苦了",
        "好的谢谢",
        "谢谢再见",
        "行了",
        "没啥事了",
        "没有了",
    ];
    if POLITE_EXITS.contains(&norm) {
        return Some(FastPathOutcome {
            reply: "好的，有事再叫我。".to_string(),
            should_end: true,
            action: "exit_polite",
        });
    }
    None
}

fn match_time_date(norm: &str, timezone: &str) -> Option<FastPathOutcome> {
    if norm.chars().count() > 14 {
        return None;
    }
    let tz: Tz = timezone.parse().unwrap_or(chrono_tz::Asia::Shanghai);
    let now = chrono::Utc::now().with_timezone(&tz);

    const TIME_QUERIES: &[&str] = &[
        "几点了",
        "现在几点",
        "现在几点了",
        "几点钟了",
        "现在几点钟",
        "现在什么时间",
        "什么时间了",
        "报时",
        "报一下时间",
        "现在几时",
    ];
    if TIME_QUERIES.contains(&norm) {
        let hour = now.hour();
        let period = match hour {
            0..=5 => "凌晨",
            6..=11 => "上午",
            12 => "中午",
            13..=17 => "下午",
            _ => "晚上",
        };
        let h12 = if hour == 0 {
            12
        } else if hour > 12 {
            hour - 12
        } else {
            hour
        };
        let min = now.minute();
        let reply = if min == 0 {
            format!("现在是{period}{h12}点整。")
        } else if min < 10 {
            format!("现在是{period}{h12}点零{min}分。")
        } else {
            format!("现在是{period}{h12}点{min}分。")
        };
        return Some(FastPathOutcome {
            reply,
            should_end: false,
            action: "time",
        });
    }

    const DATE_QUERIES: &[&str] = &[
        "今天几号",
        "今天是几号",
        "今天几月几号",
        "今天是几月几号",
        "今天几月几日",
        "今天星期几",
        "今天是星期几",
        "今天周几",
        "今天是周几",
        "今天礼拜几",
        "今天什么日子",
    ];
    if DATE_QUERIES.contains(&norm) {
        let weekday = match now.weekday() {
            Weekday::Mon => "星期一",
            Weekday::Tue => "星期二",
            Weekday::Wed => "星期三",
            Weekday::Thu => "星期四",
            Weekday::Fri => "星期五",
            Weekday::Sat => "星期六",
            Weekday::Sun => "星期日",
        };
        return Some(FastPathOutcome {
            reply: format!("今天是{}月{}日，{}。", now.month(), now.day(), weekday),
            should_end: false,
            action: "date",
        });
    }
    None
}

async fn match_volume(norm: &str) -> Option<FastPathOutcome> {
    if norm.chars().count() > 16 {
        return None;
    }

    // Mute
    if matches!(norm, "静音" | "关闭声音" | "声音关掉" | "音量调到0" | "音量调到零") {
        let _ = set_volume_pct(0).await;
        return Some(FastPathOutcome {
            reply: String::new(),
            should_end: true,
            action: "volume_mute",
        });
    }

    // Relative volume up / down
    const VOL_UP: &[&str] = &[
        "声音大点",
        "声音大一点",
        "声音调大",
        "声音调大点",
        "声音调大一点",
        "音量大点",
        "音量大一点",
        "音量调大",
        "音量调大点",
        "音量调大一点",
        "大声点",
        "大声一点",
        "再大声点",
        "音量加",
        "调大音量",
        "调大声音",
    ];
    if VOL_UP.contains(&norm) {
        let cur = get_volume_pct().await.unwrap_or(35);
        let next = (cur + 15).min(100);
        if set_volume_pct(next).await.is_ok() {
            return Some(FastPathOutcome {
                reply: format!("好的，音量已调到百分之{next}。"),
                should_end: false,
                action: "volume_up",
            });
        }
    }

    const VOL_DOWN: &[&str] = &[
        "声音小点",
        "声音小一点",
        "声音调小",
        "声音调小点",
        "声音调小一点",
        "音量小点",
        "音量小一点",
        "音量调小",
        "音量调小点",
        "音量调小一点",
        "小声点",
        "小声一点",
        "再小声点",
        "轻一点",
        "音量减",
        "调小音量",
        "调小声音",
    ];
    if VOL_DOWN.contains(&norm) {
        let cur = get_volume_pct().await.unwrap_or(35);
        let next = cur.saturating_sub(15).max(5);
        if set_volume_pct(next).await.is_ok() {
            return Some(FastPathOutcome {
                reply: format!("好的，音量已调到百分之{next}。"),
                should_end: false,
                action: "volume_down",
            });
        }
    }

    // Specific percentage: 音量调到50 / 声音调到百分之六十 / 音量设为30%
    if (norm.contains("音量") || norm.contains("声音"))
        && (norm.contains("调到") || norm.contains("调成") || norm.contains("设为") || norm.contains("开到"))
    {
        let after = norm
            .split("调到")
            .nth(1)
            .or_else(|| norm.split("调成").nth(1))
            .or_else(|| norm.split("设为").nth(1))
            .or_else(|| norm.split("开到").nth(1))
            .unwrap_or("");
        let cleaned = after
            .trim_start_matches("百分之")
            .trim_end_matches('%')
            .trim_end_matches("左右");
        if let Some(pct) = parse_u32_zh_or_ascii(cleaned) {
            let clamped = pct.min(100);
            if set_volume_pct(clamped).await.is_ok() {
                let reply = if clamped == 0 {
                    String::new()
                } else {
                    format!("好的，音量已调到百分之{clamped}。")
                };
                return Some(FastPathOutcome {
                    reply,
                    should_end: clamped == 0,
                    action: "volume_set",
                });
            }
        }
    }

    None
}

async fn get_volume_pct() -> Option<u32> {
    let res = run_shell("amixer sget mysoftvol 2>/dev/null").await.ok()?;
    for line in res.stdout.lines() {
        if let (Some(start), Some(end)) = (line.find('['), line.find("%]")) {
            if let Ok(v) = line[start + 1..end].parse::<u32>() {
                return Some(v);
            }
        }
    }
    None
}

async fn set_volume_pct(pct: u32) -> anyhow::Result<()> {
    let cmd = format!("amixer sset mysoftvol {pct}% >/dev/null 2>&1");
    let res = run_shell(&cmd)
        .await
        .map_err(|e| anyhow::anyhow!("amixer failed: {e}"))?;
    anyhow::ensure!(res.exit_code == 0, "amixer exited {}", res.exit_code);
    info!(volume_pct = pct, "FASTPATH volume updated");
    Ok(())
}

async fn match_timer(
    norm: &str,
    device: &Device,
    timers: &TimerManager,
) -> Option<FastPathOutcome> {
    if matches!(
        norm,
        "取消倒计时" | "取消提醒" | "取消定时" | "取消所有提醒" | "关闭倒计时"
    ) {
        let n = timers.cancel_all().await;
        let reply = if n > 0 {
            format!("好的，已取消{n}个倒计时提醒。")
        } else {
            "当前没有正在运行的倒计时。".to_string()
        };
        return Some(FastPathOutcome {
            reply,
            should_end: true,
            action: "timer_cancel",
        });
    }

    let is_timer_intent = norm.contains("提醒我")
        || norm.contains("叫我")
        || norm.contains("倒计时")
        || (norm.contains("分钟后") || norm.contains("秒后") || norm.contains("小时后"));
    if !is_timer_intent {
        return None;
    }

    let (secs, spoken_dur) = parse_duration_secs(norm)?;
    if secs == 0 || secs > 24 * 3600 {
        return None;
    }

    let label = norm
        .split("提醒我")
        .nth(1)
        .or_else(|| norm.split("叫我").nth(1))
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    timers
        .schedule(Duration::from_secs(secs), label.clone(), device.clone())
        .await;
    info!(secs, ?label, "FASTPATH timer scheduled");

    let reply = match label {
        Some(ref l) => format!("好的，{spoken_dur}后提醒你{l}。"),
        None => format!("好的，已设置{spoken_dur}倒计时。"),
    };
    Some(FastPathOutcome {
        reply,
        should_end: true,
        action: "timer_set",
    })
}

fn parse_duration_secs(norm: &str) -> Option<(u64, String)> {
    if norm.contains("半小时") || norm.contains("半个小时") {
        return Some((1800, "半小时".to_string()));
    }
    if norm.contains("一刻钟") {
        return Some((900, "15分钟".to_string()));
    }

    for (unit, mult, unit_label) in [
        ("个小时", 3600u64, "小时"),
        ("小时", 3600u64, "小时"),
        ("分钟", 60u64, "分钟"),
        ("秒钟", 1u64, "秒"),
        ("秒", 1u64, "秒"),
    ] {
        if let Some(pos) = norm.find(unit) {
            let prefix = &norm[..pos];
            if let Some(num) = extract_trailing_number(prefix) {
                return Some((num as u64 * mult, format!("{num}{unit_label}")));
            }
        }
    }
    None
}

fn extract_trailing_number(prefix: &str) -> Option<u32> {
    let chars: Vec<char> = prefix.chars().collect();
    let mut start = chars.len();
    while start > 0 {
        let c = chars[start - 1];
        if c.is_ascii_digit()
            || matches!(
                c,
                '零' | '一' | '二' | '两' | '三' | '四' | '五' | '六' | '七' | '八' | '九' | '十' | '百'
            )
        {
            start -= 1;
        } else {
            break;
        }
    }
    if start == chars.len() {
        return None;
    }
    let token: String = chars[start..].iter().collect();
    parse_u32_zh_or_ascii(&token)
}

fn parse_u32_zh_or_ascii(s: &str) -> Option<u32> {
    if s.is_empty() {
        return None;
    }
    if let Ok(v) = s.parse::<u32>() {
        return Some(v);
    }
    let mut total: u32 = 0;
    let mut current: u32 = 0;
    for ch in s.chars() {
        match ch {
            '零' => {}
            '一' => current = 1,
            '二' | '两' => current = 2,
            '三' => current = 3,
            '四' => current = 4,
            '五' => current = 5,
            '六' => current = 6,
            '七' => current = 7,
            '八' => current = 8,
            '九' => current = 9,
            '十' => {
                total += if current == 0 { 10 } else { current * 10 };
                current = 0;
            }
            '百' => {
                total += if current == 0 { 100 } else { current * 100 };
                current = 0;
            }
            _ => return None,
        }
    }
    Some(total + current)
}

#[cfg(test)]
mod tests {
    use super::{parse_duration_secs, parse_u32_zh_or_ascii};

    #[test]
    fn parses_chinese_and_ascii_numbers() {
        assert_eq!(parse_u32_zh_or_ascii("50"), Some(50));
        assert_eq!(parse_u32_zh_or_ascii("十"), Some(10));
        assert_eq!(parse_u32_zh_or_ascii("十五"), Some(15));
        assert_eq!(parse_u32_zh_or_ascii("八十"), Some(80));
        assert_eq!(parse_u32_zh_or_ascii("三十五"), Some(35));
        assert_eq!(parse_u32_zh_or_ascii("两"), Some(2));
    }

    #[test]
    fn parses_durations() {
        assert_eq!(parse_duration_secs("五分钟后提醒我关火"), Some((300, "5分钟".into())));
        assert_eq!(parse_duration_secs("10秒后提醒我"), Some((10, "10秒".into())));
        assert_eq!(parse_duration_secs("半小时后叫我"), Some((1800, "半小时".into())));
        assert_eq!(parse_duration_secs("倒计时3分钟"), Some((180, "3分钟".into())));
    }
}
