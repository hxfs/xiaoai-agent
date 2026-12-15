use std::sync::Arc;

use anyhow::Context;
use reqwest::Client;
use serde_json::{json, Value};
use url::Url;

use crate::config::{timeout_duration, AppConfig, WeatherConfig};

#[derive(Clone)]
pub struct WeatherService {
    config: Arc<AppConfig>,
    client: Client,
}

impl WeatherService {
    pub fn new(config: Arc<AppConfig>) -> Self {
        Self {
            config,
            client: Client::new(),
        }
    }

    pub async fn get_weather(&self, location: &str) -> Value {
        match self.get_weather_inner(location.trim()).await {
            Ok(value) => value,
            Err(err) => json!({"error": err.to_string()}),
        }
    }

    async fn get_weather_inner(&self, requested_location: &str) -> anyhow::Result<Value> {
        let settings = &self.config.agent.weather;
        let qweather_url = settings.qweather_url.trim();
        anyhow::ensure!(
            !qweather_url.is_empty(),
            "agent.weather.qweather_url is empty"
        );

        if qweather_url.eq_ignore_ascii_case("open-meteo") {
            return self
                .get_open_meteo_weather(requested_location, settings)
                .await;
        }

        let (location, label) = if requested_location.is_empty() {
            self.auto_ip_location(settings).await.unwrap_or_else(|err| {
                (
                    settings.default_location.clone(),
                    format!("default location {} ({err})", settings.default_location),
                )
            })
        } else if looks_like_qweather_location(requested_location) {
            (
                requested_location.to_string(),
                requested_location.to_string(),
            )
        } else {
            self.lookup_city(settings, requested_location)
                .await
                .unwrap_or_else(|err| {
                    (
                        requested_location.to_string(),
                        format!("{requested_location} ({err})"),
                    )
                })
        };

        let mut url = Url::parse(qweather_url)?;
        replace_query_pairs(&mut url, &[("location", &location)]);
        let data = self.fetch_json(url, settings).await?;
        Ok(summarize_daily_weather(&data, &label))
    }

    async fn get_open_meteo_weather(
        &self,
        requested_location: &str,
        settings: &WeatherConfig,
    ) -> anyhow::Result<Value> {
        let target = if !requested_location.is_empty() {
            requested_location.to_string()
        } else if !settings.default_location.trim().is_empty() {
            settings.default_location.trim().to_string()
        } else {
            String::new()
        };

        let (lat, lon, label) = if let Some((lat, lon)) = parse_lat_lon(&target) {
            (lat, lon, target.clone())
        } else if !target.is_empty() {
            self.geocode_open_meteo(&target, settings).await?
        } else {
            let (coords, ip_label) = self.auto_ip_location(settings).await?;
            let (lon, lat) = parse_lon_lat(&coords)
                .context("failed to parse IP location coordinates")?;
            (lat, lon, ip_label)
        };

        let tz = if self.config.agent.timezone.trim().is_empty() {
            "Asia/Shanghai"
        } else {
            self.config.agent.timezone.trim()
        };
        let url = Url::parse_with_params(
            "https://api.open-meteo.com/v1/forecast",
            &[
                ("latitude", format!("{lat:.4}")),
                ("longitude", format!("{lon:.4}")),
                (
                    "current",
                    "temperature_2m,relative_humidity_2m,apparent_temperature,weather_code,wind_speed_10m"
                        .to_string(),
                ),
                (
                    "daily",
                    "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max"
                        .to_string(),
                ),
                ("timezone", tz.to_string()),
                ("forecast_days", "3".to_string()),
            ],
        )?;
        let data = self.fetch_json(url, settings).await?;
        Ok(summarize_open_meteo_weather(&data, &label))
    }

    async fn geocode_open_meteo(
        &self,
        city: &str,
        settings: &WeatherConfig,
    ) -> anyhow::Result<(f64, f64, String)> {
        let trimmed = city.trim();
        let stripped = trimmed.trim_end_matches(['市', '区', '县']);
        let candidates: Vec<&str> = if !stripped.is_empty() && stripped != trimmed {
            vec![trimmed, stripped]
        } else {
            vec![trimmed]
        };

        for query in candidates {
            let url = Url::parse_with_params(
                "https://geocoding-api.open-meteo.com/v1/search",
                &[
                    ("name", query),
                    ("count", "1"),
                    ("language", "zh"),
                    ("format", "json"),
                ],
            )?;
            let data = self.fetch_json(url, settings).await?;
            if let Some(item) = data
                .get("results")
                .and_then(Value::as_array)
                .and_then(|items| items.first())
            {
                let lat = item
                    .get("latitude")
                    .and_then(Value::as_f64)
                    .context("Open-Meteo geocoding missing latitude")?;
                let lon = item
                    .get("longitude")
                    .and_then(Value::as_f64)
                    .context("Open-Meteo geocoding missing longitude")?;
                let label = ["name", "admin1"]
                    .iter()
                    .filter_map(|k| item.get(k).and_then(Value::as_str))
                    .filter(|s| !s.is_empty())
                    .collect::<Vec<_>>()
                    .join(" ");
                return Ok((lat, lon, if label.is_empty() { query.to_string() } else { label }));
            }
        }
        anyhow::bail!("Open-Meteo could not find city: {trimmed}")
    }

    async fn auto_ip_location(&self, settings: &WeatherConfig) -> anyhow::Result<(String, String)> {
        let data = self
            .client
            .get(&settings.ip_lookup_url)
            .timeout(timeout_duration(settings.timeout_s))
            .send()
            .await?
            .error_for_status()?
            .json::<Value>()
            .await?;
        let latitude = data
            .get("latitude")
            .or_else(|| data.get("lat"))
            .and_then(Value::as_f64);
        let longitude = data
            .get("longitude")
            .or_else(|| data.get("lon"))
            .and_then(Value::as_f64);
        let (Some(lat), Some(lon)) = (latitude, longitude) else {
            anyhow::bail!("IP location response does not contain latitude/longitude");
        };
        let label = [
            data.get("city").and_then(Value::as_str),
            data.get("region")
                .or_else(|| data.get("regionName"))
                .and_then(Value::as_str),
            data.get("country_name")
                .or_else(|| data.get("country"))
                .and_then(Value::as_str),
        ]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>()
        .join(" ");
        Ok((format!("{lon:.4},{lat:.4}"), label))
    }

    async fn lookup_city(
        &self,
        settings: &WeatherConfig,
        location: &str,
    ) -> anyhow::Result<(String, String)> {
        let mut url = Url::parse(&settings.qweather_url)?;
        url.set_path("/geo/v2/city/lookup");
        replace_query_pairs(&mut url, &[("location", location), ("number", "1")]);
        let data = self.fetch_json(url, settings).await?;
        let item = data
            .get("location")
            .and_then(Value::as_array)
            .and_then(|items| items.first())
            .context("QWeather city lookup returned no candidates")?;
        let resolved = item
            .get("id")
            .and_then(Value::as_str)
            .map(ToString::to_string)
            .or_else(|| {
                let lon = item.get("lon")?.as_str()?;
                let lat = item.get("lat")?.as_str()?;
                Some(format!("{lon},{lat}"))
            })
            .context("QWeather city lookup candidate has no id or coordinates")?;
        let label = ["name", "adm2", "adm1", "country"]
            .iter()
            .filter_map(|key| item.get(key).and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join(" ");
        Ok((resolved, label))
    }

    async fn fetch_json(&self, url: Url, settings: &WeatherConfig) -> anyhow::Result<Value> {
        let response = self
            .client
            .get(url)
            .timeout(timeout_duration(settings.timeout_s))
            .send()
            .await?;
        let status = response.status();
        let text = response.text().await?;
        anyhow::ensure!(
            status.is_success(),
            "QWeather HTTP {status}: {}",
            preview(&text)
        );
        serde_json::from_str(&text)
            .with_context(|| format!("QWeather returned non-JSON body: {}", preview(&text)))
    }
}

fn looks_like_qweather_location(location: &str) -> bool {
    location.contains(',') || location.chars().all(|ch| ch.is_ascii_digit())
}

fn replace_query_pairs(url: &mut Url, replacements: &[(&str, &str)]) {
    let mut pairs = url
        .query_pairs()
        .filter(|(key, _)| !replacements.iter().any(|(name, _)| key == *name))
        .map(|(key, value)| (key.into_owned(), value.into_owned()))
        .collect::<Vec<_>>();
    pairs.extend(
        replacements
            .iter()
            .map(|(key, value)| ((*key).to_string(), (*value).to_string())),
    );
    url.set_query(None);
    url.query_pairs_mut().extend_pairs(pairs);
}

fn preview(text: &str) -> String {
    const MAX_CHARS: usize = 240;
    let mut value = text.chars().take(MAX_CHARS).collect::<String>();
    if text.chars().count() > MAX_CHARS {
        value.push_str("...");
    }
    value
}

fn summarize_daily_weather(data: &Value, label: &str) -> Value {
    let Some(daily) = data.get("daily").and_then(Value::as_array) else {
        return json!({"location": label, "raw": data});
    };
    let forecast = daily
        .iter()
        .take(3)
        .map(|item| {
            json!({
                "date": item.get("fxDate"),
                "day": item.get("textDay"),
                "night": item.get("textNight"),
                "temp_min_c": item.get("tempMin"),
                "temp_max_c": item.get("tempMax"),
                "humidity": item.get("humidity"),
                "wind": item.get("windDirDay"),
                "wind_scale": item.get("windScaleDay"),
            })
        })
        .collect::<Vec<_>>();
    json!({
        "location": label,
        "qweather_code": data.get("code"),
        "updated_at": data.get("updateTime"),
        "forecast": forecast,
    })
}

fn parse_lat_lon(s: &str) -> Option<(f64, f64)> {
    let (a, b) = s.split_once(',')?;
    let lat: f64 = a.trim().parse().ok()?;
    let lon: f64 = b.trim().parse().ok()?;
    if (-90.0..=90.0).contains(&lat) && (-180.0..=180.0).contains(&lon) {
        Some((lat, lon))
    } else {
        None
    }
}

fn parse_lon_lat(s: &str) -> Option<(f64, f64)> {
    let (a, b) = s.split_once(',')?;
    let lon: f64 = a.trim().parse().ok()?;
    let lat: f64 = b.trim().parse().ok()?;
    if (-90.0..=90.0).contains(&lat) && (-180.0..=180.0).contains(&lon) {
        Some((lon, lat))
    } else {
        None
    }
}

fn wmo_code_to_zh(code: i64) -> &'static str {
    match code {
        0 => "晴",
        1 => "大部晴朗",
        2 => "多云",
        3 => "阴",
        45 | 48 => "雾",
        51 | 53 | 55 => "毛毛雨",
        56 | 57 => "冻毛毛雨",
        61 => "小雨",
        63 => "中雨",
        65 => "大雨",
        66 | 67 => "冻雨",
        71 => "小雪",
        73 => "中雪",
        75 => "大雪",
        77 => "雪粒",
        80 => "小阵雨",
        81 => "阵雨",
        82 => "强阵雨",
        85 | 86 => "阵雪",
        95 => "雷阵雨",
        96 | 99 => "雷阵雨伴冰雹",
        _ => "未知天气",
    }
}

fn summarize_open_meteo_weather(data: &Value, label: &str) -> Value {
    let current = data.get("current").map(|c| {
        let code = c.get("weather_code").and_then(Value::as_i64).unwrap_or(-1);
        json!({
            "time": c.get("time"),
            "weather": wmo_code_to_zh(code),
            "temp_c": c.get("temperature_2m"),
            "feels_like_c": c.get("apparent_temperature"),
            "humidity_pct": c.get("relative_humidity_2m"),
            "wind_kmh": c.get("wind_speed_10m"),
        })
    });

    let mut forecast = Vec::new();
    if let Some(daily) = data.get("daily") {
        let dates = daily.get("time").and_then(Value::as_array);
        let codes = daily.get("weather_code").and_then(Value::as_array);
        let maxs = daily.get("temperature_2m_max").and_then(Value::as_array);
        let mins = daily.get("temperature_2m_min").and_then(Value::as_array);
        let rains = daily
            .get("precipitation_probability_max")
            .and_then(Value::as_array);
        if let Some(dates) = dates {
            for i in 0..dates.len().min(3) {
                let code = codes
                    .and_then(|a| a.get(i))
                    .and_then(Value::as_i64)
                    .unwrap_or(-1);
                forecast.push(json!({
                    "date": dates.get(i),
                    "weather": wmo_code_to_zh(code),
                    "temp_min_c": mins.and_then(|a| a.get(i)),
                    "temp_max_c": maxs.and_then(|a| a.get(i)),
                    "rain_prob_pct": rains.and_then(|a| a.get(i)),
                }));
            }
        }
    }

    json!({
        "location": label,
        "provider": "open-meteo",
        "current": current,
        "forecast": forecast,
    })
}
