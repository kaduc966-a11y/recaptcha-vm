//! One wreq/BoringSSL client per solve, driven by the selected browser profile.
//!
//! The wreq emulation supplies the TLS/HTTP2 fingerprint (Chrome149 for the cfsolve
//! profiles, Chrome120 for the legacy profile). Its built-in header defaults are cleared so
//! every request carries the selected profile's exact UA / UA-CH / locale instead of a
//! mismatched preset.

use std::sync::Arc;
use std::time::Duration;

use anyhow::{bail, Context as _, Result};
use wreq::cookie::Jar;
use wreq::Client;
use wreq::IntoEmulation;

use crate::window::profile::Profile;

pub struct Transport {
    pub client: Client,
    pub jar: Arc<Jar>,
    pub user_agent: String,
    pub sec_ch_ua: String,
    pub sec_ch_ua_mobile: String,
    pub sec_ch_ua_platform: String,
    pub accept_language: String,
}

fn emulation_for(name: &str) -> Result<wreq_util::Profile> {
    match name.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "chrome149" | "chrome_149" => Ok(wreq_util::Profile::Chrome149),
        "chrome148" | "chrome_148" => Ok(wreq_util::Profile::Chrome148),
        "chrome147" | "chrome_147" => Ok(wreq_util::Profile::Chrome147),
        "chrome146" | "chrome_146" => Ok(wreq_util::Profile::Chrome146),
        "chrome145" | "chrome_145" => Ok(wreq_util::Profile::Chrome145),
        "chrome144" | "chrome_144" => Ok(wreq_util::Profile::Chrome144),
        "chrome131" | "chrome_131" => Ok(wreq_util::Profile::Chrome131),
        "chrome120" | "chrome_120" => Ok(wreq_util::Profile::Chrome120),
        other => bail!("profile transport.impersonate unsupported: {other}"),
    }
}

impl Transport {
    pub fn build_with_proxy(profile: &Profile, proxy: Option<&str>) -> Result<Self> {
        let jar = Arc::new(Jar::default());
        let mut emulation = emulation_for(&profile.transport.impersonate)?.into_emulation();
        // We supply the profile's headers per request; never let a preset override them.
        emulation.headers.clear();
        emulation.orig_headers = wreq::header::OrigHeaderMap::new();

        let mut builder = Client::builder()
            .emulation(emulation)
            .cookie_provider(jar.clone())
            .timeout(Duration::from_secs(30));
        if let Some(proxy) = proxy {
            let parsed = wreq::Proxy::all(proxy)
                .with_context(|| format!("proxy spec invalid: {proxy}"))?;
            builder = builder.proxy(parsed);
        }
        let client = builder.build().context("wreq Client build (BoringSSL backend)")?;
        Ok(Transport {
            client,
            jar,
            user_agent: profile.transport.user_agent.clone(),
            sec_ch_ua: profile.transport.sec_ch_ua.clone(),
            sec_ch_ua_mobile: profile.transport.sec_ch_ua_mobile.clone(),
            sec_ch_ua_platform: profile.transport.sec_ch_ua_platform.clone(),
            accept_language: profile.transport.accept_language.clone(),
        })
    }
}
