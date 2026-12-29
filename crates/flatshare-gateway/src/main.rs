//! `flatshare-gateway --config <file>`: serves until SIGTERM or SIGINT, then drains and exits 0. SIGHUP reloads
//! ([`flatshare_gateway::handover`]). It takes the listening sockets that systemd passes (`LISTEN_FDS`) instead of
//! binding new ones, and tells systemd when it is about to serve. A configuration error exits 2; a listener that cannot
//! bind, or an inherited socket that no listener names, exits 1.

use std::io;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;
use flatshare_gateway::config::{LogFormat, LogLevel};
use flatshare_gateway::handover::{self, Signals};
use flatshare_gateway::{Config, Inherited, Server};
use tracing_subscriber::filter::LevelFilter;

#[derive(Debug, Parser)]
#[command(
    version,
    about = "Flatshare gateway: the serving control plane in front of vLLM"
)]
struct Args {
    /// The configuration file (TOML).
    #[arg(long)]
    config: PathBuf,
    /// Stop on SIGHUP. A gateway owned by a single talk must never spawn a successor.
    #[arg(long)]
    no_reload: bool,
}

fn main() -> ExitCode {
    let args = Args::parse();
    let config = match Config::load(&args.config) {
        Ok(config) => config,
        Err(err) => {
            eprintln!("flatshare-gateway: {err}");
            return ExitCode::from(2);
        }
    };
    init_logging(config.log_format, config.log_level);
    match run(config, args.no_reload) {
        Ok(()) => ExitCode::SUCCESS,
        Err((what, err)) => {
            tracing::error!(error = %err, "{what}");
            ExitCode::FAILURE
        }
    }
}

/// Runs the gateway to its end, or says what failed and why.
fn run(config: Config, no_reload: bool) -> Result<(), (&'static str, io::Error)> {
    let failed = |what| move |err| (what, err);
    // Before the runtime's threads: reading LISTEN_FDS removes it from the environment.
    let inherited = Inherited::from_env().map_err(failed("cannot take the inherited sockets"))?;
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(failed("cannot start the runtime"))?;
    runtime.block_on(async {
        // Signal handlers go in before anything binds, so an early SIGTERM still drains.
        let signals = Signals::install().map_err(failed("cannot install signal handlers"))?;
        let server = Server::bind(config, inherited)
            .await
            .map_err(failed("cannot listen"))?;
        if no_reload {
            handover::ready(&server).await;
            server.run(signals.until_exit()).await;
            return Ok(());
        }
        let listeners = server
            .listener_fds()
            .map_err(failed("cannot keep the listening sockets for a reload"))?;
        handover::ready(&server).await;
        let stopped = handover::until_stopped(signals, listeners, server.ledger());
        server.run(stopped).await;
        Ok(())
    })
}

fn init_logging(format: LogFormat, level: LogLevel) {
    let level = match level {
        LogLevel::Error => LevelFilter::ERROR,
        LogLevel::Warn => LevelFilter::WARN,
        LogLevel::Info => LevelFilter::INFO,
        LogLevel::Debug => LevelFilter::DEBUG,
        LogLevel::Trace => LevelFilter::TRACE,
    };
    let builder = tracing_subscriber::fmt().with_max_level(level);
    match format {
        LogFormat::Text => builder.init(),
        LogFormat::Json => builder.json().flatten_event(true).init(),
    }
}
