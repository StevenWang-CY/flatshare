//! A drain's cut: a stop or a reload lets the requests in flight end, but ends the background ones that still run
//! `background_drain_s` into it, so that the longest agent turn does not hold it up.

use std::time::Duration;

use flatshare_proto::SloClass;
use tokio::sync::watch;

use crate::answer::Answer;
use crate::types::Outcome;

#[derive(Debug)]
pub(crate) struct Drain {
    cut: watch::Sender<bool>,
    /// `background_drain_s`.
    pub grace: Duration,
}

impl Drain {
    pub fn new(grace: Duration) -> Self {
        Self {
            cut: watch::channel(false).0,
            grace,
        }
    }

    /// The cut of a request of `class`.
    pub fn cut_for(&self, class: Option<SloClass>) -> Cut {
        let background = class == Some(SloClass::Background);
        Cut {
            cut: background.then(|| self.cut.subscribe()),
            grace: self.grace,
        }
    }

    pub fn cut(&self) {
        self.cut.send_replace(true);
    }
}

/// What one request waits on for the cut, which ends background requests only.
#[derive(Debug)]
pub(crate) struct Cut {
    cut: Option<watch::Receiver<bool>>,
    grace: Duration,
}

impl Cut {
    /// Completes at the cut; never for a request it does not end.
    pub async fn passed(&mut self) {
        match &mut self.cut {
            Some(cut) => {
                let _ = cut.wait_for(|cut| *cut).await;
            }
            None => std::future::pending().await,
        }
    }

    /// Why the cut ended the request.
    pub fn message(&self) -> String {
        format!(
            "the gateway is stopping or reloading: background requests end {}s into its drain (background_drain_s); \
             send the request again",
            self.grace.as_secs_f64()
        )
    }

    /// The answer to a request that had no response yet.
    pub fn answer(&self) -> Answer {
        Answer::unavailable("draining", Outcome::Drained, self.message())
    }
}
