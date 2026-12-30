//! JSON-over-Unix-socket protocol for the empyrean daemon.
//!
//! Each message is a single line of JSON (newline-delimited).
//! The daemon reads one [`Request`], executes it, and writes one [`Response`].

use serde::{Deserialize, Serialize};

/// A request from the CLI client to the daemon.
#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "command", rename_all = "snake_case")]
pub enum Request {
    /// Propagate orbits to a target epoch.
    Propagate {
        object_ids: Option<Vec<String>>,
        input_path: Option<String>,
        epoch: f64,
        force_model: String,
        uncertainty_method: String,
        /// The method's samples and seed, the integrator tolerance and the
        /// excluded perturbers; absent from an older client's request.
        #[serde(default)]
        flight: crate::commands::engine_args::FlightArgs,
        /// Dense output through close approaches.
        #[serde(default)]
        dense: crate::commands::engine_args::DenseArgs,
        out_dir: String,
        format: String,
    },
    /// Generate predicted ephemeris.
    Ephemeris {
        object_ids: Option<Vec<String>>,
        input_path: Option<String>,
        observers: Vec<String>,
        epoch: f64,
        force_model: String,
        /// The uncertainty method of the sky covariance; an older client
        /// carries none, and the method is then first-order.
        #[serde(default = "first_order")]
        uncertainty_method: String,
        /// The method's samples and seed, the integrator tolerance and the
        /// excluded perturbers.
        #[serde(default)]
        flight: crate::commands::engine_args::FlightArgs,
        out_dir: String,
        format: String,
    },
    /// Determine orbits from ADES observations.
    Determine {
        ades_path: String,
        force_model: String,
        max_iterations: u32,
        out_dir: String,
        format: String,
    },
    /// Check if the daemon is alive.
    Ping,
    /// Shut down the daemon.
    Shutdown,
}

fn first_order() -> String {
    "first-order".to_string()
}

/// A response from the daemon to the CLI client.
#[derive(Debug, Serialize, Deserialize)]
pub struct Response {
    /// Whether the request succeeded.
    pub success: bool,
    /// Human-readable summary (printed to stderr by the client).
    pub message: String,
    /// Error detail (only when `success == false`).
    pub error: Option<String>,
    /// The exit code the command exits with: `0` every item delivered, `3` a
    /// partial batch, `4` none delivered, the in-process command's contract.
    /// A reply from an older daemon carries none and reads as `0`.
    #[serde(default)]
    pub exit_code: i32,
}

impl Response {
    pub fn ok(message: impl Into<String>) -> Self {
        Self {
            success: true,
            message: message.into(),
            error: None,
            exit_code: 0,
        }
    }

    /// A reply for a batch that ran: the message is the report, the exit code
    /// is the batch's verdict.
    pub fn batch(message: impl Into<String>, exit_code: i32) -> Self {
        Self {
            success: true,
            message: message.into(),
            error: None,
            exit_code,
        }
    }

    pub fn err(message: impl Into<String>, error: impl Into<String>) -> Self {
        Self {
            success: false,
            message: message.into(),
            error: Some(error.into()),
            exit_code: 1,
        }
    }
}

/// Default socket path: `~/.empyrean/empyrean.sock`.
pub fn default_socket_path() -> std::path::PathBuf {
    dirs_socket_path().unwrap_or_else(|| std::path::PathBuf::from("/tmp/empyrean.sock"))
}

fn dirs_socket_path() -> Option<std::path::PathBuf> {
    let home = std::env::var("HOME").ok()?;
    Some(
        std::path::PathBuf::from(home)
            .join(".empyrean")
            .join("empyrean.sock"),
    )
}

/// PID file path: `~/.empyrean/empyrean.pid`.
pub fn default_pid_path() -> std::path::PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
    std::path::PathBuf::from(home)
        .join(".empyrean")
        .join("empyrean.pid")
}
