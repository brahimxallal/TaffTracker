//! TaffTracker tracking core in Rust.
//!
//! Pure, allocation-free per frame, and hardware-independent: every stage
//! after inference lives here so it can be unit-tested and benchmarked on any
//! machine. See `rust/DESIGN-RUST.md` for the maths and the latency budget.

#![forbid(unsafe_code)]
// Index loops over small fixed arrays mirror the maths (models i, j; box sides k).
#![allow(clippy::needless_range_loop)]
#![warn(missing_debug_implementations)]

pub mod assoc;
pub mod auto_ctl;
pub mod autocal;
pub mod camera;
pub mod gimbal;
pub mod imm;
pub mod one_euro;
pub mod pipeline;
pub mod pose;
pub mod protocol;
pub mod sim;
pub mod smoothing;
pub mod types;
pub mod yolo;

pub use pipeline::{StepOutput, TrackerConfig, TrackerCore};
