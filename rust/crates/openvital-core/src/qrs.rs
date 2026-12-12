//! QRS detection, QRS width and the rule-based AFib decision: openecg's own code
//! (crate openecg-core, the one implementation the Python package openecg uses too).

pub use openecg_core::{detect_qrs, detect_qrs_opt, is_afib, measure_qrs_widths};
