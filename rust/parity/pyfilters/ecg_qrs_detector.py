"""ecg_qrs_detector has no Python implementation of its own: the filter is openecg's
streaming detector (crate openecg-core, QrsStream) driven by
rust/crates/openvital-core/src/filters/ecg_qrs_detector.rs, and this module is that code
through the binding. What it finds is measured in the openecg repository (MIT-BIH,
NSTDB), not by comparing two implementations here."""
from openvital._builtin import bind

cfg, run = bind('ecg_qrs_detector')
