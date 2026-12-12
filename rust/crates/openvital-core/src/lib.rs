//! openvital core: signal helpers and filters, without any global state.
//! Every filter that carries values across calls takes them in a state struct, so one
//! process can serve any number of beds.
pub mod api;
pub mod dsp;
pub mod filters;
pub mod nn;
pub mod out;
pub mod qrs;
pub mod stream;
pub mod vital;
