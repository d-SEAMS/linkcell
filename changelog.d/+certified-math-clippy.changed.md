Replace the `f64::powf(0.25)` heuristic in `default_edge` with exact IEEE-754 `.sqrt().sqrt()` and enforce `disallowed-methods` in `clippy.toml` against host `f64` elementary math in production code.
