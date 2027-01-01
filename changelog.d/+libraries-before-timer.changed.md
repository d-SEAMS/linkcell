Meson makes the library builds of the host and thread team tests before
it starts the 300 s timer of `cargo-tests`, and the host tests build
theirs once instead of twice.
