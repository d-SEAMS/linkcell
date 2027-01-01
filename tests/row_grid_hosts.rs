#![cfg(all(feature = "capi", target_os = "linux"))]
//! The row grid from a C host and a C++ host.
//!
//! `tests/row_grid.c` compiles against the headers alone and loads the
//! shared library at run time, which is how a host without a Rust
//! toolchain uses linkcell. `tests/row_grid.cpp` uses the C++ wrapper of
//! `linkcell.hpp` and links the library. Both compare every row with the
//! pair list and exit non-zero on a difference.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Once, OnceLock};

fn run(cmd: &mut Command) -> String {
    let shown = format!("{cmd:?}");
    let output = cmd
        .output()
        .unwrap_or_else(|err| panic!("failed to start {shown}: {err}"));
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    if !output.status.success() {
        panic!(
            "command failed ({})\n{shown}\nstdout:\n{stdout}\nstderr:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stderr),
        );
    }
    stdout
}

fn host_triple() -> String {
    let output = Command::new("rustc")
        .args(["-vV"])
        .output()
        .expect("rustc -vV");
    let text = String::from_utf8_lossy(&output.stdout);
    text.lines()
        .find_map(|line| line.strip_prefix("host: "))
        .expect("rustc -vV host")
        .to_string()
}

fn compiler(cpp: bool) -> cc::Tool {
    let host = host_triple();
    // cc::Build reads Cargo build-script variables, which an integration
    // test does not have.
    static CLEAR_CARGO_BUILD_ENV: std::sync::Once = std::sync::Once::new();
    CLEAR_CARGO_BUILD_ENV.call_once(|| {
        std::env::remove_var("TARGET");
        std::env::remove_var("HOST");
        std::env::remove_var("OPT_LEVEL");
    });
    let mut build = cc::Build::new();
    build
        .cargo_metadata(false)
        .cpp(cpp)
        .opt_level(1)
        .debug(false)
        .host(&host)
        .target(&host);
    if cpp {
        build.std("c++17");
    } else {
        build.std("c11");
    }
    build.get_compiler()
}

#[derive(Clone)]
struct HostLib {
    shared: PathBuf,
    dir: PathBuf,
}

/// The linkcell cdylib for this test, built once.
///
/// The path comes from Cargo's `compiler-artifact` message. No other
/// `liblinkcell.so` on disk is consulted.
fn host_lib() -> HostLib {
    static BUILD: Once = Once::new();
    static LIB: OnceLock<HostLib> = OnceLock::new();
    BUILD.call_once(|| {
        let shared = cdylib_from_messages(&cargo_lib_messages());
        let dir = shared
            .parent()
            .unwrap_or_else(|| panic!("linkcell cdylib has no directory: {}", shared.display()))
            .to_path_buf();
        LIB.set(HostLib { shared, dir })
            .unwrap_or_else(|_| panic!("linkcell cdylib was built twice"));
    });
    LIB.get().expect("linkcell cdylib build").clone()
}

/// Whether this binary was compiled with Cargo's release profile.
///
/// `build.rs` copies the `PROFILE` variable Cargo sets for the build
/// script into `LINKCELL_PROFILE`. Cargo sets `PROFILE` to `debug` or
/// `release` for the compilation that produced this binary, and the value
/// is fixed when the binary is compiled. The executable path is irrelevant
/// to the decision. `debug_assertions` and `opt-level` are independent
/// profile settings, so the recorded `PROFILE` is the signal.
fn profile_is_release() -> bool {
    env!("LINKCELL_PROFILE") == "release"
}

fn cargo_build_command() -> Command {
    let mut features = vec!["capi"];
    if cfg!(feature = "parallel") {
        features.push("parallel");
    }
    if cfg!(feature = "request") {
        features.push("request");
    }
    let mut cmd = Command::new(env!("CARGO"));
    cmd.args([
        "build",
        "--lib",
        "--locked",
        "--no-default-features",
        "--features",
    ])
    .arg(features.join(","))
    .arg("--message-format=json-render-diagnostics")
    .arg("--manifest-path")
    .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml"));
    if profile_is_release() {
        cmd.arg("--release");
    }
    cmd
}

fn cargo_lib_messages() -> String {
    run(&mut cargo_build_command())
}

fn cdylib_from_messages(stdout: &str) -> PathBuf {
    let path = cdylib_artifact(stdout);
    if !path.is_file() {
        panic!("linkcell cdylib is missing: {}", path.display());
    }
    path
}

fn cdylib_artifact(stdout: &str) -> PathBuf {
    let mut found = None;
    for line in stdout.lines() {
        let line = line.trim();
        if !line.starts_with('{') {
            continue;
        }
        let value = Json::parse(line)
            .unwrap_or_else(|err| panic!("cargo message is not JSON ({err}): {line}"));
        if let Some(path) = linkcell_cdylib(&value) {
            found = Some(path);
        }
    }
    found.unwrap_or_else(|| panic!("cargo produced no linkcell cdylib artifact"))
}

fn linkcell_cdylib(value: &Json) -> Option<PathBuf> {
    if value.get("reason").and_then(Json::as_str) != Some("compiler-artifact") {
        return None;
    }
    let target = value.get("target")?;
    if target.get("name").and_then(Json::as_str) != Some("linkcell") {
        return None;
    }
    let types = target.get("crate_types")?.as_array()?;
    if !types.iter().any(|kind| kind.as_str() == Some("cdylib")) {
        return None;
    }
    let names = value.get("filenames")?.as_array()?;
    cdylib_filename(names)
}

/// Prefer `target/<profile>/liblinkcell.so` among the `.so` files Cargo listed.
fn cdylib_filename(names: &[Json]) -> Option<PathBuf> {
    let mut fallback = None;
    for name in names {
        let Some(text) = name.as_str() else {
            continue;
        };
        if !text.ends_with(".so") {
            continue;
        }
        let path = PathBuf::from(text);
        let in_profile_dir = path
            .file_name()
            .is_some_and(|file| file == "liblinkcell.so")
            && path.parent().is_some_and(|dir| {
                matches!(
                    dir.file_name().and_then(|name| name.to_str()),
                    Some("debug" | "release")
                )
            });
        if in_profile_dir {
            return Some(path);
        }
        if fallback.is_none() {
            fallback = Some(path);
        }
    }
    fallback
}

enum Json {
    Null,
    Bool,
    Number,
    String(String),
    Array(Vec<Json>),
    Object(Vec<(String, Json)>),
}

impl Json {
    fn parse(input: &str) -> Result<Self, String> {
        let mut parser = Parser {
            chars: input.chars().peekable(),
        };
        let value = parser.value()?;
        parser.skip();
        if parser.chars.peek().is_some() {
            return Err("trailing input".into());
        }
        Ok(value)
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Json::String(text) => Some(text),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&[Json]> {
        match self {
            Json::Array(items) => Some(items),
            _ => None,
        }
    }

    fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Object(fields) => fields
                .iter()
                .find(|(name, _)| name == key)
                .map(|(_, value)| value),
            _ => None,
        }
    }
}

struct Parser<'a> {
    chars: std::iter::Peekable<std::str::Chars<'a>>,
}

impl Parser<'_> {
    fn skip(&mut self) {
        while self.chars.peek().is_some_and(|c| c.is_ascii_whitespace()) {
            self.chars.next();
        }
    }

    fn bump(&mut self) -> Option<char> {
        self.chars.next()
    }

    fn value(&mut self) -> Result<Json, String> {
        self.skip();
        match self.bump() {
            None => Err("unexpected end".into()),
            Some('"') => Ok(Json::String(self.string_body()?)),
            Some('[') => self.array_body(),
            Some('{') => self.object_body(),
            Some('n') => {
                self.literal("ull")?;
                Ok(Json::Null)
            }
            Some('t') => {
                self.literal("rue")?;
                Ok(Json::Bool)
            }
            Some('f') => {
                self.literal("alse")?;
                Ok(Json::Bool)
            }
            Some(c @ ('-' | '0'..='9')) => self.number(c),
            Some(_) => Err("unexpected value".into()),
        }
    }

    fn literal(&mut self, rest: &str) -> Result<(), String> {
        for want in rest.chars() {
            if self.bump() != Some(want) {
                return Err("bad literal".into());
            }
        }
        Ok(())
    }

    fn number(&mut self, first: char) -> Result<Json, String> {
        if first == '-' {
            let Some(digit) = self.bump() else {
                return Err("bad number".into());
            };
            self.integer(digit)?;
        } else {
            self.integer(first)?;
        }
        if self.chars.peek().copied() == Some('.') {
            self.bump();
            self.digits()?;
        }
        if matches!(self.chars.peek().copied(), Some('e' | 'E')) {
            self.bump();
            if matches!(self.chars.peek().copied(), Some('+' | '-')) {
                self.bump();
            }
            self.digits()?;
        }
        if self.chars.peek().copied() == Some('.') {
            return Err("bad number".into());
        }
        Ok(Json::Number)
    }

    fn integer(&mut self, first: char) -> Result<(), String> {
        if !first.is_ascii_digit() {
            return Err("bad number".into());
        }
        if first != '0' {
            self.skip_digits();
            return Ok(());
        }
        if self.chars.peek().is_some_and(|c| c.is_ascii_digit()) {
            return Err("bad number".into());
        }
        Ok(())
    }

    fn digits(&mut self) -> Result<(), String> {
        let Some(first) = self.bump() else {
            return Err("bad number".into());
        };
        if !first.is_ascii_digit() {
            return Err("bad number".into());
        }
        self.skip_digits();
        Ok(())
    }

    fn skip_digits(&mut self) {
        while self.chars.peek().is_some_and(|c| c.is_ascii_digit()) {
            self.bump();
        }
    }

    fn string_body(&mut self) -> Result<String, String> {
        let mut out = String::new();
        loop {
            match self.bump() {
                None => return Err("unterminated string".into()),
                Some('"') => return Ok(out),
                Some('\\') => out.push(self.escape()?),
                Some(c) => out.push(c),
            }
        }
    }

    fn escape(&mut self) -> Result<char, String> {
        match self.bump() {
            Some(c @ ('"' | '\\' | '/')) => Ok(c),
            Some('b') => Ok('\u{0008}'),
            Some('f') => Ok('\u{000c}'),
            Some('n') => Ok('\n'),
            Some('r') => Ok('\r'),
            Some('t') => Ok('\t'),
            Some('u') => self.unicode_escape(),
            Some(_) => Err("bad escape".into()),
            None => Err("truncated escape".into()),
        }
    }

    fn unicode_escape(&mut self) -> Result<char, String> {
        let unit = self.utf16_unit()?;
        if (0xD800..=0xDBFF).contains(&unit) {
            if self.bump() != Some('\\') || self.bump() != Some('u') {
                return Err("lone surrogate".into());
            }
            let low = self.utf16_unit()?;
            if !(0xDC00..=0xDFFF).contains(&low) {
                return Err("lone surrogate".into());
            }
            let point = 0x10000 + (((unit - 0xD800) << 10) | (low - 0xDC00));
            return char::from_u32(point).ok_or_else(|| "bad unicode escape".to_string());
        }
        if (0xDC00..=0xDFFF).contains(&unit) {
            return Err("lone surrogate".into());
        }
        char::from_u32(unit).ok_or_else(|| "bad unicode escape".to_string())
    }

    fn utf16_unit(&mut self) -> Result<u32, String> {
        let mut unit = 0u32;
        for _ in 0..4 {
            let c = self.bump().ok_or_else(|| "truncated unicode".to_string())?;
            let dig = c
                .to_digit(16)
                .ok_or_else(|| "bad unicode escape".to_string())?;
            unit = unit * 16 + dig;
        }
        Ok(unit)
    }

    fn string_key(&mut self) -> Result<String, String> {
        self.skip();
        if self.bump() != Some('"') {
            return Err("expected string".into());
        }
        self.string_body()
    }

    fn array_body(&mut self) -> Result<Json, String> {
        let mut items = Vec::new();
        self.skip();
        if self.chars.peek() == Some(&']') {
            self.bump();
            return Ok(Json::Array(items));
        }
        loop {
            items.push(self.value()?);
            self.skip();
            match self.bump() {
                Some(',') => continue,
                Some(']') => return Ok(Json::Array(items)),
                _ => return Err("expected , or ]".into()),
            }
        }
    }

    fn object_body(&mut self) -> Result<Json, String> {
        let mut fields = Vec::new();
        self.skip();
        if self.chars.peek() == Some(&'}') {
            self.bump();
            return Ok(Json::Object(fields));
        }
        loop {
            let key = self.string_key()?;
            self.skip();
            if self.bump() != Some(':') {
                return Err("expected colon".into());
            }
            fields.push((key, self.value()?));
            self.skip();
            match self.bump() {
                Some(',') => continue,
                Some('}') => return Ok(Json::Object(fields)),
                _ => return Err("expected , or }".into()),
            }
        }
    }
}

fn scratch(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("linkcell-row-grid-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp dir");
    dir
}

/// Whether a NEEDED entry of `readelf -d` names a linkcell library.
/// An rpath can carry the checkout path.
/// That path can contain the word linkcell without a linked library.
fn needed_names_linkcell(readelf: &str) -> bool {
    readelf
        .lines()
        .any(|line| line.contains("(NEEDED)") && line.contains("linkcell"))
}

#[test]
fn an_rpath_through_linkcell_is_not_a_needed_library() {
    let rpath_only = "\
 0x0000000000000001 (NEEDED)             Shared library: [libc.so.6]\n\
 0x000000000000000f (RPATH)              Library rpath: [/work/linkcell/.pixi/envs/default/lib]\n";
    assert!(!needed_names_linkcell(rpath_only), "{rpath_only}");
    let linked = "\
 0x0000000000000001 (NEEDED)             Shared library: [liblinkcell.so]\n";
    assert!(needed_names_linkcell(linked), "{linked}");
}

#[test]
fn a_c_host_loads_the_library_and_reads_the_rows() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let lib = host_lib();
    let library = lib.shared;
    let dir = scratch("c");
    let exe = dir.join("row_grid");
    // The headers and the system loader: no linkcell library on the line.
    let mut cmd = compiler(false).to_command();
    cmd.arg("-D_DEFAULT_SOURCE")
        .arg("-I")
        .arg(root.join("include"))
        .arg(root.join("tests/row_grid.c"))
        .arg("-o")
        .arg(&exe)
        .arg("-ldl");
    run(&mut cmd);
    let needed = run(Command::new("readelf").arg("-d").arg(&exe));
    assert!(
        !needed_names_linkcell(&needed),
        "the C host must not link linkcell:\n{needed}"
    );
    let out = run(Command::new(&exe).arg(&library));
    let stamp = format!(
        "abi library=linkcell header={0}.{1}.{2} loaded={0}.{1}.{2}",
        linkcell::LC_ABI_MAJOR,
        linkcell::LC_ABI_MINOR,
        linkcell::LC_ABI_LAYOUT_REVISION
    );
    assert!(out.contains(&stamp), "{out}");
    assert!(out.contains("status=verified"), "{out}");
    assert!(out.contains("row_grid: ok"), "{out}");
    // The same host through the environment variable.
    let out = run(Command::new(&exe).env("LINKCELL_LIBRARY", &library));
    assert!(out.contains("row_grid: ok"), "{out}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Launch a host that links the cdylib.
///
/// The cdylib directory is put in front of the `LD_LIBRARY_PATH` this
/// process inherited. Cargo's test binary resolves the OpenMP runtime
/// through that path. A host that replaces the variable with the cdylib
/// directory alone cannot load the runtime, and exits before main.
fn run_linked(exe: &Path, lib: &HostLib) -> String {
    let mut cmd = Command::new(exe);
    let mut path = std::ffi::OsString::from(&lib.dir);
    if let Some(old) = std::env::var_os("LD_LIBRARY_PATH").filter(|old| !old.is_empty()) {
        path.push(":");
        path.push(old);
    }
    cmd.env("LD_LIBRARY_PATH", &path);
    run(&mut cmd)
}

#[test]
fn a_cpp_host_reads_the_rows_through_the_wrapper() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let lib = host_lib();
    let dir = scratch("cpp");
    let exe = dir.join("row_grid_cpp");
    let mut cmd = compiler(true).to_command();
    cmd.arg("-DLINKCELL_EH_STATIC")
        .arg("-I")
        .arg(root.join("include"))
        .arg(root.join("tests/row_grid.cpp"))
        .arg(root.join("src/error.cpp"))
        .arg("-o")
        .arg(&exe)
        .arg("-L")
        .arg(&lib.dir)
        .arg("-llinkcell")
        .arg(format!("-Wl,-rpath,{}", lib.dir.display()))
        .arg("-pthread");
    run(&mut cmd);
    let out = run_linked(&exe, &lib);
    assert!(out.contains("row_grid_cpp: ok"), "{out}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Compiles `body` inside a function that holds a `linkcell::RowGrid`
/// and returns the compiler's exit status and diagnostics. Nothing is
/// linked.
fn compile_visitor(tag: &str, body: &str) -> (bool, String) {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dir = scratch(tag);
    let source = dir.join("visitor.cpp");
    std::fs::write(
        &source,
        format!(
            "#include \"linkcell.hpp\"\n\
             void walk(const linkcell::RowGrid &grid) {{\n{body}\n}}\n"
        ),
    )
    .expect("write the visitor source");
    let mut cmd = compiler(true).to_command();
    cmd.arg("-fsyntax-only")
        .arg("-I")
        .arg(root.join("include"))
        .arg(&source);
    let output = cmd.output().expect("start the C++ compiler");
    let _ = std::fs::remove_dir_all(&dir);
    (
        output.status.success(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

#[test]
fn a_visitor_returns_void_or_bool_and_nothing_else() {
    for (tag, body) in [
        (
            "void",
            "grid.for_rows(0, 1, false, [](const linkcell::Row &) {});",
        ),
        (
            "bool",
            "grid.for_point(0, true, [](const linkcell::Row &) { return true; });",
        ),
    ] {
        let (ok, stderr) = compile_visitor(tag, body);
        assert!(ok, "a {tag} visitor must compile:\n{stderr}");
    }
    // An int reads as a C status, where nonzero stops, and as a bool,
    // where nonzero goes on: the wrapper refuses it.
    for (tag, body) in [
        (
            "int",
            "grid.for_rows(0, 1, false, [](const linkcell::Row &) { return 1; });",
        ),
        (
            "int32",
            "grid.for_point(0, false, [](const linkcell::Row &) -> std::int32_t { return 0; });",
        ),
    ] {
        let (ok, stderr) = compile_visitor(tag, body);
        assert!(!ok, "a visitor returning {tag} must not compile");
        assert!(
            stderr.contains("a row visitor returns void, or bool with false to stop"),
            "the refusal names the rule:\n{stderr}"
        );
    }
}

struct RemoveDir(PathBuf);

impl Drop for RemoveDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
#[should_panic(expected = "linkcell cdylib is missing")]
fn a_missing_cdylib_file_fails_without_a_fallback() {
    let dir = scratch("missing-cdylib");
    let _remove = RemoveDir(dir.clone());
    // Cargo's message about the library of the other tests, with a copy in the
    // directory that the message then names. The library itself stays in place.
    let lib = host_lib();
    let profile = dir.join(env!("LINKCELL_PROFILE"));
    std::fs::create_dir_all(&profile).expect("profile directory");
    let file = lib.shared.file_name().expect("library name");
    std::fs::copy(&lib.shared, profile.join(file)).expect("library copy");
    let named = |dir: &Path| dir.to_str().expect("UTF-8 path").to_owned();
    let stdout = cargo_lib_messages().replace(&named(&lib.dir), &named(&profile));
    let path = cdylib_artifact(&stdout);
    assert!(path.starts_with(&dir), "{}", path.display());
    assert!(path.is_file(), "{}", path.display());
    let decoy = dir.join("decoy");
    std::fs::create_dir_all(&decoy).expect("decoy directory");
    std::fs::copy(&path, decoy.join("liblinkcell.so")).expect("decoy library");
    std::fs::rename(&path, path.with_extension("held")).expect("rename cdylib");
    cdylib_from_messages(&stdout);
}

#[test]
fn json_accepts_every_string_escape() {
    let value = Json::parse(r#""\"\\\/\b\f\n\r\t\u0041""#).expect("escapes");
    assert_eq!(value.as_str(), Some("\"\\/\u{0008}\u{000c}\n\r\tA"));
}

#[test]
fn json_joins_a_surrogate_pair() {
    let value = Json::parse(r#""\uD83D\uDE00""#).expect("surrogate pair");
    assert_eq!(value.as_str(), Some("\u{1F600}"));
}

#[test]
fn json_rejects_a_lone_surrogate() {
    assert!(Json::parse(r#""\uD83D""#).is_err(), "lone high surrogate");
    assert!(Json::parse(r#""\uDE00""#).is_err(), "lone low surrogate");
    assert!(
        Json::parse(r#""\uD83D\u0041""#).is_err(),
        "high surrogate then non-surrogate"
    );
}

#[test]
fn json_rejects_malformed_numbers() {
    for input in ["-", "01", "1.2.3", "1.", ".5", "1e"] {
        assert!(Json::parse(input).is_err(), "{input}");
    }
}

#[test]
fn json_accepts_json_numbers() {
    for input in ["0", "-0.5", "12e-3"] {
        assert!(Json::parse(input).is_ok(), "{input}");
    }
}

#[test]
fn json_reads_nested_objects_and_arrays() {
    let value = Json::parse(r#"{"rows":[{"id":1,"name":"a"},{"id":2,"flags":[true,null]}]}"#)
        .expect("nested value");
    let rows = value.get("rows").and_then(Json::as_array).expect("rows");
    assert_eq!(rows.len(), 2);
    assert!(matches!(rows[0].get("id"), Some(Json::Number)));
    assert_eq!(rows[0].get("name").and_then(Json::as_str), Some("a"));
    let flags = rows[1]
        .get("flags")
        .and_then(Json::as_array)
        .expect("flags");
    assert!(matches!(flags[0], Json::Bool));
    assert!(matches!(flags[1], Json::Null));
}

fn metadata_target_directory() -> PathBuf {
    let mut cmd = Command::new(env!("CARGO"));
    cmd.args([
        "metadata",
        "--format-version",
        "1",
        "--no-deps",
        "--manifest-path",
    ])
    .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml"));
    let stdout = run(&mut cmd);
    let value = Json::parse(stdout.trim())
        .unwrap_or_else(|err| panic!("cargo metadata is not JSON ({err})"));
    let dir = value
        .get("target_directory")
        .and_then(Json::as_str)
        .unwrap_or_else(|| panic!("cargo metadata has no target_directory"));
    PathBuf::from(dir)
}

#[test]
fn the_cdylib_path_is_the_profile_library_cargo_reports() {
    let lib = host_lib();
    let target = metadata_target_directory();
    let profile = env!("LINKCELL_PROFILE");
    let build_target = std::env::var("CARGO_BUILD_TARGET").unwrap_or_default();
    let build_target = build_target.trim();
    let profile_dir = if build_target.is_empty() {
        target.join(profile)
    } else if build_target.ends_with(".json") {
        let stem = Path::new(build_target)
            .file_stem()
            .expect("CARGO_BUILD_TARGET file stem");
        target.join(stem).join(profile)
    } else {
        target.join(build_target).join(profile)
    };
    let expected = profile_dir.join("liblinkcell.so");
    println!("cdylib {}", lib.shared.display());
    assert_eq!(
        lib.shared.canonicalize().expect("cdylib"),
        expected.canonicalize().expect("profile library"),
    );
    let nested = profile_dir.join("build").join("linkcell").join(profile);
    assert!(
        !nested.exists(),
        "nested target directory {}",
        nested.display()
    );
}

/// A copy of this binary whose path contains a directory named `release`
/// keeps the profile Cargo compiled in.
#[test]
fn a_release_directory_in_the_path_keeps_the_compiled_profile() {
    if std::env::var_os("LINKCELL_PATH_PROBE").is_some() {
        let exe = std::env::current_exe().expect("test executable path");
        assert!(
            exe.ancestors()
                .any(|dir| dir.file_name().is_some_and(|name| name == "release")),
            "probe executable has no release directory: {}",
            exe.display()
        );
        let compiled = env!("LINKCELL_PROFILE");
        let selected = if profile_is_release() {
            "release"
        } else {
            "debug"
        };
        assert_eq!(selected, compiled, "{}", exe.display());
        let rendered = format!("{:?}", cargo_build_command());
        assert!(
            !rendered.contains("--target-dir"),
            "nested cargo received a target dir: {rendered}"
        );
        if compiled == "debug" {
            assert!(
                !rendered.contains("--release"),
                "a release directory selected --release: {rendered}"
            );
        } else {
            assert!(
                rendered.contains("--release"),
                "the release profile omitted --release: {rendered}"
            );
        }
        return;
    }
    let scratch_dir = scratch("profile-probe");
    let _remove = RemoveDir(scratch_dir.clone());
    let root = scratch_dir.join("release").join("probe");
    let dest = root.join("debug/build/linkcell/hash/out/row_grid_hosts");
    std::fs::create_dir_all(dest.parent().expect("probe parent")).expect("probe directory");
    let exe = std::env::current_exe().expect("test executable path");
    // Copy via a child process so this multi-threaded test binary never holds
    // a writable descriptor to `dest` across a sibling thread's fork/exec,
    // which otherwise fails execve with ETXTBSY on Linux.
    run(Command::new("cp").arg("--").arg(&exe).arg(&dest));
    let mut cmd = Command::new(&dest);
    cmd.env("LINKCELL_PATH_PROBE", "1")
        .arg("--exact")
        .arg("a_release_directory_in_the_path_keeps_the_compiled_profile");
    run(&mut cmd);
}
