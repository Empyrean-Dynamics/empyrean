//! Guard: no em dash, en dash, `AU` or tracker id in the distribution's runtime text.
//!
//! The text this library prints (error messages, warnings, CLI output, help
//! and diagnostic strings) reaches users and published reports, so it must not
//! carry U+2014, U+2013, the unit written `AU` (it is `au`), or an
//! issue-tracker id (`empyrean-` followed by an id, or a `bd ...` command).
//! This test reads the member crates' own source at test time and fails,
//! naming `file:line`, on any string literal in non-test code under
//! `src/` that holds one of them.
//!
//! Covered: every `.rs` file under `src/` of `empyrean`, `empyrean-c`,
//! `empyrean-cli`, `empyrean-py` and `empyrean-sys`, except
//! - files declared through `#[cfg(test)] mod name;` (test-only modules),
//! - items and modules gated by `#[cfg(test)]` inside a file.
//!
//! Comments are not runtime text and are ignored here (the doc surfaces are
//! covered by `empyrean-py/tests/test_public_text_guard.py`). A literal that
//! must name a crate or product (for example `empyrean-cli`) is not an id: the
//! id test needs a digit in the 3-5 character suffix, or a dotted numeric tail.
//! `AU` is flagged as a whole word only, so `"AUTO"` and identifiers pass.

use std::fs;
use std::path::{Path, PathBuf};

/// One string literal: byte range of its contents and its 1-based line.
struct Lit {
    start: usize,
    end: usize,
    line: usize,
}

/// Lex `src`: return the string literals and a copy of the source with
/// comments, string contents and char literals blanked (newlines kept), so
/// attribute and brace scanning cannot be fooled by text.
fn lex(src: &str) -> (Vec<Lit>, Vec<u8>) {
    let b = src.as_bytes();
    let n = b.len();
    let mut masked = b.to_vec();
    let mut lits = Vec::new();
    let (mut i, mut line) = (0usize, 1usize);
    let blank = |m: &mut Vec<u8>, a: usize, z: usize| {
        for c in &mut m[a..z] {
            if *c != b'\n' {
                *c = b' ';
            }
        }
    };
    while i < n {
        let c = b[i];
        if c == b'\n' {
            line += 1;
            i += 1;
        } else if b[i..].starts_with(b"//") {
            let s = i;
            while i < n && b[i] != b'\n' {
                i += 1;
            }
            blank(&mut masked, s, i);
        } else if b[i..].starts_with(b"/*") {
            let (s, mut d) = (i, 1);
            i += 2;
            while i < n && d > 0 {
                if b[i..].starts_with(b"/*") {
                    d += 1;
                    i += 2;
                } else if b[i..].starts_with(b"*/") {
                    d -= 1;
                    i += 2;
                } else {
                    if b[i] == b'\n' {
                        line += 1;
                    }
                    i += 1;
                }
            }
            blank(&mut masked, s, i);
        } else if (c == b'r' || c == b'b')
            && (i == 0 || !(b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_'))
            && raw_open(b, i).is_some()
        {
            let (hashes, body) = raw_open(b, i).unwrap();
            let mut close = vec![b'"'];
            close.extend(std::iter::repeat_n(b'#', hashes));
            let mut j = body;
            while j < n && !b[j..].starts_with(&close) {
                j += 1;
            }
            lits.push(Lit {
                start: body,
                end: j,
                line,
            });
            line += b[i..j].iter().filter(|&&x| x == b'\n').count();
            blank(&mut masked, body, j);
            i = j + close.len();
        } else if c == b'"' {
            let mut j = i + 1;
            while j < n && b[j] != b'"' {
                j += if b[j] == b'\\' { 2 } else { 1 };
            }
            lits.push(Lit {
                start: i + 1,
                end: j,
                line,
            });
            line += b[i..j].iter().filter(|&&x| x == b'\n').count();
            blank(&mut masked, i + 1, j);
            i = j + 1;
        } else if c == b'\'' {
            // Char literal ('x', '\n', '\u{..}') versus lifetime ('a).
            let mut j = i + 1;
            if j < n && b[j] == b'\\' {
                j += 2;
                while j < n && b[j] != b'\'' {
                    j += 1;
                }
            } else if j < n {
                j += src[j..].chars().next().map_or(1, char::len_utf8);
            }
            if j < n && b[j] == b'\'' {
                blank(&mut masked, i, j + 1);
                i = j + 1;
            } else {
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    (lits, masked)
}

/// If a raw string opens at `i` (`r"`, `r#"`, `br"`), return (hashes, body start).
fn raw_open(b: &[u8], i: usize) -> Option<(usize, usize)> {
    let mut j = i;
    if b[j] == b'b' {
        j += 1;
    }
    if j >= b.len() || b[j] != b'r' {
        return None;
    }
    j += 1;
    let h0 = j;
    while j < b.len() && b[j] == b'#' {
        j += 1;
    }
    (j < b.len() && b[j] == b'"').then_some((j - h0, j + 1))
}

/// Byte ranges of items gated by `#[cfg(test)]` (attribute to closing brace
/// or semicolon), found on the masked source.
fn cfg_test_ranges(masked: &[u8]) -> Vec<(usize, usize)> {
    let text = std::str::from_utf8(masked).expect("masked source stays utf-8");
    let needle = "#[cfg(test)]";
    let mut out = Vec::new();
    let mut from = 0;
    while let Some(p) = text[from..].find(needle) {
        let at = from + p;
        let mut j = at + needle.len();
        let (mut depth, mut opened) = (0i32, false);
        while j < masked.len() {
            match masked[j] {
                b'{' => {
                    depth += 1;
                    opened = true;
                }
                b'}' => depth -= 1,
                b';' if !opened => break,
                _ => {}
            }
            if opened && depth == 0 {
                break;
            }
            j += 1;
        }
        out.push((at, j));
        from = j.max(at + needle.len());
    }
    out
}

/// Why a literal is forbidden, if it is.
fn violation(s: &str) -> Option<String> {
    if let Some(p) = s.find('\u{2014}') {
        return Some(format!("em dash U+2014 at byte {p}"));
    }
    if let Some(p) = s.find('\u{2013}') {
        return Some(format!("en dash U+2013 at byte {p}"));
    }
    let b = s.as_bytes();
    if let Some(p) = whole_word_au(s) {
        return Some(format!("`AU` at byte {p} (write `au`)"));
    }
    let tag = "empyrean-";
    let mut from = 0;
    while let Some(p) = s[from..].find(tag) {
        let a = from + p + tag.len();
        let mut z = a;
        while z < b.len() && (b[z].is_ascii_lowercase() || b[z].is_ascii_digit()) {
            z += 1;
        }
        let suffix = &s[a..z];
        let dotted = b.get(z) == Some(&b'.') && b.get(z + 1).is_some_and(u8::is_ascii_digit);
        let idlike = (3..=5).contains(&suffix.len()) && suffix.bytes().any(|c| c.is_ascii_digit());
        if idlike || (dotted && suffix.len() >= 3) {
            return Some(format!("tracker id `empyrean-{suffix}`"));
        }
        from = a;
    }
    let mut from = 0;
    while let Some(p) = s[from..].find("bd ") {
        let at = from + p;
        let word_start = at == 0 || !(b[at - 1].is_ascii_alphanumeric() || b[at - 1] == b'_');
        if word_start && b.get(at + 3).is_some_and(u8::is_ascii_lowercase) {
            return Some("tracker command `bd ...`".to_string());
        }
        from = at + 3;
    }
    None
}

/// Byte offset of a whole-word `AU` in `s`, if any.
fn whole_word_au(s: &str) -> Option<usize> {
    let b = s.as_bytes();
    let mut from = 0;
    while let Some(p) = s[from..].find("AU") {
        let at = from + p;
        let word = |i: usize| {
            b.get(i)
                .is_some_and(|c| c.is_ascii_alphanumeric() || *c == b'_')
        };
        let before = at > 0 && word(at - 1);
        if !before && !word(at + 2) {
            return Some(at);
        }
        from = at + 2;
    }
    None
}

/// Doc-comment lines (`///`, `//!`) outside `#[cfg(test)]` items: the text
/// `cargo doc` and the C header publish. Same rules as literals; `AU` inside
/// a code span is a type name and passes.
fn scan_doc_comments(src: &str) -> Vec<(usize, String)> {
    let (_, masked) = lex(src);
    let skip = cfg_test_ranges(&masked);
    let mut out = Vec::new();
    let mut offset = 0usize;
    for (n, line) in src.split_inclusive('\n').enumerate() {
        let start = offset;
        offset += line.len();
        let t = line.trim_start();
        if !(t.starts_with("///") || t.starts_with("//!")) {
            continue;
        }
        if skip.iter().any(|&(a, z)| a <= start && start <= z) {
            continue;
        }
        let outside: String = t
            .split('`')
            .enumerate()
            .filter_map(|(i, p)| (i % 2 == 0).then_some(p))
            .collect::<Vec<_>>()
            .join(" ");
        let why = violation(&outside).or_else(|| {
            // tracker ids and dashes are checked on the whole line
            violation(t).filter(|w| !w.starts_with("`AU`"))
        });
        if let Some(why) = why {
            out.push((n + 1, why));
        }
    }
    out
}

/// All violations in `src` as `(line, reason)`, skipping `#[cfg(test)]` items.
fn scan_source(src: &str) -> Vec<(usize, String)> {
    let (lits, masked) = lex(src);
    let skip = cfg_test_ranges(&masked);
    lits.iter()
        .filter(|l| !skip.iter().any(|&(a, z)| a <= l.start && l.start <= z))
        .filter_map(|l| violation(&src[l.start..l.end]).map(|why| (l.line, why)))
        .collect()
}

/// `.rs` files under `dir`, recursing into every directory.
fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut entries: Vec<_> = fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", dir.display()))
        .map(|e| e.expect("directory entry").path())
        .collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            rust_files(&p, out);
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
}

/// Files that are wholly test code: `#[cfg(test)] mod name;` declarations.
fn test_only_files(files: &[PathBuf]) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for f in files {
        let src = fs::read_to_string(f).expect("read source");
        let (_, masked) = lex(&src);
        let text = String::from_utf8(masked).expect("utf-8");
        let mut rest = text.as_str();
        while let Some(p) = rest.find("#[cfg(test)]") {
            rest = &rest[p + "#[cfg(test)]".len()..];
            let item = rest.trim_start();
            let item = item
                .strip_prefix("pub(crate)")
                .map_or(item, str::trim_start);
            let item = item.strip_prefix("pub").map_or(item, str::trim_start);
            if let Some(name) = item
                .strip_prefix("mod ")
                .and_then(|m| m.split_once(';').map(|(n, _)| n.trim()))
                .filter(|name| name.chars().all(|c| c.is_alphanumeric() || c == '_'))
            {
                let dir = f.parent().expect("parent");
                out.push(dir.join(format!("{name}.rs")));
                out.push(dir.join(name).join("mod.rs"));
            }
        }
    }
    out
}

const MEMBERS: [&str; 5] = [
    "empyrean",
    "empyrean-c",
    "empyrean-cli",
    "empyrean-py",
    "empyrean-sys",
];

#[test]
fn runtime_strings_carry_no_dash_au_or_tracker_id() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let mut bad = Vec::new();
    let mut scanned = 0usize;
    for member in MEMBERS {
        let src_dir = root.join(member).join("src");
        let mut files = Vec::new();
        rust_files(&src_dir, &mut files);
        assert!(
            !files.is_empty(),
            "no source files found under {}",
            src_dir.display()
        );
        let test_only = test_only_files(&files);
        for f in files.iter().filter(|f| !test_only.contains(f)) {
            scanned += 1;
            let src = fs::read_to_string(f).expect("read source");
            for (line, why) in scan_source(&src) {
                let rel = f.strip_prefix(&root).unwrap_or(f);
                bad.push(format!("{}:{line}: {why}", rel.display()));
            }
        }
    }
    assert!(scanned > 60, "found only {scanned} source files");
    assert!(
        bad.is_empty(),
        "runtime text must not hold em/en dashes, `AU` or tracker ids ({} found):\n{}",
        bad.len(),
        bad.join("\n")
    );
}

#[test]
fn doc_comments_carry_no_dash_au_or_tracker_id() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let mut bad = Vec::new();
    for member in MEMBERS {
        let src_dir = root.join(member).join("src");
        let mut files = Vec::new();
        rust_files(&src_dir, &mut files);
        let test_only = test_only_files(&files);
        for f in files.iter().filter(|f| !test_only.contains(f)) {
            // The generated bindings restate the header's text; the header is
            // checked with the other public documents.
            if f.ends_with("empyrean-sys/src/bindings.rs") {
                continue;
            }
            let src = fs::read_to_string(f).expect("read source");
            for (line, why) in scan_doc_comments(&src) {
                let rel = f.strip_prefix(&root).unwrap_or(f);
                bad.push(format!("{}:{line}: {why}", rel.display()));
            }
        }
    }
    assert!(
        bad.is_empty(),
        "doc comments must not hold em/en dashes, `AU` or tracker ids ({} found):\n{}",
        bad.len(),
        bad.join("\n")
    );
}

#[test]
fn doc_scan_reads_doc_comments_and_not_code_spans_or_test_items() {
    assert_eq!(scan_doc_comments("/// a \u{2014} b\nfn f() {}\n").len(), 1);
    assert_eq!(scan_doc_comments("//! speed in AU/day\n").len(), 1);
    assert_eq!(
        scan_doc_comments("/// see empyrean-6m1j5\nfn f() {}\n").len(),
        1
    );
    assert!(scan_doc_comments("/// the `Orbits<AU>` type\n").is_empty());
    assert!(scan_doc_comments("// plain comment \u{2014} not a doc\n").is_empty());
    assert!(
        scan_doc_comments("#[cfg(test)]\nmod t {\n /// a \u{2014} b\n fn f() {}\n}\n").is_empty()
    );
}

#[test]
fn guard_detects_what_it_forbids() {
    let em = "fn f() { let _ = \"a \u{2014} b\"; }";
    assert_eq!(scan_source(em).len(), 1);
    let en = "fn f() {\n let _ = \"1\u{2013}2\";\n}";
    assert_eq!(
        scan_source(en),
        vec![(2, "en dash U+2013 at byte 1".to_string())]
    );
    let id = "fn f() { let _ = \"see empyrean-6m1j5 for\"; }";
    assert_eq!(scan_source(id).len(), 1);
    let id2 = "fn f() { let _ = \"see empyrean-ort.1 for\"; }";
    assert_eq!(scan_source(id2).len(), 1);
    let bd = "fn f() { let _ = \"run bd show x\"; }";
    assert_eq!(scan_source(bd).len(), 1);
    let raw = "fn f() { let _ = r#\"a \u{2014} b\"#; }";
    assert_eq!(scan_source(raw).len(), 1);
    let au = "fn f() { let _ = \"distance in AU\"; }";
    assert_eq!(scan_source(au).len(), 1);
    let au2 = "fn f() { let _ = \"1 AU/day\"; }";
    assert_eq!(scan_source(au2).len(), 1);
}

#[test]
fn guard_ignores_comments_test_items_product_names_and_words_that_only_contain_au() {
    let comment = "// a \u{2014} b\n/// empyrean-6m1j5\nfn f() {}\n";
    assert!(scan_source(comment).is_empty());
    let test_mod = "#[cfg(test)]\nmod tests {\n fn t() { let _ = \"a \u{2014} b\"; }\n}\n";
    assert!(scan_source(test_mod).is_empty());
    let after = "#[cfg(test)]\nmod t { }\nfn g() { let _ = \"x \u{2014} y\"; }\n";
    assert_eq!(scan_source(after).len(), 1);
    let names = "const UA: &str = \"empyrean-cli/\"; const C: &str = \"empyrean-core\";";
    assert!(scan_source(names).is_empty());
    let not_au = "fn f() { let _ = \"AUTO and AUX and NAU and au\"; }";
    assert!(scan_source(not_au).is_empty());
    let chars = "fn f() { let _ = '\"'; let _ = \"ok\"; let _: &'static str = \"fine\"; }";
    assert!(scan_source(chars).is_empty());
}
