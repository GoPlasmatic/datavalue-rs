# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) and contributors working with code in this repository.

## Commands

```bash
# Default build / test / lint
cargo test
cargo clippy --all-targets -- -D warnings
cargo fmt --all -- --check

# Feature combinations — CI runs every one of these (see ## CI)
cargo test --all-features
cargo clippy --all-targets --all-features -- -D warnings
cargo test --features tensor           # tensor without serde
cargo clippy --all-targets --features tensor -- -D warnings
cargo test --features tensor-half      # cfg-paired F16 / BF16 tests
cargo clippy --all-targets --features tensor-half -- -D warnings
cargo test --features serde            # serde without serde_json / datetime / tensor
cargo clippy --all-targets --features serde -- -D warnings
cargo test --features datetime         # datetime without serde / tensor
cargo clippy --all-targets --features datetime -- -D warnings

# Rustdoc & intra-doc link check (enforced by #![deny(rustdoc::broken_intra_doc_links)] and CI)
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features

# Single test
cargo test --all-features parser::tests::string_escapes

# Cross-library benchmarks (twitter, citm_catalog, canada fixtures live in
# benches/fixtures/). Compares against serde_json, simd-json, sonic-rs, and
# json-rust across parse / serialize / access / mutate / conversion workloads.
cargo bench --bench compare --features serde_json
cargo bench --bench compare --features serde_json -- --quick   # short run

# Re-run the benches and rewrite the tables in BENCHMARKS.md (~10 min)
python3 scripts/update_benchmarks.py
```

`profiling/` is a separate crate (path dependency on this one) with one binary per hot path (`parse`, `serialize`, `access`, `mutate`, `to_arena`, `view_in`), for running under a profiler (`samply`, Instruments, `perf`).

The crate is published as `datavalue-rs`; the library name auto-converts to `datavalue_rs`. Imports must use the underscored form (`use datavalue_rs::DataValue;`). Doctests, benches, and README all assume that spelling.

## Architecture

### Two parallel value types

`DataValue<'a>` (arena-bound, `Copy`) and `OwnedDataValue` (heap-owned) are intentionally kept variant-for-variant identical:

| Variant | `DataValue<'a>` | `OwnedDataValue` |
|---|---|---|
| String | `&'a str` | `String` |
| Array | `&'a [DataValue<'a>]` | `Vec<OwnedDataValue>` |
| Object | `&'a [(&'a str, DataValue<'a>)]` | `Vec<(String, OwnedDataValue)>` |
| DateTime / Duration (feature-gated `datetime`) | inline `DataDateTime` / `DataDuration` | same |
| Tensor (feature-gated `tensor`) | `&'a DataTensor<'a>` (behind a reference: 40-byte header, enum stays 24) | `Arc<OwnedDataTensor>` (the one shared-ownership payload: immutable, potentially huge, clone is a refcount bump) |

**Any change to one type must be mirrored in the other**: add a variant → add to both enums; add a constructor or accessor → add to both impls; add a feature-gated branch → gate both. The same applies to `Serialize` impls in `ser.rs`, emitters in `emit.rs` (unified via `impl_value_emitters!`), and the `to_owned()` / `to_arena()` / `view_in()` conversion methods.

`OwnedDataValue::view_in` builds the arena form borrowing strings, keys, and tensor shape/bytes from the owned tree (only container slices and tensor headers are allocated in the arena). Keep `view_in` and `to_arena` as two explicit matches rather than one generic walker: `to_arena`'s `&self` lifetime is independent of the arena (callers such as `dataflow-rs` mutate the owned tree while the copy is alive), which a shared borrowing walker cannot express. A new variant must get an arm in all three.

`DataValue` is `#[derive(Copy)]` — every variant payload must remain `Copy`. `DataDateTime` (20 bytes, 4-aligned) and `DataDuration` (16) are small enough to sit inline rather than boxed.

**Datetime (`src/datetime.rs`, `src/civil.rs`, `src/strftime.rs`, feature `datetime`).** No date library: `civil.rs` is calendar arithmetic, `strftime.rs` formats and parses `%` specifiers with the semantics of chrono 0.4, which backed the feature before 0.4.0. Rules in downstream crates store raw specifiers, so changing what one prints or accepts is a breaking change. Fields are private; time zones and the clock belong to consumer crates (`write_format` and `assume_offset` take the offset).

`const` assertions in `value.rs` / `owned.rs` pin the enums at 24 / 32 bytes on 64-bit. A new variant whose payload is bigger than 16 bytes must go behind a reference (arena side) or an `Arc` / `Box` (owned side), as `Tensor` does.

**`tensor-half` (feature).** Adds `Element` impls for `half::f16` / `half::bf16` and the matching `fill_tensor` / `emit_nested` arms, and flips `DType::has_native_element` to `true` for those two dtypes. Purely additive: carrying the bytes (construction, rendering, the wire form) never depended on the feature, so only typed views and nested conversion change. Tests that pin the without-feature behaviour are `cfg`-gated in pairs — keep both arms.

**Extension-slot trigger.** `Tensor` is the second foreign type after `DateTime`. If a third one is proposed (a `Decimal`, `BigInt`, `Uuid`, `Bytes`), design a generic extension slot before adding a fourth concrete variant: `DataValue::Ext(&'a dyn ExtValue)` / `OwnedDataValue::Ext(Arc<dyn ExtValue>)` (16-byte payloads, so both enums keep their size), with a trait along the lines of `type_name`, `ext_eq`, `write_json`, `to_owned_ext`.

### Tensor (`src/tensor.rs`, feature `tensor`)

Fields are private; three invariants hold for every tensor and make the single `unsafe` typed view (`as_slice::<T>()`) sound: byte length equals `dtype.byte_len(numel)` (and `<= isize::MAX as usize`), the buffer is aligned to `dtype.align_of()`, and a `Bool` payload is all `0`/`1` (validated via SWAR 8-byte chunks). Every constructor enforces them; keep it that way. Separately from those, `MAX_RANK` (256, matching the parser's `MAX_DEPTH`) bounds `shape.len()` — checked in `expected_byte_len`, which every construction path reaches before allocating and before any recursion. Memory is native-endian, the wire form is little-endian, and big-endian targets get a `compile_error!`.

`from_nested_in` / `to_nested_in` are the one place the crate decodes JSON leaves into scalars. The caller declares the dtype; an element that does not fit (wrong JSON type, non-whole float for an integer dtype, out of range, or overflow to a non-finite float) is a `TensorError::Element`, never a truncation, saturation, or manufactured `±inf`.

A tensor is opaque to the generic access surface: `get` / `Index` miss, `len()` / `is_empty()` are `None`, `members()` / `entries()` are empty.

The `{"tensor": ...}` decoder (`DataTensor::from_json_value_in`, `OwnedDataTensor::from_json_value` / `TryFrom`) is strict: an unknown or duplicate key inside `tensor` is an error. The parser and `Deserialize` never produce `Tensor`; only that explicit call does.

### Parser (`src/parser.rs`)

Hand-rolled recursive-descent over `&[u8]`, single linear scan, no backtracking. Two paths matter:

- **Strings**: scan for the terminator (two inline 8-byte SWAR windows, then the 16-byte/32-byte NEON / SSE2 scan in `src/simd.rs`, so short keys never pay SIMD setup); if no `\` is seen, return a `&str` slice into the original input (zero-copy). The slow `parse_string_with_escapes` path only runs when an escape is encountered: it copies each run between escapes into a `bumpalo::Vec` in one memcpy (`bump_extend`), decodes the escape, and emits `unsafe core::str::from_utf8_unchecked` over the result.
- **Numbers**: integer fast path parses to `i64`; only on overflow or seeing `.`/`e`/`E` do we fall through to `f64` (via `fast_float2`). The integer path is preserved through `NumberValue::Integer` so downstream arithmetic stays in `i64`. A literal with a fraction or exponent stays `Float` even when whole: `2.0` parses to `Float(2.0)` and renders back as `2.0`. Only `NumberValue::from_f64` (and so arithmetic results and `to_nested`) collapses whole floats to `Integer`.

`MAX_DEPTH` (`MAX_SUPPORTED_DEPTH`, 256) caps recursion to keep the stack bounded on adversarial input.

`DataValue::from_str_with_options` and `OwnedDataValue::from_json_with_options` share the same `Parser<'a, P>` via compile-time policy specialization (`PermissivePolicy` vs `StrictPolicy`) so the default path pays no runtime branches or key-tracking state. `StrictPolicy` enforces `ParseLimits` (`max_input_bytes`, `max_depth`, `max_nodes`), per-object duplicate decoded key rejection (32-key inline scan over `pairs` transitioning to `HashMap`), and `NumberPolicy` (`NativeFinite` or `SafeIntegers`).

The parser **never produces** `DateTime` / `Duration` / `Tensor` variants. Consumer crates upgrade `String` → `DateTime` (via `DataDateTime::parse`) and `Object` → `Tensor` (via `DataTensor::from_json_value_in`) at the operator boundary.

### Emitter (`src/emit.rs`)

`impl_value_emitters!` generates both `write_data_value` / `write_owned_value` (compact) and `write_data_value_pretty` / `write_owned_value_pretty` (pretty-printed) from a single implementation over the `ByteSink` trait (`Vec<u8>`, `bumpalo::collections::Vec<'a, u8>`, and `FormatterSink`). `to_json_string()`, `to_json_str_in(&arena)`, and `to_json_pretty_str_in(&arena)` pre-size their target buffer via `estimated_json_cap_data` / `estimated_json_cap_owned` and write directly to the byte buffer without going through `core::fmt::Formatter`.

### Index trait dispatch

`ValueIndex` (for `DataValue`) and `OwnedValueIndex` (for `OwnedDataValue`) are sealed traits implemented for `str`, `String`, `usize`, and `&T`. Both expose `index_into` (returns `Option`) and `index_into_or_null` (returns `&Self` falling back to a static `Null`). Object lookup is a linear scan and returns the **first** occurrence of a key.

### Serde shape (feature-gated, `src/ser.rs`)

- `DataValue` gets `impl Serialize` only.
- `DataValueSeed<'a> { arena: &'a Bump }` carries the arena via `DeserializeSeed`. Object keys are deserialized through `ArenaStrSeed` directly into the `Bump` arena (`arena.alloc_str`) without allocating an intermediate heap `String`.
- `OwnedDataValue` gets both `Serialize` and `Deserialize` directly.
- A tensor serializes as the tagged map with `data` base64 in **every** format, binary ones included.

### Equality

Object equality is **order-insensitive across distinct keys** (`value::object_pairs_eq`). Repeated occurrences of the same key are compared **in order** (the n-th `"a"` against the n-th `"a"`), keeping `==` an equivalence relation and consistent with `Index` lookup. `tests/equality.rs` checks this exhaustively over small objects.

`NumberValue` compares by exact mathematical value across `Integer` / `Float`. NaN is unequal to itself, so neither value enum implements `Eq`. Tensor equality is bytewise over dtype, shape, and payload.

### What this crate is NOT

- **No coercion, no truthiness, no cross-type conversions**. `as_i64()` returns `None` for a string `"42"`. Coercion belongs in consumer crates (e.g. `datalogic-rs`).
- **No mutation API on `DataValue<'a>`**. The arena side is immutable; the arena is the unit of mutation (reset between batches). `OwnedDataValue`'s variants are public so callers can edit an owned tree by matching on it.

## CI

`.github/workflows/ci.yml` runs `cargo fmt --all -- --check`, then clippy (`-D warnings`) and tests for each of:
- default features
- `--all-features`
- `--features tensor`
- `--features tensor-half`
- `--features serde`
- `--features datetime`
- `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features`

A separate `msrv` job runs `cargo check --all-features --lib` on the toolchain pinned to `rust-version` in `Cargo.toml` (1.98); bump the two together. All must pass.

`.github/workflows/release.yml` validates that the git tag matches the `Cargo.toml` version, runs fmt plus clippy and tests for default and `--all-features`, then publishes to crates.io with a "skip if already published" guard and creates the GitHub release.
