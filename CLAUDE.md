# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Default build / test / lint
cargo test
cargo clippy --all-targets -- -D warnings
cargo fmt --all -- --check

# Feature combos — CI runs every one of these (see ## CI)
cargo test --all-features
cargo clippy --all-targets --all-features -- -D warnings
cargo test --features tensor           # tensor without serde
cargo clippy --all-targets --features tensor -- -D warnings
cargo test --features tensor-half      # the cfg-paired F16 / BF16 tests
cargo clippy --all-targets --features tensor-half -- -D warnings

# Single test
cargo test --all-features parser::tests::string_escapes

# Cross-library benchmarks (twitter, citm_catalog, canada fixtures live in
# benches/fixtures/). Compares against serde_json, simd-json, sonic-rs, and
# json-rust across parse / serialize / access / mutate workloads.
cargo bench --bench compare --features serde_json
cargo bench --bench compare --features serde_json -- --quick   # short run

# Re-run the benches and rewrite the tables in BENCHMARKS.md (~10 min)
python3 scripts/update_benchmarks.py
```

`profiling/` is a separate crate (path dependency on this one) with one binary per hot path, for running under a profiler.

The crate is published as `datavalue-rs`; the library name auto-converts to `datavalue_rs`. Imports must use the underscored form (`use datavalue_rs::DataValue;`). Doctests, benches, and README all assume that spelling.

## Architecture

### Two parallel value types

`DataValue<'a>` (arena-bound, `Copy`) and `OwnedDataValue` (heap-owned) are intentionally kept variant-for-variant identical:

| Variant | `DataValue<'a>` | `OwnedDataValue` |
|---|---|---|
| String | `&'a str` | `String` |
| Array | `&'a [DataValue<'a>]` | `Vec<OwnedDataValue>` |
| Object | `&'a [(&'a str, DataValue<'a>)]` | `Vec<(String, OwnedDataValue)>` |
| DateTime / Duration (feature-gated) | inline `DataDateTime` / `DataDuration` | same |
| Tensor (feature-gated `tensor`) | `&'a DataTensor<'a>` (behind a reference: 40-byte header, enum stays 24) | `Arc<OwnedDataTensor>` (the one shared-ownership payload: immutable, potentially huge, clone is a refcount bump) |

**Any change to one type must be mirrored in the other**: add a variant → add to both enums; add an accessor → add to both impls; add a feature-gated branch → gate both. The same applies to `Serialize` impls in `ser.rs` and the `to_owned()` / `to_arena()` conversion methods. The conversion pair is what holds them in sync at runtime; the access surface is what holds them in sync ergonomically.

`OwnedDataValue::view_in` is a third conversion with no mirror: it builds the arena form borrowing strings, keys, and tensor shape/bytes from the owned tree (only container slices and tensor headers are allocated). `DataValue` needs no counterpart, since it already is the view. Keep `view_in` and `to_arena` as two explicit matches rather than one generic walker: `to_arena`'s `&self` lifetime is independent of the arena (callers such as dataflow-rs mutate the owned tree while the copy is alive), which a shared borrowing walker cannot express. A new variant must get an arm in all three.

`DataValue` is `#[derive(Copy)]` — every variant payload must remain `Copy`. `chrono::DateTime<Utc>` and `chrono::Duration` are `Copy`, which is why `DataDateTime` / `DataDuration` are inline rather than boxed.

`const` assertions in `value.rs` / `owned.rs` pin the enums at 24 / 32 bytes on 64-bit. A new variant whose payload is bigger than 16 bytes must go behind a reference (arena side) or an `Arc` / `Box` (owned side), as `Tensor` does.

**`tensor-half` (feature).** Adds `Element` impls for `half::f16` / `half::bf16` and the matching `fill_tensor` / `emit_nested` arms, and flips `DType::has_native_element` to `true` for those two dtypes. Purely additive: carrying the bytes (construction, rendering, the wire form) never depended on the feature, so only typed views and nested conversion change. Tests that pin the without-feature behaviour are `cfg`-gated in pairs — keep both arms.

**Extension-slot trigger.** `Tensor` is the second foreign type after `DateTime`. If a third one is proposed (a `Decimal`, `BigInt`, `Uuid`, `Bytes`), design a generic extension slot before adding a fourth concrete variant: `DataValue::Ext(&'a dyn ExtValue)` / `OwnedDataValue::Ext(Arc<dyn ExtValue>)` (16-byte payloads, so both enums keep their size), with a trait along the lines of `type_name`, `ext_eq`, `write_json`, `to_owned_ext`. The trade-off that kept `Tensor` concrete: a slot gives up static matching and adds dynamic dispatch, and two consumers would have to agree out-of-band on the type behind `Ext`, whereas a concrete variant makes the enum itself the agreement. Each concrete variant costs both enums, four emitter arms, the serde arms, and a `0.x` bump; past two, the slot is cheaper.

### Tensor (`src/tensor.rs`, feature `tensor`)

Fields are private; three invariants hold for every tensor and make the single `unsafe` typed view (`as_slice::<T>()`) sound: byte length equals `dtype.byte_len(numel)`, the buffer is aligned to `dtype.align_of()`, and a `Bool` payload is all `0`/`1`. Every constructor enforces them; keep it that way. Separately from those, `MAX_RANK` (256, matching the parser's `MAX_DEPTH`) bounds `shape.len()` — not a soundness invariant but a resource limit, checked in `expected_byte_len`, which every construction path reaches before allocating and before any recursion, so a wire payload cannot drive `fill_rec` / `emit_rec` past the stack budget. Memory is native-endian, the wire form is little-endian, and big-endian targets get a `compile_error!`.

`from_nested_in` / `to_nested_in` are the one place the crate decodes JSON leaves into scalars. The rule that keeps this on the right side of the no-coercion policy: the caller declares the dtype; an element that does not fit (wrong JSON type, non-whole float for an integer dtype, out of range, or overflow to a non-finite float) is a `TensorError::Element`, never a truncation, saturation, or manufactured `±inf`. That follows `as_i64()`, which returns `None` rather than altering a value. No dtype inference, no numeric strings, no truthiness.

A tensor is opaque to the generic access surface: `get` / `Index` miss, `len()` / `is_empty()` are `None`, `members()` / `entries()` are empty. Don't make `len()` return `shape[0]`: generic code would take the tensor for an array and then find `get(0)` empty.

The `{"tensor": ...}` decoder (`DataTensor::from_json_value_in`, `OwnedDataTensor::from_json_value` / `TryFrom`) is strict: an unknown key inside `tensor` is an error, so a future `strides` field cannot be silently misread by an old decoder. The parser and `Deserialize` never produce `Tensor`; only that explicit call does.

### Parser (`src/parser.rs`)

Hand-rolled recursive-descent over `&[u8]`, single linear scan, no backtracking. Two paths matter:

- **Strings**: scan for the terminator (two inline 8-byte SWAR windows, then the 16-byte NEON / SSE2 scan in `src/simd.rs`, so short keys never pay SIMD setup); if no `\` is seen, return a `&str` slice into the original input (zero-copy). The slow `parse_string_with_escapes` path only runs when an escape is encountered: it copies each run between escapes into a `bumpalo::Vec` in one memcpy (`bump_extend`), decodes the escape, and emits `unsafe core::str::from_utf8_unchecked` over the result. This is sound because the input is `&str` (already valid UTF-8) and the unescape path only emits valid UTF-8 byte sequences (escapes are ASCII, `\u` paths use `char::encode_utf8`).
- **Numbers**: integer fast path parses to `i64`; only on overflow or seeing `.`/`e`/`E` do we fall through to `f64` (via `fast_float2`). The integer path is preserved through `NumberValue::Integer` so downstream arithmetic stays in i64. A literal with a fraction or exponent stays `Float` even when whole: `2.0` parses to `Float(2.0)` and renders back as `2.0`. Only `NumberValue::from_f64` (and so arithmetic results and `to_nested`) collapses whole floats to `Integer`.

`MAX_DEPTH` (`MAX_SUPPORTED_DEPTH`, 256) caps recursion to keep the stack bounded on adversarial input.

`DataValue::from_str_with_options` and `OwnedDataValue::from_json_with_options` share the same `Parser<'a, P>` via compile-time policy specialization (`PermissivePolicy` vs `StrictPolicy`) so the default path pays no runtime branches or key-tracking state. `StrictPolicy` enforces `ParseLimits` (`max_input_bytes`, `max_depth`, `max_nodes`), per-object duplicate decoded key rejection (16-key inline scan over `pairs` transitioning to `HashMap`), and `NumberPolicy` (`NativeFinite` or `SafeIntegers`).

The parser **never produces** `DateTime` / `Duration` / `Tensor` variants. JSON has no native datetime or tensor; consumer crates (e.g. `datalogic-rs`) upgrade `String` → `DateTime` (via `DataDateTime::parse`) and `Object` → `Tensor` (via `DataTensor::from_json_value_in`) at the operator boundary.

### Index trait dispatch

`ValueIndex` (for `DataValue`) and `OwnedValueIndex` (for `OwnedDataValue`) are sealed traits implemented for `str`, `String`, `usize`, and `&T`. Both expose `index_into` (returns `Option`) and `index_into_or_null` (returns `&Self` falling back to a static `Null`). The `Null` fallback is what makes `v["missing"]["also_missing"]` chain without panicking — the `Index<I>` impl uses `index_into_or_null`. Object lookup is a linear scan; preferred over hash maps since most JSON objects have ≤16 keys. When an object repeats a key, lookup returns the **first** occurrence (`serde_json::Value` keeps the last, because its map deduplicates on insert).

### Serde shape (feature-gated, `src/ser.rs`)

The arena-bound side cannot implement `Deserialize` directly because deserialization needs a `&Bump` to allocate into. The pattern is:

- `DataValue` gets `impl Serialize` only.
- `DataValueSeed<'a> { arena: &'a Bump }` carries the arena via `DeserializeSeed`. Use this when plugging into existing serde flows (msgpack/flexbuffers/`serde_json::Deserializer`).
- `OwnedDataValue` gets both `Serialize` and `Deserialize` directly — no seed, since there's no arena lifetime to thread.
- A tensor serializes as the tagged map with `data` base64 in **every** format, binary ones included. No `visit_bytes` exists on either visitor, so a byte string would be write-only; uniform base64 keeps the lossy round-trip recoverable (`Object` back in, `DataTensor::from_json_value_in` / `OwnedDataTensor::from_json_value` rebuilds it). The full argument is on the `Serialize` impl in `ser.rs`.

For JSON specifically, `DataValue::from_str` (the hand-rolled parser) is faster than going through `DataValueSeed` + `serde_json::Deserializer`. The seed is for non-JSON formats and existing serde pipelines.

### Equality

Object equality is **order-insensitive across distinct keys** — this matches `serde_json::Value` semantics. Both enums call one helper, `value::object_pairs_eq`. Don't replace it with a slice equality shortcut, and don't go back to "look up each of `a`'s keys in `b`": objects can repeat a key (the parser and both serde visitors keep every pair, and the variants are public), and the lookup version is neither reflexive nor symmetric on those (issue #3).

The rule for a repeated key: its occurrences are compared **in order**, the n-th `"a"` against the n-th `"a"`. That keeps `==` an equivalence and consistent with lookup (first occurrence wins), so `x == y` implies `x[k] == y[k]`. Pairs are matched by key alone before any value is compared, so the pairing never depends on value equality. `tests/equality.rs` checks all of this exhaustively over small objects; extend it rather than weakening it.

`NumberValue` compares by exact mathematical value across `Integer` / `Float`: an integer equals a float only when the float is whole and is that integer, and `partial_cmp` is exact too. Never compare through `i as f64`: it rounds above 2^53 and makes equality non-transitive. NaN is unequal to itself, as in IEEE, which is why neither value enum implements `Eq`.

Tensor equality is different on purpose: bytewise over dtype, shape, and payload, so identical `NaN` bit patterns are equal and `0.0` / `-0.0` are not. A tensor never equals the nested `Array` it would expand to.

### What this crate is NOT

- **No coercion, no truthiness, no cross-type conversions**. `as_i64()` returns `None` for a string `"42"`. Coercion belongs in consumer crates (e.g. `datalogic-rs`). Pull requests adding `is_truthy`, `coerce_to_*`, or string-number conversions should be redirected.
- **No mutation API**. The arena side is immutable; the arena is the unit of mutation (reset between batches). `OwnedDataValue`'s variants are public, so callers can edit an owned tree by matching on it (dataflow-rs does, and the mutate benchmark does), but the crate adds no mutators of its own. The one `&mut` the crate itself hands out is `DataTensor::zeroed_bytes_in`, and it gives back bytes of a tensor that does not exist yet: wrapping them with `from_bytes` consumes the borrow, so the invariants are still established by a constructor before anything can view them.

## CI

`.github/workflows/ci.yml` runs fmt, then clippy (`-D warnings`) and tests for each of: default features, `--all-features`, `--features tensor`, and `--features tensor-half`. A separate `msrv` job runs `cargo check --all-features --lib` on the toolchain pinned to `rust-version` in `Cargo.toml` (1.98); bump the two together. All must pass.

`.github/workflows/release.yml` validates that the git tag matches the `Cargo.toml` version, runs fmt plus clippy and tests for default and `--all-features` (not the `tensor` / `tensor-half` / MSRV jobs, so let CI go green on the commit before tagging), then publishes to crates.io with a "skip if already published" guard and creates the GitHub release.
