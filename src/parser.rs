//! Bump-allocated JSON parser. See [`DataValue::from_str`] and
//! [`DataValue::from_str_with_options`] for the entry points.
//!
//! Strategy:
//! - Single linear scan over the input bytes.
//! - Strings without escape sequences are borrowed directly from the input
//!   (zero-copy). Strings with escapes are unescaped into the arena.
//! - Arrays/objects are accumulated in `bumpalo::collections::Vec` then
//!   frozen into `&[..]` slices via `into_bump_slice`.
//! - Numbers parse on the integer fast path (i64) and only fall back to f64
//!   when a decimal point or exponent is present (or i64 overflows in the
//!   default permissive mode).
//!
//! ## Default vs. Strict Bounded Intake
//!
//! [`DataValue::from_str`] is the default permissive fast path:
//! - Object pairs are retained in source order, including duplicate keys
//!   (native lookup returns the first match, whereas [`DataValue::to_serde_value`]
//!   inserts into a map and retains the last).
//! - Integers outside `i64` fall back to `f64`, and huge exponents saturate to
//!   `±infinity` (which render as `null` when emitted to JSON or converted to
//!   `serde_json::Value`).
//! - Nesting depth is capped at [`MAX_SUPPORTED_DEPTH`] (`256`).
//!
//! [`DataValue::from_str_with_options`] (and [`crate::OwnedDataValue::from_json_with_options`])
//! provides opt-in strict validation for host boundaries:
//! - Enforces host-selected input byte, container depth, and value node limits
//!   before performing disallowed work or allocations.
//! - Rejects duplicate decoded object keys before parsing the duplicate member's
//!   value subtree.
//! - Enforces an explicit [`NumberPolicy`] (`NativeFinite` or `SafeIntegers`),
//!   rejecting integer overflow, non-finite floats, and non-zero underflow to
//!   zero before lossy conversion.
//!
//! ## Arena Retention on Parse Failure
//!
//! Because `from_str` and `from_str_with_options` borrow a caller-supplied
//! [`Bump`] arena that may already hold unrelated live values, a failed parse
//! cannot reset the arena internally. Any arena allocations performed for
//! earlier admitted nodes or partially decoded escaped strings remain in the
//! arena until the caller drops or resets it. Callers reusing an arena across
//! untrusted requests should either pass a fresh arena per document or call
//! [`Bump::reset`] after releasing borrows from the failed parse.

use core::fmt;
use std::collections::HashMap;

use bumpalo::Bump;
use bumpalo::collections::Vec as BumpVec;

use crate::number::NumberValue;
use crate::value::DataValue;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError {
    pub kind: ParseErrorKind,
    pub position: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParseErrorKind {
    UnexpectedEof,
    UnexpectedByte(u8),
    InvalidEscape,
    InvalidUnicodeEscape,
    InvalidNumber,
    TrailingData,
    DepthLimitExceeded,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "json parse error at byte {}: ", self.position)?;
        write_parse_error_kind(f, &self.kind)
    }
}

fn write_parse_error_kind(f: &mut fmt::Formatter<'_>, kind: &ParseErrorKind) -> fmt::Result {
    match *kind {
        ParseErrorKind::UnexpectedEof => write!(f, "unexpected end of input"),
        ParseErrorKind::UnexpectedByte(b) => {
            write!(f, "unexpected byte 0x{:02x} ({:?})", b, b as char)
        }
        ParseErrorKind::InvalidEscape => write!(f, "invalid string escape"),
        ParseErrorKind::InvalidUnicodeEscape => write!(f, "invalid \\u escape"),
        ParseErrorKind::InvalidNumber => write!(f, "invalid number literal"),
        ParseErrorKind::TrailingData => write!(f, "unexpected data after JSON value"),
        ParseErrorKind::DepthLimitExceeded => write!(f, "nesting depth limit exceeded"),
    }
}

impl std::error::Error for ParseError {}

/// Maximum supported container nesting depth (`256`).
///
/// Keeps recursive-descent stack usage bounded on adversarial inputs.
/// [`ParseOptions`] rejects `max_depth` values above this ceiling.
pub const MAX_SUPPORTED_DEPTH: u16 = 256;

/// Soft cap on nested array/object depth for the default parser.
const MAX_DEPTH: u16 = MAX_SUPPORTED_DEPTH;

/// Largest exact integer in IEEE-754 binary64 (`2^53 - 1`).
pub const MAX_SAFE_INTEGER: i64 = 9_007_199_254_740_991;

/// Smallest exact integer in IEEE-754 binary64 (`-(2^53 - 1)`).
pub const MIN_SAFE_INTEGER: i64 = -9_007_199_254_740_991;

/// Resource ceilings for [`ParseOptions`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParseLimits {
    /// Maximum byte length of the entire UTF-8 input slice, including leading
    /// and trailing whitespace. Inputs with `input.len() == max_input_bytes`
    /// are admitted; `input.len() > max_input_bytes` fails before scanning.
    pub max_input_bytes: usize,
    /// Maximum container nesting depth. A scalar root has depth `0`; a root
    /// array or object (`[]` or `{}`) has depth `1`. Empty and non-empty
    /// containers count identically. Must be at most [`MAX_SUPPORTED_DEPTH`].
    pub max_depth: u16,
    /// Maximum number of JSON value nodes in the document. Every JSON value
    /// (root, array, object, or scalar element/member value) counts once;
    /// object keys do not count as separate value nodes.
    pub max_nodes: usize,
}

/// Numeric domain and precision policy for [`ParseOptions`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NumberPolicy {
    /// Native `i64` integers and finite `f64` floats:
    /// - Integer-syntax literals (no `.`, `e`, or `E`) must fit in `i64`
    ///   (`[i64::MIN, i64::MAX]`); overflow is rejected with
    ///   [`StrictParseErrorKind::IntegerOverflow`] before falling back to `f64`.
    /// - Negative zero (`-0`, `-0.0`, `-0e0`) is preserved as
    ///   `NumberValue::Float(-0.0)`.
    /// - Fractional and exponent literals parse as binary64 (`f64`), rejecting
    ///   non-finite overflow (`±inf`) with [`StrictParseErrorKind::NonFiniteNumber`]
    ///   and non-zero literals that underflow to `±0.0` with
    ///   [`StrictParseErrorKind::NumberUnderflow`]. Non-zero subnormals are
    ///   permitted.
    NativeFinite,
    /// IEEE-754 / I-JSON safe-integer interoperability policy:
    /// - Applies all [`NumberPolicy::NativeFinite`] finiteness, underflow, and
    ///   negative-zero rules.
    /// - Restricts integer-syntax literals, mathematically integral
    ///   decimal/exponent literals (such as `9007199254740993.0` or
    ///   `9007199254740993e0`), and fractional literals whose binary64 rounding
    ///   produces an integral value outside the interval to
    ///   `[MIN_SAFE_INTEGER, MAX_SAFE_INTEGER]` (`±(2^53 - 1)`), rejecting
    ///   violations with [`StrictParseErrorKind::SafeIntegerRangeExceeded`].
    SafeIntegers,
}

/// Configuration error returned when building [`ParseOptions`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParseOptionsError {
    /// `limits.max_depth` exceeds [`MAX_SUPPORTED_DEPTH`] (`256`).
    DepthExceedsMaximum { requested: u16, max_supported: u16 },
}

impl fmt::Display for ParseOptionsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            ParseOptionsError::DepthExceedsMaximum {
                requested,
                max_supported,
            } => write!(
                f,
                "configured max_depth ({requested}) exceeds maximum supported depth ({max_supported})"
            ),
        }
    }
}

impl std::error::Error for ParseOptionsError {}

/// Validated configuration for [`DataValue::from_str_with_options`] and
/// [`crate::OwnedDataValue::from_json_with_options`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParseOptions {
    limits: ParseLimits,
    number_policy: NumberPolicy,
    allow_duplicate_keys: bool,
}

impl ParseOptions {
    /// Start building strict bounded parse options with the given resource
    /// ceilings.
    ///
    /// By default, the builder rejects duplicate object keys and uses
    /// [`NumberPolicy::NativeFinite`].
    #[inline]
    pub fn strict(limits: ParseLimits) -> ParseOptionsBuilder {
        ParseOptionsBuilder {
            limits,
            number_policy: NumberPolicy::NativeFinite,
            allow_duplicate_keys: false,
        }
    }

    /// Configured resource ceilings.
    #[inline]
    pub fn limits(&self) -> ParseLimits {
        self.limits
    }

    /// Configured numeric policy.
    #[inline]
    pub fn number_policy(&self) -> NumberPolicy {
        self.number_policy
    }

    /// Whether duplicate object keys are permitted.
    ///
    /// Note: permitting duplicate keys is not suitable for strict boundary
    /// validation when values cross into map-backed representations such as
    /// `serde_json::Value`.
    #[inline]
    pub fn allows_duplicate_keys(&self) -> bool {
        self.allow_duplicate_keys
    }
}

/// Builder for [`ParseOptions`], created by [`ParseOptions::strict`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParseOptionsBuilder {
    limits: ParseLimits,
    number_policy: NumberPolicy,
    allow_duplicate_keys: bool,
}

impl ParseOptionsBuilder {
    /// Select the numeric domain and rounding policy.
    #[inline]
    pub fn number_policy(mut self, policy: NumberPolicy) -> Self {
        self.number_policy = policy;
        self
    }

    /// Configure whether duplicate object keys are permitted (`false` by
    /// default in [`ParseOptions::strict`]).
    ///
    /// Permitting duplicate keys preserves `DataValue::from_str`'s ordered-pair
    /// retention, which is not equivalent to strict boundary validation.
    #[inline]
    pub fn allow_duplicate_keys(mut self, allow: bool) -> Self {
        self.allow_duplicate_keys = allow;
        self
    }

    /// Validate the configuration and build [`ParseOptions`].
    #[inline]
    pub fn build(self) -> Result<ParseOptions, ParseOptionsError> {
        if self.limits.max_depth > MAX_SUPPORTED_DEPTH {
            return Err(ParseOptionsError::DepthExceedsMaximum {
                requested: self.limits.max_depth,
                max_supported: MAX_SUPPORTED_DEPTH,
            });
        }
        Ok(ParseOptions {
            limits: self.limits,
            number_policy: self.number_policy,
            allow_duplicate_keys: self.allow_duplicate_keys,
        })
    }
}

/// Location-aware error returned by [`DataValue::from_str_with_options`] and
/// [`crate::OwnedDataValue::from_json_with_options`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StrictParseError {
    pub kind: StrictParseErrorKind,
    /// Zero-based UTF-8 byte offset in the input where the error occurred.
    pub position: usize,
}

/// Error category for [`StrictParseError`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StrictParseErrorKind {
    /// Lexical or grammar error shared with [`ParseError`].
    Syntax(ParseErrorKind),
    /// Input byte length exceeded `limits.max_input_bytes`.
    /// `position` is `limits.max_input_bytes` (the first forbidden byte offset).
    InputByteLimitExceeded { limit: usize },
    /// Container nesting depth exceeded `limits.max_depth`.
    /// `position` is the byte offset of the opening `[` or `{`.
    DepthLimitExceeded { limit: u16 },
    /// Total JSON value node count exceeded `limits.max_nodes`.
    /// `position` is the byte offset of the value (or object member key) that
    /// would have exceeded the node budget.
    NodeLimitExceeded { limit: usize },
    /// Object contains a duplicate decoded key.
    /// `position` is the opening quote byte offset of the duplicate key;
    /// `first_position` is the opening quote byte offset of the first
    /// occurrence in the same object.
    DuplicateObjectKey { first_position: usize },
    /// Integer-syntax literal overflowed `i64` (`[i64::MIN, i64::MAX]`) under
    /// [`NumberPolicy::NativeFinite`].
    /// `position` is the start byte offset of the number literal.
    IntegerOverflow,
    /// Integer or integral number literal exceeded
    /// `[MIN_SAFE_INTEGER, MAX_SAFE_INTEGER]` under
    /// [`NumberPolicy::SafeIntegers`].
    /// `position` is the start byte offset of the number literal.
    SafeIntegerRangeExceeded,
    /// Number literal overflowed binary64 (`f64`) to `±infinity`.
    /// `position` is the start byte offset of the number literal.
    NonFiniteNumber,
    /// Non-zero number literal underflowed binary64 (`f64`) to `±0.0`.
    /// `position` is the start byte offset of the number literal.
    NumberUnderflow,
}

// Keep StrictParseError compact and constant-sized (no heap allocations or
// copied input fragments).
#[cfg(target_pointer_width = "64")]
const _: () = assert!(core::mem::size_of::<StrictParseError>() == 24);

impl fmt::Display for StrictParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "json parse error at byte {}: ", self.position)?;
        match &self.kind {
            StrictParseErrorKind::Syntax(kind) => write_parse_error_kind(f, kind),
            StrictParseErrorKind::InputByteLimitExceeded { limit } => {
                write!(f, "input byte length exceeds limit of {limit} bytes")
            }
            StrictParseErrorKind::DepthLimitExceeded { limit } => {
                write!(f, "container nesting depth exceeds limit of {limit}")
            }
            StrictParseErrorKind::NodeLimitExceeded { limit } => {
                write!(f, "JSON value node count exceeds limit of {limit}")
            }
            StrictParseErrorKind::DuplicateObjectKey { first_position } => write!(
                f,
                "duplicate object key (first defined at byte {first_position})"
            ),
            StrictParseErrorKind::IntegerOverflow => {
                write!(f, "integer literal overflows i64 range")
            }
            StrictParseErrorKind::SafeIntegerRangeExceeded => write!(
                f,
                "integer value exceeds IEEE-754 safe integer range (+/-9007199254740991)"
            ),
            StrictParseErrorKind::NonFiniteNumber => {
                write!(f, "number literal overflows finite f64 range")
            }
            StrictParseErrorKind::NumberUnderflow => {
                write!(f, "non-zero number literal underflows f64 to zero")
            }
        }
    }
}

impl std::error::Error for StrictParseError {}

/// SWAR scan for the next byte that ends a JSON string fast path: `"`, `\\`,
/// or any control byte (< 0x20). Returns a mask with the high bit set in the
/// byte positions that match; the first match (if any) is found via
/// `trailing_zeros() / 8`. Bytes are interpreted little-endian. Shared with
/// the emitter via `crate::simd` (single source of truth for the mask).
use crate::simd::special_mask8 as string_terminator_mask;

/// How many clean 8-byte SWAR windows a string scan rides before handing the
/// remainder to `simd::find_string_terminator`'s 16-byte path. Two windows
/// (16 bytes) cover the typical short JSON string (object keys, IDs) without
/// ever paying SIMD register setup; anything still unterminated is long
/// enough for the wider stride to win.
const SWAR_WINDOWS_BEFORE_WIDE: u32 = 2;

/// `extend_from_slice` replacement for `BumpVec<u8>`: reserve + memcpy.
/// bumpalo's Vec is a pre-specialization std fork whose `extend_from_slice`
/// copies element-wise through a cloned iterator — measured ~6x slower on
/// long safe runs in the string-escape path.
#[inline]
pub(crate) fn bump_extend(out: &mut BumpVec<u8>, b: &[u8]) {
    out.reserve(b.len());
    let len = out.len();
    // SAFETY: `reserve` guarantees capacity for `len + b.len()`; the source
    // is an input slice or static table that never overlaps the arena-owned
    // destination buffer.
    unsafe {
        core::ptr::copy_nonoverlapping(b.as_ptr(), out.as_mut_ptr().add(len), b.len());
        out.set_len(len + b.len());
    }
}

impl<'a> DataValue<'a> {
    /// Parse a JSON document into a [`DataValue`] tree allocated in `arena`.
    ///
    /// Strings without escape sequences are borrowed directly from `input`
    /// (the returned tree's lifetime is the shorter of `input` and `arena`).
    ///
    /// This entry point uses the crate's default permissive semantics (retains
    /// duplicate object keys, falls back to `f64` when an integer overflows
    /// `i64`, and caps depth at `256`). For host validation boundaries that
    /// require resource ceilings, duplicate-key rejection, or strict numeric
    /// bounds, use [`DataValue::from_str_with_options`].
    pub fn from_str(input: &'a str, arena: &'a Bump) -> Result<DataValue<'a>, ParseError> {
        let mut p = Parser {
            bytes: input.as_bytes(),
            input,
            pos: 0,
            arena,
            policy: PermissivePolicy,
        };
        let value = p.parse_value(0)?;
        p.skip_ws();
        if p.pos != p.bytes.len() {
            return Err(p.syntax_err(ParseErrorKind::TrailingData));
        }
        Ok(value)
    }

    /// Parse a JSON document into a [`DataValue`] tree allocated in `arena`,
    /// enforcing the resource limits, duplicate-key policy, and numeric policy
    /// in `options`.
    ///
    /// Strings without escape sequences are borrowed directly from `input`
    /// (zero-copy).
    ///
    /// If parsing fails after earlier nodes or escaped strings were already
    /// allocated, those partial allocations remain in `arena` until the caller
    /// resets or drops it.
    pub fn from_str_with_options(
        input: &'a str,
        arena: &'a Bump,
        options: &ParseOptions,
    ) -> Result<DataValue<'a>, StrictParseError> {
        if input.len() > options.limits.max_input_bytes {
            return Err(StrictParseError {
                kind: StrictParseErrorKind::InputByteLimitExceeded {
                    limit: options.limits.max_input_bytes,
                },
                position: options.limits.max_input_bytes,
            });
        }
        let mut p = Parser {
            bytes: input.as_bytes(),
            input,
            pos: 0,
            arena,
            policy: StrictPolicy {
                options: *options,
                nodes_remaining: options.limits.max_nodes,
            },
        };
        let value = p.parse_value(0)?;
        p.skip_ws();
        if p.pos != p.bytes.len() {
            return Err(p.syntax_err(ParseErrorKind::TrailingData));
        }
        Ok(value)
    }
}

// ---- Compile-time policy specialization -------------------------------------

trait ParsePolicy {
    type Error;
    type KeyTracker<'a>;

    fn syntax_err(kind: ParseErrorKind, position: usize) -> Self::Error;
    fn on_enter_value(&mut self, depth: u16, pos: usize) -> Result<(), Self::Error>;
    fn consume_node(&mut self, pos: usize) -> Result<(), Self::Error>;
    fn check_node_available(&self, pos: usize) -> Result<(), Self::Error>;
    fn on_open_container(&mut self, container_depth: u16, pos: usize) -> Result<(), Self::Error>;
    fn initial_array_capacity(&self) -> usize;
    fn initial_object_capacity(&self) -> usize;
    fn reserve_for_push<T>(&self, vec: &mut BumpVec<T>);
    fn new_key_tracker<'a>(&self) -> Self::KeyTracker<'a>;
    fn check_duplicate_key<'a>(
        &self,
        tracker: &mut Self::KeyTracker<'a>,
        pairs: &[(&'a str, DataValue<'a>)],
        key: &'a str,
        key_pos: usize,
    ) -> Result<(), Self::Error>;
    fn finish_integer<'a>(
        &self,
        neg: bool,
        acc: i64,
        int_overflowed: bool,
        slice: &'a [u8],
        start: usize,
    ) -> Result<DataValue<'a>, Self::Error>;
    fn finish_float<'a>(
        &self,
        slice: &'a [u8],
        has_exponent: bool,
        start: usize,
    ) -> Result<DataValue<'a>, Self::Error>;
}

struct PermissivePolicy;

impl ParsePolicy for PermissivePolicy {
    type Error = ParseError;
    type KeyTracker<'a> = ();

    #[inline(always)]
    fn syntax_err(kind: ParseErrorKind, position: usize) -> ParseError {
        ParseError { kind, position }
    }

    #[inline(always)]
    fn on_enter_value(&mut self, depth: u16, pos: usize) -> Result<(), ParseError> {
        if depth > MAX_DEPTH {
            Err(ParseError {
                kind: ParseErrorKind::DepthLimitExceeded,
                position: pos,
            })
        } else {
            Ok(())
        }
    }

    #[inline(always)]
    fn consume_node(&mut self, _pos: usize) -> Result<(), ParseError> {
        Ok(())
    }

    #[inline(always)]
    fn check_node_available(&self, _pos: usize) -> Result<(), ParseError> {
        Ok(())
    }

    #[inline(always)]
    fn on_open_container(&mut self, _container_depth: u16, _pos: usize) -> Result<(), ParseError> {
        Ok(())
    }

    #[inline(always)]
    fn initial_array_capacity(&self) -> usize {
        8
    }

    #[inline(always)]
    fn initial_object_capacity(&self) -> usize {
        32
    }

    #[inline(always)]
    fn reserve_for_push<T>(&self, _vec: &mut BumpVec<T>) {}

    #[inline(always)]
    fn new_key_tracker<'a>(&self) -> Self::KeyTracker<'a> {}

    #[inline(always)]
    fn check_duplicate_key<'a>(
        &self,
        _tracker: &mut Self::KeyTracker<'a>,
        _pairs: &[(&'a str, DataValue<'a>)],
        _key: &'a str,
        _key_pos: usize,
    ) -> Result<(), ParseError> {
        Ok(())
    }

    #[inline(always)]
    fn finish_integer<'a>(
        &self,
        neg: bool,
        acc: i64,
        int_overflowed: bool,
        slice: &'a [u8],
        start: usize,
    ) -> Result<DataValue<'a>, ParseError> {
        if !int_overflowed {
            // `acc` is the negative-accumulated value. If the input was
            // negative we keep it; otherwise negate. The only failure mode is
            // acc == i64::MIN with !neg (input "9223372036854775808"), which
            // overflows positive i64 and falls through to f64.
            let result = if neg { Some(acc) } else { acc.checked_neg() };
            if let Some(i) = result {
                return Ok(DataValue::Number(NumberValue::Integer(i)));
            }
        }
        self.finish_float(slice, false, start)
    }

    #[inline(always)]
    fn finish_float<'a>(
        &self,
        slice: &'a [u8],
        _has_exponent: bool,
        start: usize,
    ) -> Result<DataValue<'a>, ParseError> {
        // fast-float2 is meaningfully faster than libcore's f64 parser on
        // float-heavy input (the canada fixture is ~2 MB of floats). The
        // number literal we just walked is JSON-shaped and is a strict
        // subset of what the parser accepts.
        match fast_float2::parse::<f64, _>(slice) {
            Ok(f) => Ok(DataValue::Number(NumberValue::Float(f))),
            Err(_) => Err(ParseError {
                kind: ParseErrorKind::InvalidNumber,
                position: start,
            }),
        }
    }
}

/// Number of object keys tracked via linear scan over the existing `pairs`
/// slice before transitioning to a randomized `HashMap`. Matches the initial
/// `BumpVec` capacity (`32`) of `parse_object` so typical JSON objects (such
/// as Twitter status objects with ~29 keys) never allocate a heap `HashMap`.
const INLINE_KEY_SCAN_LIMIT: usize = 32;

struct StrictKeyTracker<'a> {
    first_positions: [usize; INLINE_KEY_SCAN_LIMIT],
    map: Option<HashMap<&'a str, usize>>,
}

struct StrictPolicy {
    options: ParseOptions,
    nodes_remaining: usize,
}

impl ParsePolicy for StrictPolicy {
    type Error = StrictParseError;
    type KeyTracker<'a> = StrictKeyTracker<'a>;

    #[inline(always)]
    fn syntax_err(kind: ParseErrorKind, position: usize) -> StrictParseError {
        StrictParseError {
            kind: StrictParseErrorKind::Syntax(kind),
            position,
        }
    }

    #[inline(always)]
    fn on_enter_value(&mut self, _depth: u16, _pos: usize) -> Result<(), StrictParseError> {
        Ok(())
    }

    #[inline(always)]
    fn consume_node(&mut self, pos: usize) -> Result<(), StrictParseError> {
        if self.nodes_remaining == 0 {
            return Err(StrictParseError {
                kind: StrictParseErrorKind::NodeLimitExceeded {
                    limit: self.options.limits.max_nodes,
                },
                position: pos,
            });
        }
        self.nodes_remaining -= 1;
        Ok(())
    }

    #[inline(always)]
    fn check_node_available(&self, pos: usize) -> Result<(), StrictParseError> {
        if self.nodes_remaining == 0 {
            return Err(StrictParseError {
                kind: StrictParseErrorKind::NodeLimitExceeded {
                    limit: self.options.limits.max_nodes,
                },
                position: pos,
            });
        }
        Ok(())
    }

    #[inline(always)]
    fn on_open_container(
        &mut self,
        container_depth: u16,
        pos: usize,
    ) -> Result<(), StrictParseError> {
        if container_depth > self.options.limits.max_depth {
            return Err(StrictParseError {
                kind: StrictParseErrorKind::DepthLimitExceeded {
                    limit: self.options.limits.max_depth,
                },
                position: pos,
            });
        }
        Ok(())
    }

    #[inline(always)]
    fn initial_array_capacity(&self) -> usize {
        8.min(self.nodes_remaining)
    }

    #[inline(always)]
    fn initial_object_capacity(&self) -> usize {
        32.min(self.nodes_remaining)
    }

    #[inline(always)]
    fn reserve_for_push<T>(&self, vec: &mut BumpVec<T>) {
        if vec.len() == vec.capacity() {
            // `1` for the item already admitted and about to be pushed, plus
            // at most `self.nodes_remaining` future items.
            let max_additional = self.nodes_remaining.saturating_add(1);
            let default_grow = vec.capacity().max(4);
            if max_additional < default_grow {
                vec.reserve_exact(max_additional);
            }
        }
    }

    #[inline(always)]
    fn new_key_tracker<'a>(&self) -> Self::KeyTracker<'a> {
        StrictKeyTracker {
            first_positions: [0; INLINE_KEY_SCAN_LIMIT],
            map: None,
        }
    }

    #[inline]
    fn check_duplicate_key<'a>(
        &self,
        tracker: &mut Self::KeyTracker<'a>,
        pairs: &[(&'a str, DataValue<'a>)],
        key: &'a str,
        key_pos: usize,
    ) -> Result<(), StrictParseError> {
        if self.options.allow_duplicate_keys {
            return Ok(());
        }
        if let Some(map) = &mut tracker.map {
            match map.entry(key) {
                std::collections::hash_map::Entry::Occupied(occ) => {
                    return Err(StrictParseError {
                        kind: StrictParseErrorKind::DuplicateObjectKey {
                            first_position: *occ.get(),
                        },
                        position: key_pos,
                    });
                }
                std::collections::hash_map::Entry::Vacant(vac) => {
                    vac.insert(key_pos);
                    return Ok(());
                }
            }
        }

        let len = pairs.len();
        if len < INLINE_KEY_SCAN_LIMIT {
            for (i, (existing_key, _)) in pairs.iter().enumerate() {
                if *existing_key == key {
                    return Err(StrictParseError {
                        kind: StrictParseErrorKind::DuplicateObjectKey {
                            first_position: tracker.first_positions[i],
                        },
                        position: key_pos,
                    });
                }
            }
            tracker.first_positions[len] = key_pos;
            Ok(())
        } else {
            let mut map = HashMap::with_capacity(INLINE_KEY_SCAN_LIMIT * 2);
            for (i, (existing_key, _)) in pairs.iter().enumerate() {
                map.insert(*existing_key, tracker.first_positions[i]);
            }
            match map.entry(key) {
                std::collections::hash_map::Entry::Occupied(occ) => {
                    let first_position = *occ.get();
                    tracker.map = Some(map);
                    Err(StrictParseError {
                        kind: StrictParseErrorKind::DuplicateObjectKey { first_position },
                        position: key_pos,
                    })
                }
                std::collections::hash_map::Entry::Vacant(vac) => {
                    vac.insert(key_pos);
                    tracker.map = Some(map);
                    Ok(())
                }
            }
        }
    }

    #[inline]
    fn finish_integer<'a>(
        &self,
        neg: bool,
        acc: i64,
        int_overflowed: bool,
        _slice: &'a [u8],
        start: usize,
    ) -> Result<DataValue<'a>, StrictParseError> {
        if !int_overflowed {
            // Preserve negative zero (`-0`) in strict mode as `Float(-0.0)`.
            if neg && acc == 0 {
                return Ok(DataValue::Number(NumberValue::Float(-0.0)));
            }
            let result = if neg { Some(acc) } else { acc.checked_neg() };
            if let Some(i) = result {
                if self.options.number_policy == NumberPolicy::SafeIntegers
                    && !(MIN_SAFE_INTEGER..=MAX_SAFE_INTEGER).contains(&i)
                {
                    return Err(StrictParseError {
                        kind: StrictParseErrorKind::SafeIntegerRangeExceeded,
                        position: start,
                    });
                }
                return Ok(DataValue::Number(NumberValue::Integer(i)));
            }
        }
        let kind = match self.options.number_policy {
            NumberPolicy::NativeFinite => StrictParseErrorKind::IntegerOverflow,
            NumberPolicy::SafeIntegers => StrictParseErrorKind::SafeIntegerRangeExceeded,
        };
        Err(StrictParseError {
            kind,
            position: start,
        })
    }

    #[inline]
    fn finish_float<'a>(
        &self,
        slice: &'a [u8],
        has_exponent: bool,
        start: usize,
    ) -> Result<DataValue<'a>, StrictParseError> {
        let f = match fast_float2::parse::<f64, _>(slice) {
            Ok(f) => f,
            Err(_) => {
                return Err(StrictParseError {
                    kind: StrictParseErrorKind::Syntax(ParseErrorKind::InvalidNumber),
                    position: start,
                });
            }
        };
        if !f.is_finite() {
            return Err(StrictParseError {
                kind: StrictParseErrorKind::NonFiniteNumber,
                position: start,
            });
        }
        if f == 0.0 && has_nonzero_significand(slice) {
            return Err(StrictParseError {
                kind: StrictParseErrorKind::NumberUnderflow,
                position: start,
            });
        }
        if self.options.number_policy == NumberPolicy::SafeIntegers
            && (exceeds_safe_integer_lexeme(slice, has_exponent)
                || (f.fract() == 0.0 && f.abs() > (MAX_SAFE_INTEGER as f64)))
        {
            return Err(StrictParseError {
                kind: StrictParseErrorKind::SafeIntegerRangeExceeded,
                position: start,
            });
        }
        Ok(DataValue::Number(NumberValue::Float(f)))
    }
}

/// Returns `true` if the significand of a valid JSON number literal (before any
/// `e`/`E` exponent) contains at least one non-zero ASCII digit (`1..=9`).
#[inline]
fn has_nonzero_significand(slice: &[u8]) -> bool {
    for &b in slice {
        if b == b'e' || b == b'E' {
            break;
        }
        if b.is_ascii_digit() && b != b'0' {
            return true;
        }
    }
    false
}

/// Returns `true` if a valid JSON decimal/exponent literal represents a
/// mathematically integral value whose magnitude exceeds [`MAX_SAFE_INTEGER`]
/// (`9_007_199_254_740_991`).
///
/// Inspects the raw ASCII digits and decimal exponent directly without
/// expanding powers of ten or relying on lossy `f64` conversion.
#[inline]
fn exceeds_safe_integer_lexeme(slice: &[u8], has_exponent: bool) -> bool {
    let s = match slice.first() {
        Some(b'-') => &slice[1..],
        _ => slice,
    };
    // Fast path for plain decimals (`int.frac` without `e`/`E`): to be an
    // integer > 9_007_199_254_740_991 (16 digits), `s` needs at least 16
    // integer digits + '.' + at least one trailing '0' (length >= 18) and
    // must end with '0'.
    if !has_exponent && (s.len() < 18 || s[s.len() - 1] != b'0') {
        return false;
    }
    let exp_pos = s.iter().position(|&b| b == b'e' || b == b'E');
    let (mantissa, exp_part) = match exp_pos {
        Some(i) => (&s[..i], &s[i + 1..]),
        None => (s, &[][..]),
    };
    let (int_part, frac_part) = match mantissa.iter().position(|&b| b == b'.') {
        Some(i) => (&mantissa[..i], &mantissa[i + 1..]),
        None => (mantissa, &[][..]),
    };

    // Saturate exponent magnitude at `slice.len() + 32`: beyond that bound,
    // a positive exponent guarantees >16 integer digits and a negative
    // exponent guarantees a non-integral fractional value.
    let max_shift = (slice.len() as i64).saturating_add(32);
    let exp: i64 = if exp_part.is_empty() {
        0
    } else {
        let (exp_neg, digits) = match exp_part.first() {
            Some(b'-') => (true, &exp_part[1..]),
            Some(b'+') => (false, &exp_part[1..]),
            _ => (false, exp_part),
        };
        let mut acc: i64 = 0;
        for &d in digits {
            acc = (acc * 10 + (d - b'0') as i64).min(max_shift);
        }
        if exp_neg { -acc } else { acc }
    };

    let total_digits = int_part.len() + frac_part.len();
    let digit_at = |idx: usize| -> u8 {
        if idx < int_part.len() {
            int_part[idx]
        } else {
            frac_part[idx - int_part.len()]
        }
    };

    let Some(first_nonzero) = (0..total_digits).find(|&i| digit_at(i) != b'0') else {
        // All significand digits are zero -> mathematical value is 0.
        return false;
    };
    let last_nonzero = (first_nonzero..total_digits)
        .rev()
        .find(|&i| digit_at(i) != b'0')
        .unwrap_or(first_nonzero);

    let sig_len = (last_nonzero - first_nonzero + 1) as i64;
    let trailing_zeros = (total_digits - 1 - last_nonzero) as i64;
    let frac_len = frac_part.len() as i64;

    // Effective power of 10 multiplying the stripped integer significand `sig`
    // (whose first and last digits are in `1..=9`). Since `sig` is not a
    // multiple of 10, `sig * 10^k` is an integer iff `k >= 0`.
    let k = exp - frac_len + trailing_zeros;
    if k < 0 {
        return false;
    }

    let total_int_digits = sig_len + k;
    if total_int_digits < 16 {
        return false;
    }
    if total_int_digits > 16 {
        return true;
    }

    // Exactly 16 decimal integer digits: accumulate into u64 and compare
    // against MAX_SAFE_INTEGER (9_007_199_254_740_991).
    let mut mag: u64 = 0;
    for idx in first_nonzero..=last_nonzero {
        mag = mag * 10 + (digit_at(idx) - b'0') as u64;
    }
    for _ in 0..k {
        mag *= 10;
    }
    mag > (MAX_SAFE_INTEGER as u64)
}

struct Parser<'a, P: ParsePolicy = PermissivePolicy> {
    bytes: &'a [u8],
    input: &'a str,
    pos: usize,
    arena: &'a Bump,
    policy: P,
}

impl<'a, P: ParsePolicy> Parser<'a, P> {
    #[inline(always)]
    fn syntax_err(&self, kind: ParseErrorKind) -> P::Error {
        P::syntax_err(kind, self.pos)
    }

    #[inline(always)]
    fn peek(&self) -> Result<u8, P::Error> {
        self.bytes
            .get(self.pos)
            .copied()
            .ok_or_else(|| self.syntax_err(ParseErrorKind::UnexpectedEof))
    }

    #[inline(always)]
    fn bump(&mut self) -> Result<u8, P::Error> {
        let b = self.peek()?;
        self.pos += 1;
        Ok(b)
    }

    #[inline(always)]
    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            // Every valid JSON token start byte is `> b' '` (0x20), so minified
            // input exits on the first comparison without checking `\t`/`\n`/`\r`.
            if b > b' ' || !matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
                break;
            }
            self.pos += 1;
        }
    }

    fn parse_value(&mut self, depth: u16) -> Result<DataValue<'a>, P::Error> {
        self.skip_ws();
        self.policy.on_enter_value(depth, self.pos)?;
        let b = self.peek()?;
        match b {
            b'"' => {
                self.policy.consume_node(self.pos)?;
                self.parse_string().map(DataValue::String)
            }
            b'{' => {
                self.policy.consume_node(self.pos)?;
                self.parse_object(depth)
            }
            b'[' => {
                self.policy.consume_node(self.pos)?;
                self.parse_array(depth)
            }
            b't' | b'f' => {
                self.policy.consume_node(self.pos)?;
                self.parse_bool()
            }
            b'n' => {
                self.policy.consume_node(self.pos)?;
                self.parse_null()
            }
            b'-' | b'0'..=b'9' => {
                self.policy.consume_node(self.pos)?;
                self.parse_number()
            }
            other => Err(self.syntax_err(ParseErrorKind::UnexpectedByte(other))),
        }
    }

    fn parse_null(&mut self) -> Result<DataValue<'a>, P::Error> {
        if self.bytes.get(self.pos..self.pos + 4) == Some(b"null") {
            self.pos += 4;
            Ok(DataValue::Null)
        } else {
            Err(self.syntax_err(ParseErrorKind::UnexpectedByte(self.bytes[self.pos])))
        }
    }

    fn parse_bool(&mut self) -> Result<DataValue<'a>, P::Error> {
        if self.bytes.get(self.pos..self.pos + 4) == Some(b"true") {
            self.pos += 4;
            Ok(DataValue::Bool(true))
        } else if self.bytes.get(self.pos..self.pos + 5) == Some(b"false") {
            self.pos += 5;
            Ok(DataValue::Bool(false))
        } else {
            Err(self.syntax_err(ParseErrorKind::UnexpectedByte(self.bytes[self.pos])))
        }
    }

    fn parse_number(&mut self) -> Result<DataValue<'a>, P::Error> {
        let start = self.pos;
        let mut is_float = false;

        // Accumulate the integer as a *negative* i64. This lets the magnitude
        // reach i64::MIN without wrapping, which a positive accumulator can't.
        // On overflow we set int_overflowed and stop accumulating; the digit
        // scan still advances `pos` so the slice for the f64 fallback is right.
        let neg = if self.bytes[self.pos] == b'-' {
            self.pos += 1;
            true
        } else {
            false
        };
        let mut acc: i64 = 0;
        let mut int_overflowed = false;

        match self.peek()? {
            b'0' => {
                self.pos += 1;
            }
            c @ b'1'..=b'9' => {
                acc = -((c - b'0') as i64);
                self.pos += 1;
                // 18 digits fit in i64 unconditionally (i64::MAX ≈ 9.22 × 10^18).
                // The 19th digit and beyond can overflow, so those use checked
                // arithmetic; on overflow we tag it and let the policy handle
                // the literal. 19-digit values inside i64 range (up to
                // i64::MAX itself) must stay on the integer path.
                let mut digits: u32 = 1;
                while let Some(&d) = self.bytes.get(self.pos) {
                    match d {
                        b'0'..=b'9' => {
                            if digits < 18 {
                                acc = acc * 10 - (d - b'0') as i64;
                                digits += 1;
                            } else if !int_overflowed {
                                match acc
                                    .checked_mul(10)
                                    .and_then(|v| v.checked_sub((d - b'0') as i64))
                                {
                                    Some(v) => acc = v,
                                    None => int_overflowed = true,
                                }
                            }
                            self.pos += 1;
                        }
                        _ => break,
                    }
                }
            }
            _ => return Err(self.syntax_err(ParseErrorKind::InvalidNumber)),
        }
        // Fraction.
        if let Some(&b'.') = self.bytes.get(self.pos) {
            is_float = true;
            self.pos += 1;
            let frac_start = self.pos;
            while let Some(&c) = self.bytes.get(self.pos) {
                if c.is_ascii_digit() {
                    self.pos += 1;
                } else {
                    break;
                }
            }
            if self.pos == frac_start {
                return Err(self.syntax_err(ParseErrorKind::InvalidNumber));
            }
        }
        // Exponent.
        let mut has_exponent = false;
        if matches!(self.bytes.get(self.pos), Some(b'e' | b'E')) {
            is_float = true;
            has_exponent = true;
            self.pos += 1;
            if matches!(self.bytes.get(self.pos), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while let Some(&d) = self.bytes.get(self.pos) {
                if d.is_ascii_digit() {
                    self.pos += 1;
                } else {
                    break;
                }
            }
            if self.pos == exp_start {
                return Err(self.syntax_err(ParseErrorKind::InvalidNumber));
            }
        }

        let slice = &self.bytes[start..self.pos];
        if !is_float {
            return self
                .policy
                .finish_integer(neg, acc, int_overflowed, slice, start);
        }
        self.policy.finish_float(slice, has_exponent, start)
    }

    /// Parse a `"..."` string and return the resolved &str. Borrowed from
    /// the input when there are no escape sequences; otherwise unescaped
    /// into the arena.
    fn parse_string(&mut self) -> Result<&'a str, P::Error> {
        // Already at the opening quote.
        debug_assert_eq!(self.bytes[self.pos], b'"');
        self.pos += 1;
        let start = self.pos;

        self.scan_to_special();
        match self.bytes.get(self.pos) {
            Some(&b'"') => {
                let s = &self.input[start..self.pos];
                self.pos += 1;
                Ok(s)
            }
            Some(&b'\\') => {
                // Switch to slow path: copy what we have so far, then
                // resolve escapes one at a time.
                self.parse_string_with_escapes(start)
            }
            // scan_to_special only stops on `"`, `\\`, or a control byte.
            Some(&b) => Err(self.syntax_err(ParseErrorKind::UnexpectedByte(b))),
            None => Err(self.syntax_err(ParseErrorKind::UnexpectedEof)),
        }
    }

    /// Advance `pos` to the next `"`, `\\`, or control byte — or EOF.
    ///
    /// Adaptive stride: the first couple of 8-byte SWAR windows are inlined
    /// (the call/slice boundary cost of the SIMD helper outweighs even
    /// NEON's 16-byte stride for the typical mix of short JSON strings —
    /// object keys, IDs); a string still unterminated after
    /// `SWAR_WINDOWS_BEFORE_WIDE` windows is long, so the remainder goes to
    /// the 16-byte SIMD path where its register setup amortizes.
    #[inline(always)]
    fn scan_to_special(&mut self) {
        let mut clean_windows = 0u32;
        while self.pos + 8 <= self.bytes.len() {
            let w = u64::from_le_bytes(self.bytes[self.pos..self.pos + 8].try_into().unwrap());
            let mask = string_terminator_mask(w);
            if mask != 0 {
                self.pos += (mask.trailing_zeros() / 8) as usize;
                return;
            }
            self.pos += 8;
            clean_windows += 1;
            if clean_windows >= SWAR_WINDOWS_BEFORE_WIDE {
                match crate::simd::find_string_terminator(&self.bytes[self.pos..]) {
                    Some(off) => self.pos += off,
                    None => self.pos = self.bytes.len(),
                }
                return;
            }
        }
        // Per-byte tail for the final < 8 bytes of input.
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b'"' | b'\\') || b < 0x20 {
                return;
            }
            self.pos += 1;
        }
    }

    fn parse_string_with_escapes(&mut self, start: usize) -> Result<&'a str, P::Error> {
        let mut out: BumpVec<u8> = BumpVec::with_capacity_in(self.pos - start + 16, self.arena);
        bump_extend(&mut out, &self.bytes[start..self.pos]);

        loop {
            // Bulk-copy the safe run between escapes: scan to the next
            // special byte (adaptive SWAR/SIMD), then copy the whole run in
            // one memcpy rather than pushing per byte.
            let chunk_start = self.pos;
            self.scan_to_special();
            if self.pos > chunk_start {
                bump_extend(&mut out, &self.bytes[chunk_start..self.pos]);
            }

            let b = match self.bytes.get(self.pos) {
                Some(&b) => b,
                None => return Err(self.syntax_err(ParseErrorKind::UnexpectedEof)),
            };
            match b {
                b'"' => {
                    self.pos += 1;
                    let slice = out.into_bump_slice();
                    // The input is &str (already valid UTF-8) and our
                    // unescape path only ever produces valid UTF-8 byte
                    // sequences, so this is sound.
                    return Ok(unsafe { core::str::from_utf8_unchecked(slice) });
                }
                b'\\' => {
                    self.pos += 1;
                    let esc = self.bump()?;
                    match esc {
                        b'"' => out.push(b'"'),
                        b'\\' => out.push(b'\\'),
                        b'/' => out.push(b'/'),
                        b'b' => out.push(0x08),
                        b'f' => out.push(0x0C),
                        b'n' => out.push(b'\n'),
                        b'r' => out.push(b'\r'),
                        b't' => out.push(b'\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            // Handle surrogate pairs.
                            let ch = if (0xD800..=0xDBFF).contains(&code) {
                                if self.bytes.get(self.pos) != Some(&b'\\')
                                    || self.bytes.get(self.pos + 1) != Some(&b'u')
                                {
                                    return Err(
                                        self.syntax_err(ParseErrorKind::InvalidUnicodeEscape)
                                    );
                                }
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err(
                                        self.syntax_err(ParseErrorKind::InvalidUnicodeEscape)
                                    );
                                }
                                let scalar = 0x10000
                                    + (((code - 0xD800) as u32) << 10)
                                    + ((low - 0xDC00) as u32);
                                char::from_u32(scalar).ok_or_else(|| {
                                    self.syntax_err(ParseErrorKind::InvalidUnicodeEscape)
                                })?
                            } else if (0xDC00..=0xDFFF).contains(&code) {
                                return Err(self.syntax_err(ParseErrorKind::InvalidUnicodeEscape));
                            } else {
                                char::from_u32(code as u32).ok_or_else(|| {
                                    self.syntax_err(ParseErrorKind::InvalidUnicodeEscape)
                                })?
                            };
                            let mut buf = [0u8; 4];
                            let s = ch.encode_utf8(&mut buf);
                            out.extend_from_slice(s.as_bytes());
                        }
                        _ => return Err(self.syntax_err(ParseErrorKind::InvalidEscape)),
                    }
                }
                _ => return Err(self.syntax_err(ParseErrorKind::UnexpectedByte(b))),
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, P::Error> {
        if self.pos + 4 > self.bytes.len() {
            return Err(self.syntax_err(ParseErrorKind::InvalidUnicodeEscape));
        }
        let mut v: u16 = 0;
        for _ in 0..4 {
            let b = self.bytes[self.pos];
            let d = match b {
                b'0'..=b'9' => b - b'0',
                b'a'..=b'f' => b - b'a' + 10,
                b'A'..=b'F' => b - b'A' + 10,
                _ => return Err(self.syntax_err(ParseErrorKind::InvalidUnicodeEscape)),
            } as u16;
            v = (v << 4) | d;
            self.pos += 1;
        }
        Ok(v)
    }

    fn parse_array(&mut self, depth: u16) -> Result<DataValue<'a>, P::Error> {
        debug_assert_eq!(self.bytes[self.pos], b'[');
        self.policy.on_open_container(depth + 1, self.pos)?;
        self.pos += 1;
        self.skip_ws();
        // Keep array initial capacity small (8). Larger values regress
        // canada serialize by 2× because canada has hundreds of thousands
        // of 2-element coordinate arrays; over-provisioned slots stay in
        // the arena and disperse the tree, destroying serialize-traversal
        // cache locality. The doubling cost on long arrays (twitter's
        // 100-status array) is dwarfed by the locality cost of high cap.
        // Empty composites allocate nothing — `&[]` promotes to any arena
        // lifetime (covariance over 'static).
        if let Some(&b']') = self.bytes.get(self.pos) {
            self.pos += 1;
            return Ok(DataValue::Array(&[]));
        }
        let cap = self.policy.initial_array_capacity();
        let mut items: BumpVec<DataValue<'a>> = BumpVec::with_capacity_in(cap, self.arena);
        loop {
            let v = self.parse_value(depth + 1)?;
            self.policy.reserve_for_push(&mut items);
            items.push(v);
            // Most JSON is minified — the byte right after a value is the
            // separator. Inspect it directly; fall back to the skip_ws +
            // bump path only when the next byte isn't `,` or `]`.
            // `parse_value` skips leading WS at the top of the next iteration.
            match self.bytes.get(self.pos) {
                Some(&b',') => {
                    self.pos += 1;
                }
                Some(&b']') => {
                    self.pos += 1;
                    return Ok(DataValue::Array(items.into_bump_slice()));
                }
                _ => {
                    self.skip_ws();
                    match self.bump()? {
                        b',' => {}
                        b']' => return Ok(DataValue::Array(items.into_bump_slice())),
                        other => return Err(self.syntax_err(ParseErrorKind::UnexpectedByte(other))),
                    }
                }
            }
        }
    }

    fn parse_object(&mut self, depth: u16) -> Result<DataValue<'a>, P::Error> {
        debug_assert_eq!(self.bytes[self.pos], b'{');
        self.policy.on_open_container(depth + 1, self.pos)?;
        self.pos += 1;
        self.skip_ws();
        // Twitter status objects run ~30 keys, so 32 keeps them in their
        // first chunk; smaller objects (citm events, 5-6 keys) leave some
        // unused tail. We can't shrink BumpVec capacity in place inside a
        // bump arena (the unused slots stay between this allocation and
        // the next), so the choice is a trade-off: too high spreads the
        // tree across the arena and tanks serialize traversal cache
        // locality (canada serialize doubles when arrays go to cap 64);
        // too low forces a realloc + memmove on every grow.
        if let Some(&b'}') = self.bytes.get(self.pos) {
            self.pos += 1;
            return Ok(DataValue::Object(&[]));
        }
        let cap = self.policy.initial_object_capacity();
        let mut pairs: BumpVec<(&'a str, DataValue<'a>)> =
            BumpVec::with_capacity_in(cap, self.arena);
        let mut key_tracker = self.policy.new_key_tracker();
        loop {
            // Key. After the loop entry / a `,` we already skipped WS.
            if self.peek()? != b'"' {
                return Err(self.syntax_err(ParseErrorKind::UnexpectedByte(self.bytes[self.pos])));
            }
            let key_pos = self.pos;
            // Confirm a node slot exists for this member's value before
            // decoding or allocating the key.
            self.policy.check_node_available(key_pos)?;
            let key = self.parse_string()?;
            self.policy
                .check_duplicate_key(&mut key_tracker, &pairs, key, key_pos)?;

            // Colon. Fast path: byte right after the key is `:` (minified).
            match self.bytes.get(self.pos) {
                Some(&b':') => self.pos += 1,
                _ => {
                    self.skip_ws();
                    if self.bump()? != b':' {
                        return Err(self
                            .syntax_err(ParseErrorKind::UnexpectedByte(self.bytes[self.pos - 1])));
                    }
                }
            }

            // Value. parse_value skips its own leading WS; no skip_ws here.
            let value = self.parse_value(depth + 1)?;
            self.policy.reserve_for_push(&mut pairs);
            pairs.push((key, value));

            // Separator. Same fast path as parse_array.
            match self.bytes.get(self.pos) {
                Some(&b',') => {
                    self.pos += 1;
                    self.skip_ws();
                }
                Some(&b'}') => {
                    self.pos += 1;
                    return Ok(DataValue::Object(pairs.into_bump_slice()));
                }
                _ => {
                    self.skip_ws();
                    match self.bump()? {
                        b',' => self.skip_ws(),
                        b'}' => return Ok(DataValue::Object(pairs.into_bump_slice())),
                        other => return Err(self.syntax_err(ParseErrorKind::UnexpectedByte(other))),
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(s: &str) -> DataValue<'_> {
        let arena = Box::leak(Box::new(Bump::new()));
        DataValue::from_str(s, arena).expect("parse")
    }

    #[test]
    fn primitives() {
        assert!(parse("null").is_null());
        assert_eq!(parse("true").as_bool(), Some(true));
        assert_eq!(parse("false").as_bool(), Some(false));
        assert_eq!(parse("0").as_i64(), Some(0));
        assert_eq!(parse("-7").as_i64(), Some(-7));
        assert_eq!(parse("3.5").as_f64(), Some(3.5));
        assert_eq!(parse("1e3").as_f64(), Some(1000.0));
        assert_eq!(parse(r#""hello""#).as_str(), Some("hello"));
    }

    #[test]
    fn integer_overflow_falls_to_float() {
        let v = parse("123456789012345678901234567890");
        assert!(v.is_f64());
    }

    #[test]
    fn malformed_number_literals_reject() {
        // JSON requires a digit after `.` and after `e`/`e+`/`e-`; these pin
        // rejection of every truncated shape (whole-document errors — the
        // specific error kind is not part of the contract).
        let arena = Bump::new();
        for input in [
            "1.",
            "-1.",
            "1.e5",
            "1e",
            "1e+",
            "1e-",
            "1E",
            "[1.]",
            "[1e]",
            "{\"a\":1.}",
            "1.5e",
            "0.",
            "-0.e1",
        ] {
            assert!(
                DataValue::from_str(input, &arena).is_err(),
                "{input:?} should be rejected"
            );
        }
    }

    #[test]
    // The 17-digit literals deliberately carry more precision than f64
    // round-trips — they pin correct rounding of canada-fixture-shaped input.
    #[allow(clippy::excessive_precision)]
    fn float_parse_parity() {
        // Shapes that exercise the float path end to end, pinned against
        // the correctly-rounded values (std's parser agrees bit-exactly).
        for (input, expect) in [
            ("0.5", 0.5),
            ("-0.5", -0.5),
            ("3.5", 3.5),
            ("1e3", 1000.0),
            ("1E3", 1000.0),
            ("1e+3", 1000.0),
            ("2.5e-2", 0.025),
            ("-65.613616999999977", -65.613616999999977),
            ("112.58598277699663", 112.58598277699663),
            ("0e0", 0.0),
            ("0.0", 0.0),
        ] {
            assert_eq!(parse(input).as_f64(), Some(expect), "{input}");
        }
        // Huge exponents saturate to infinity (fast-float2 semantics; note
        // serde_json instead rejects these literals as out of range).
        assert_eq!(parse("1e999").as_f64(), Some(f64::INFINITY));
        assert_eq!(parse("-1e999").as_f64(), Some(f64::NEG_INFINITY));
        // Numbers followed by structural bytes stop at the right place.
        let arena = Bump::new();
        let v = DataValue::from_str("[1.5,2.5e1,-3]", &arena).unwrap();
        assert_eq!(v[0].as_f64(), Some(1.5));
        assert_eq!(v[1].as_f64(), Some(25.0));
        assert_eq!(v[2].as_i64(), Some(-3));
    }

    #[test]
    fn i64_boundaries() {
        assert_eq!(parse("9223372036854775807").as_i64(), Some(i64::MAX));
        assert_eq!(parse("-9223372036854775808").as_i64(), Some(i64::MIN));
        // 19-digit values inside i64 range stay integers (the old 18-digit
        // accumulator cap demoted these to f64, silently losing precision).
        assert_eq!(
            parse("1234567890123456789").as_i64(),
            Some(1_234_567_890_123_456_789)
        );
        // Just past i64::MAX must demote to f64, not silently wrap.
        assert!(parse("9223372036854775808").is_f64());
        // Just past i64::MIN must demote to f64.
        assert!(parse("-9223372036854775809").is_f64());
    }

    #[test]
    fn empty_collections() {
        assert_eq!(parse("[]").len(), Some(0));
        assert_eq!(parse("{}").len(), Some(0));
    }

    #[test]
    fn arrays_and_objects() {
        let v = parse(r#"{"a":[1,2,3],"b":{"c":true}}"#);
        assert_eq!(v["a"][0].as_i64(), Some(1));
        assert_eq!(v["a"][2].as_i64(), Some(3));
        assert_eq!(v["b"]["c"].as_bool(), Some(true));
    }

    #[test]
    fn string_escapes() {
        assert_eq!(parse(r#""a\nb""#).as_str(), Some("a\nb"));
        assert_eq!(parse(r#""a\\b""#).as_str(), Some("a\\b"));
        assert_eq!(parse(r#""é""#).as_str(), Some("é"));
        // Surrogate pair for U+1F600 😀
        assert_eq!(parse(r#""😀""#).as_str(), Some("😀"));
    }

    #[test]
    fn whitespace_tolerant() {
        let v = parse(" {\n \"a\" :\t1 ,\n \"b\":2\n} ");
        assert_eq!(v["a"].as_i64(), Some(1));
        assert_eq!(v["b"].as_i64(), Some(2));
    }

    #[test]
    fn rejects_trailing_data() {
        let arena = Bump::new();
        assert!(DataValue::from_str("1 2", &arena).is_err());
    }

    #[test]
    fn rejects_bad_escape() {
        let arena = Bump::new();
        assert!(DataValue::from_str(r#""\q""#, &arena).is_err());
    }

    #[test]
    fn rejects_unescaped_control_bytes_in_string() {
        // The SWAR scan must still surface every control byte (0x00..=0x1F),
        // including ones that fall inside an 8-byte window after several
        // safe bytes.
        let arena = Bump::new();
        for ctl in 0u8..0x20 {
            // Pad with safe bytes so the control byte lands somewhere in
            // the bulk-scan path rather than the head.
            let mut s = Vec::from(b"\"abcdefghijklmnop");
            s.push(ctl);
            s.push(b'"');
            let input = std::str::from_utf8(&s).unwrap();
            assert!(
                DataValue::from_str(input, &arena).is_err(),
                "control byte 0x{ctl:02x} should error",
            );
        }
    }

    #[test]
    fn long_escape_string_round_trips() {
        // Force the escape slow path's SWAR loop to run several iterations
        // by interleaving long safe runs with escapes.
        let mut json = String::from("\"");
        for _ in 0..10 {
            json.push_str(&"x".repeat(40));
            json.push_str(r"\n");
        }
        json.push('"');
        let arena = Bump::new();
        let v = DataValue::from_str(&json, &arena).unwrap();
        let s = v.as_str().unwrap();
        assert_eq!(s.matches('\n').count(), 10);
        assert!(s.starts_with(&"x".repeat(40)));
    }

    #[test]
    fn long_string_round_trips() {
        // Force the SWAR loop to fire several iterations and the tail to
        // take over for the final < 8 bytes.
        let s = "x".repeat(200);
        let json = format!("\"{s}\"");
        let arena = Bump::new();
        let v = DataValue::from_str(&json, &arena).unwrap();
        assert_eq!(v.as_str(), Some(s.as_str()));
    }

    #[test]
    fn deep_nesting_under_limit_ok() {
        let n = 200;
        let s = "[".repeat(n) + &"]".repeat(n);
        let arena = Bump::new();
        assert!(DataValue::from_str(&s, &arena).is_ok());
    }

    #[test]
    fn deep_nesting_over_limit_errors() {
        let n = 1000;
        let s = "[".repeat(n) + &"]".repeat(n);
        let arena = Bump::new();
        assert!(DataValue::from_str(&s, &arena).is_err());
    }
}
