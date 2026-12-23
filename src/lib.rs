//! datavalue-rs — bump-allocated JSON value type.
//!
//! [`DataValue<'a>`] mirrors the shape of `serde_json::Value`, but every
//! composite payload (string bytes, array elements, object pairs) lives in
//! a [`bumpalo::Bump`] arena. Designed for hot paths where per-value heap
//! allocation is the bottleneck and the same arena handles many values
//! before being reset.
//!
//! ## Quickstart
//!
//! ```
//! use bumpalo::Bump;
//! use datavalue_rs::DataValue;
//!
//! let arena = Bump::new();
//! let v = DataValue::from_str(r#"{"name":"alice","ages":[30,31]}"#, &arena).unwrap();
//! assert_eq!(v["name"].as_str(), Some("alice"));
//! assert_eq!(v["ages"][1].as_i64(), Some(31));
//! ```
//!
//! [`OwnedDataValue`] is the heap-owned twin, variant for variant, for values
//! that must outlive their arena. Convert with [`DataValue::to_owned`],
//! [`OwnedDataValue::to_arena`] (copies into the arena), or
//! [`OwnedDataValue::view_in`] (borrows strings from the owned tree).
//!
//! ## Optional features
//!
//! - `serde`: `Serialize` for both types, `DataValueSeed` for arena
//!   targets, `Deserialize` for `OwnedDataValue`.
//! - `serde_json`: conversion to and from `serde_json::Value`.
//! - `datetime`: `DateTime` / `Duration` variants.
//! - `tensor`: a `Tensor` variant, an opaque n-dimensional typed buffer.
//! - `tensor-half`: `f16` / `bf16` as native tensor elements.

#![deny(rustdoc::broken_intra_doc_links)]

mod emit;
mod number;
mod owned;
mod parser;
pub mod simd;
mod value;

#[cfg(feature = "datetime")]
mod civil;
#[cfg(feature = "datetime")]
mod datetime;
#[cfg(feature = "datetime")]
mod strftime;

#[cfg(feature = "serde")]
mod ser;

#[cfg(feature = "tensor")]
mod base64;
#[cfg(feature = "tensor")]
mod tensor;

// The tensor wire format is little-endian and typed views are native-endian;
// rather than ship untested byte-swapping, refuse big-endian targets outright.
#[cfg(all(feature = "tensor", target_endian = "big"))]
compile_error!("the `tensor` feature requires a little-endian target");

#[cfg(feature = "serde_json")]
mod serde_json_bridge;

pub use number::NumberValue;
pub use owned::{OwnedDataValue, OwnedValueIndex};
pub use parser::{
    MAX_SAFE_INTEGER, MAX_SUPPORTED_DEPTH, MIN_SAFE_INTEGER, NumberPolicy, ParseError,
    ParseErrorKind, ParseLimits, ParseOptions, ParseOptionsBuilder, ParseOptionsError,
    StrictParseError, StrictParseErrorKind,
};
pub use value::{DataValue, ValueIndex};

#[cfg(feature = "datetime")]
pub use datetime::{DataDateTime, DataDuration};

#[cfg(feature = "serde")]
pub use ser::DataValueSeed;

#[cfg(feature = "tensor")]
pub use tensor::{DType, DataTensor, Element, MAX_RANK, OwnedDataTensor, TensorError};

/// The `half` crate, re-exported so consumers name the same `f16` / `bf16`
/// types the `Element` impls are written against rather than a second,
/// silently incompatible version of it.
#[cfg(feature = "tensor-half")]
pub use half;

pub use emit::Pretty;

/// Construct an [`OwnedDataValue`] from a JSON-shaped literal.
///
/// Modeled on `serde_json::json!`. Each `null`, `true`, `false`, array,
/// or object literal maps to the corresponding variant; any other token
/// is forwarded through `OwnedDataValue::from(...)` so the [`From`] impls
/// on this crate (`i32`, `String`, `Vec<T>`, `Option<T>`, `HashMap`, etc.)
/// determine the variant.
///
/// Each array element and each object value must be a single token tree.
/// Non-trivial expressions need to be parenthesised:
/// `owned_json!([(1 + 2), (compute())])`.
///
/// ```
/// use datavalue_rs::owned_json;
///
/// let v = owned_json!({
///     "name": "alice",
///     "ages": [30, 31],
///     "active": true,
///     "tags": null,
/// });
/// assert_eq!(v["name"].as_str(), Some("alice"));
/// assert_eq!(v["ages"][1].as_i64(), Some(31));
/// ```
#[macro_export]
macro_rules! owned_json {
    (null) => { $crate::OwnedDataValue::Null };
    (true) => { $crate::OwnedDataValue::Bool(true) };
    (false) => { $crate::OwnedDataValue::Bool(false) };

    ([]) => { $crate::OwnedDataValue::Array(::std::vec::Vec::new()) };
    ([ $( $elem:tt ),+ $(,)? ]) => {
        $crate::OwnedDataValue::Array(::std::vec![
            $( $crate::owned_json!($elem) ),+
        ])
    };

    ({}) => { $crate::OwnedDataValue::Object(::std::vec::Vec::new()) };
    ({ $( $key:tt : $val:tt ),+ $(,)? }) => {
        $crate::OwnedDataValue::Object(::std::vec![
            $( (
                ::std::string::ToString::to_string(&$key),
                $crate::owned_json!($val),
            ) ),+
        ])
    };

    ($other:expr) => { $crate::OwnedDataValue::from($other) };
}
