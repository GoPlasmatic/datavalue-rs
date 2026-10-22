use bumpalo::Bump;
use datavalue_rs::{
    DataValue, MAX_SAFE_INTEGER, MAX_SUPPORTED_DEPTH, MIN_SAFE_INTEGER, NumberPolicy, NumberValue,
    OwnedDataValue, ParseErrorKind, ParseLimits, ParseOptions, ParseOptionsError,
    StrictParseErrorKind,
};

fn strict_opts(
    max_input_bytes: usize,
    max_depth: u16,
    max_nodes: usize,
    policy: NumberPolicy,
) -> ParseOptions {
    ParseOptions::strict(ParseLimits {
        max_input_bytes,
        max_depth,
        max_nodes,
    })
    .number_policy(policy)
    .build()
    .expect("valid options")
}

fn generous_strict(policy: NumberPolicy) -> ParseOptions {
    strict_opts(1 << 20, 64, 100_000, policy)
}

#[test]
fn options_reject_depth_above_supported_maximum() {
    let err = ParseOptions::strict(ParseLimits {
        max_input_bytes: 1024,
        max_depth: MAX_SUPPORTED_DEPTH + 1,
        max_nodes: 1024,
    })
    .build()
    .unwrap_err();

    assert_eq!(
        err,
        ParseOptionsError::DepthExceedsMaximum {
            requested: MAX_SUPPORTED_DEPTH + 1,
            max_supported: MAX_SUPPORTED_DEPTH,
        }
    );

    let ok = ParseOptions::strict(ParseLimits {
        max_input_bytes: 1024,
        max_depth: MAX_SUPPORTED_DEPTH,
        max_nodes: 1024,
    })
    .build()
    .unwrap();
    assert_eq!(ok.limits().max_depth, MAX_SUPPORTED_DEPTH);
    assert_eq!(ok.number_policy(), NumberPolicy::NativeFinite);
    assert!(!ok.allows_duplicate_keys());
}

#[test]
fn input_byte_ceiling_enforced_before_work_or_allocation() {
    let input = "  {\"é\": 42}  ";
    let exact_len = input.len(); // includes whitespace and 2-byte UTF-8 'é'

    let arena = Bump::new();
    let ok_opts = strict_opts(exact_len, 8, 16, NumberPolicy::NativeFinite);
    let v = DataValue::from_str_with_options(input, &arena, &ok_opts).unwrap();
    assert_eq!(v["é"].as_i64(), Some(42));

    let fresh_arena = Bump::new();
    assert_eq!(fresh_arena.allocated_bytes(), 0);
    let over_opts = strict_opts(exact_len - 1, 8, 16, NumberPolicy::NativeFinite);
    let err = DataValue::from_str_with_options(input, &fresh_arena, &over_opts).unwrap_err();
    assert_eq!(
        err.kind,
        StrictParseErrorKind::InputByteLimitExceeded {
            limit: exact_len - 1
        }
    );
    assert_eq!(err.position, exact_len - 1);
    assert_eq!(
        fresh_arena.allocated_bytes(),
        0,
        "byte-limit rejection must happen before any arena allocation"
    );

    let owned_err = OwnedDataValue::from_json_with_options(input, &over_opts).unwrap_err();
    assert_eq!(owned_err, err);
}

#[test]
fn depth_ceiling_enforced_identically_for_empty_and_nonempty_containers() {
    let arena = Bump::new();

    // Depth 0 permits scalars only.
    let depth0 = strict_opts(1024, 0, 100, NumberPolicy::NativeFinite);
    assert_eq!(
        DataValue::from_str_with_options("42", &arena, &depth0)
            .unwrap()
            .as_i64(),
        Some(42)
    );
    assert_eq!(
        DataValue::from_str_with_options(r#""hello""#, &arena, &depth0)
            .unwrap()
            .as_str(),
        Some("hello")
    );
    for container in ["[]", "[1]", "{}", r#"{"a":1}"#] {
        let err = DataValue::from_str_with_options(container, &arena, &depth0).unwrap_err();
        assert_eq!(
            err.kind,
            StrictParseErrorKind::DepthLimitExceeded { limit: 0 }
        );
        assert_eq!(err.position, 0);
    }

    // Depth 1 admits flat arrays/objects, rejects nested empty or non-empty containers.
    let depth1 = strict_opts(1024, 1, 100, NumberPolicy::NativeFinite);
    assert!(DataValue::from_str_with_options("[]", &arena, &depth1).is_ok());
    assert!(DataValue::from_str_with_options("[1, 2, 3]", &arena, &depth1).is_ok());
    assert!(DataValue::from_str_with_options("{}", &arena, &depth1).is_ok());
    assert!(DataValue::from_str_with_options(r#"{"a": 1, "b": 2}"#, &arena, &depth1).is_ok());

    for (nested, expected_pos) in [
        ("[[]]", 1),
        ("[1, []]", 4),
        (r#"{"a": {}}"#, 6),
        (r#"{"a": [1]}"#, 6),
    ] {
        let err = DataValue::from_str_with_options(nested, &arena, &depth1).unwrap_err();
        assert_eq!(
            err.kind,
            StrictParseErrorKind::DepthLimitExceeded { limit: 1 },
            "input: {nested}"
        );
        assert_eq!(err.position, expected_pos, "input: {nested}");
    }

    // Depth 64 (Orion candidate limit) and 256 (max supported).
    for cap in [64u16, 256u16] {
        let opts = strict_opts(4096, cap, 10_000, NumberPolicy::NativeFinite);
        let n = cap as usize;
        let ok_empty = "[".repeat(n) + &"]".repeat(n);
        let ok_scalar = "[".repeat(n) + "0" + &"]".repeat(n);
        assert!(DataValue::from_str_with_options(&ok_empty, &arena, &opts).is_ok());
        assert!(DataValue::from_str_with_options(&ok_scalar, &arena, &opts).is_ok());

        let over_empty = "[".repeat(n + 1) + &"]".repeat(n + 1);
        let over_scalar = "[".repeat(n + 1) + "0" + &"]".repeat(n + 1);
        for over in [&over_empty, &over_scalar] {
            let err = DataValue::from_str_with_options(over, &arena, &opts).unwrap_err();
            assert_eq!(
                err.kind,
                StrictParseErrorKind::DepthLimitExceeded { limit: cap }
            );
            assert_eq!(err.position, n);
        }
    }
}

#[test]
fn default_parser_depth_behavior_preserved() {
    for (n, leaf, accepted) in [
        (256, "0", true),
        (257, "0", false),
        (257, "", true),
        (258, "", false),
    ] {
        let input = "[".repeat(n) + leaf + &"]".repeat(n);
        let arena = Bump::new();
        let res = DataValue::from_str(&input, &arena);
        assert_eq!(res.is_ok(), accepted, "n={n}, leaf={leaf:?}");
        if let Err(e) = res {
            assert_eq!(e.kind, ParseErrorKind::DepthLimitExceeded);
        }
    }
}

#[test]
fn node_ceiling_counts_values_and_rejects_before_allocation_or_decoding() {
    let arena = Bump::new();

    // Zero nodes rejects all documents.
    let nodes0 = strict_opts(1024, 16, 0, NumberPolicy::NativeFinite);
    for doc in ["null", "42", "[]", "{}"] {
        let err = DataValue::from_str_with_options(doc, &arena, &nodes0).unwrap_err();
        assert_eq!(
            err.kind,
            StrictParseErrorKind::NodeLimitExceeded { limit: 0 }
        );
        assert_eq!(err.position, 0);
    }

    // One node admits scalars and empty containers, rejects any child element or member.
    let nodes1 = strict_opts(1024, 16, 1, NumberPolicy::NativeFinite);
    for doc in ["null", "true", "42", r#""plain""#, "[]", "{}"] {
        assert!(
            DataValue::from_str_with_options(doc, &arena, &nodes1).is_ok(),
            "doc={doc}"
        );
    }

    // When max_nodes == 1, "[1]" and `{"a\nb": 1}` must fail without allocating
    // array/object buffers or decoding the escaped key in a fresh arena.
    for (doc, expected_pos) in [("[1]", 1), (r#"{"a\nb": 1}"#, 1)] {
        let fresh = Bump::new();
        let err = DataValue::from_str_with_options(doc, &fresh, &nodes1).unwrap_err();
        assert_eq!(
            err.kind,
            StrictParseErrorKind::NodeLimitExceeded { limit: 1 }
        );
        assert_eq!(err.position, expected_pos);
        assert_eq!(
            fresh.allocated_bytes(),
            0,
            "rejected first child for {doc} must not allocate in arena"
        );
    }

    // `{"a":[1,2]}` has 4 nodes (root object, array, 1, 2) and depth 2.
    let doc = r#"{"a":[1,2]}"#;
    let opts4 = strict_opts(1024, 2, 4, NumberPolicy::NativeFinite);
    assert!(DataValue::from_str_with_options(doc, &arena, &opts4).is_ok());

    let opts3 = strict_opts(1024, 2, 3, NumberPolicy::NativeFinite);
    let err = DataValue::from_str_with_options(doc, &arena, &opts3).unwrap_err();
    assert_eq!(
        err.kind,
        StrictParseErrorKind::NodeLimitExceeded { limit: 3 }
    );
    assert_eq!(err.position, 8); // byte offset of '2'

    // Verify a rejected escaped string child or key after earlier admitted siblings
    // does not decode/allocate the rejected escaped payload.
    let long_escaped = format!("[\"ok\",\"{}\\n\"]", "x".repeat(65_536));
    let arena_arr = Bump::with_capacity(1024);
    let before_free = arena_arr.chunk_capacity();
    let opts2 = strict_opts(100_000, 8, 2, NumberPolicy::NativeFinite);
    let err = DataValue::from_str_with_options(&long_escaped, &arena_arr, &opts2).unwrap_err();
    assert_eq!(
        err.kind,
        StrictParseErrorKind::NodeLimitExceeded { limit: 2 }
    );
    assert_eq!(err.position, 6); // opening quote of second element
    let used_arr = before_free - arena_arr.chunk_capacity();
    assert!(
        used_arr <= 64,
        "expected only 1-slot array allocation, used {used_arr} bytes"
    );

    let long_key_obj = format!("{{\"ok\":1,\"{}\\n\":2}}", "k".repeat(65_536));
    let arena_obj = Bump::with_capacity(1024);
    let before_obj_free = arena_obj.chunk_capacity();
    let err = DataValue::from_str_with_options(&long_key_obj, &arena_obj, &opts2).unwrap_err();
    assert_eq!(
        err.kind,
        StrictParseErrorKind::NodeLimitExceeded { limit: 2 }
    );
    assert_eq!(err.position, 8); // opening quote of second key
    let used_obj = before_obj_free - arena_obj.chunk_capacity();
    assert!(
        used_obj <= 64,
        "expected only 1-slot object allocation and no escaped key decode, used {used_obj} bytes"
    );
}

#[test]
fn duplicate_object_keys_rejected_across_spellings_and_widths() {
    let arena = Bump::new();
    let opts = generous_strict(NumberPolicy::NativeFinite);

    // Adjacent and separated duplicates.
    let err = DataValue::from_str_with_options(r#"{"k":1,"k":2}"#, &arena, &opts).unwrap_err();
    assert_eq!(
        err.kind,
        StrictParseErrorKind::DuplicateObjectKey { first_position: 1 }
    );
    assert_eq!(err.position, 7);

    let err = DataValue::from_str_with_options(r#"{"a":1,"k":2,"b":3,"k":4}"#, &arena, &opts)
        .unwrap_err();
    assert_eq!(
        err.kind,
        StrictParseErrorKind::DuplicateObjectKey { first_position: 7 }
    );
    assert_eq!(err.position, 19);

    // Escaped ASCII and UTF-16 surrogate pair vs raw UTF-8.
    for (input, first_pos, dup_pos) in [
        (r#"{"k":1,"\u006b":2}"#, 1, 7),
        (r#"{"\u006b":1,"k":2}"#, 1, 12),
        (r#"{"😀":1,"\uD83D\uDE00":2}"#, 1, 10),
        (r#"{"":1,"":2}"#, 1, 6),
    ] {
        let err = DataValue::from_str_with_options(input, &arena, &opts).unwrap_err();
        assert_eq!(
            err.kind,
            StrictParseErrorKind::DuplicateObjectKey {
                first_position: first_pos
            },
            "input: {input}"
        );
        assert_eq!(err.position, dup_pos, "input: {input}");
    }

    // Same key in different nested objects is valid.
    let nested =
        DataValue::from_str_with_options(r#"{"a":{"k":1},"b":{"k":2},"k":{"k":3}}"#, &arena, &opts)
            .unwrap();
    assert_eq!(nested["a"]["k"].as_i64(), Some(1));
    assert_eq!(nested["b"]["k"].as_i64(), Some(2));
    assert_eq!(nested["k"]["k"].as_i64(), Some(3));

    // Distinct Unicode normalization forms (NFC U+00E9 vs NFD U+0065 U+0301) remain distinct keys.
    let nfc_nfd = r#"{"\u00e9":1,"e\u0301":2}"#;
    let v = DataValue::from_str_with_options(nfc_nfd, &arena, &opts).unwrap();
    assert_eq!(v.len(), Some(2));

    // Duplicate key rejected before parsing its value subtree (even if value is malformed or deep).
    let dup_before_bad_val = r#"{"k":1,"k":[unterminated}"#;
    let err = DataValue::from_str_with_options(dup_before_bad_val, &arena, &opts).unwrap_err();
    assert_eq!(
        err.kind,
        StrictParseErrorKind::DuplicateObjectKey { first_position: 1 }
    );
    assert_eq!(err.position, 7);

    // Wide objects (> 32 keys) exercise the inline-scan -> HashMap transition.
    let mut wide_ok = String::from("{");
    for i in 0..40 {
        if i > 0 {
            wide_ok.push(',');
        }
        wide_ok.push_str(&format!(r#""key_{i}":{i}"#));
    }
    wide_ok.push('}');
    let v = DataValue::from_str_with_options(&wide_ok, &arena, &opts).unwrap();
    assert_eq!(v.len(), Some(40));
    assert_eq!(v["key_39"].as_i64(), Some(39));

    // Duplicate in a wide object after transitioning to HashMap.
    let mut wide_dup = wide_ok[..wide_ok.len() - 1].to_string();
    let dup_key_offset = wide_dup.len() + 1;
    let first_key3_offset = wide_dup.find(r#""key_3""#).unwrap();
    wide_dup.push_str(r#","key_3":999}"#);
    let err = DataValue::from_str_with_options(&wide_dup, &arena, &opts).unwrap_err();
    assert_eq!(
        err.kind,
        StrictParseErrorKind::DuplicateObjectKey {
            first_position: first_key3_offset
        }
    );
    assert_eq!(err.position, dup_key_offset);

    // Explicit opt-in to preserve duplicate keys while keeping strict limits.
    let allow_dups = ParseOptions::strict(ParseLimits {
        max_input_bytes: 1024,
        max_depth: 16,
        max_nodes: 64,
    })
    .allow_duplicate_keys(true)
    .build()
    .unwrap();
    assert!(allow_dups.allows_duplicate_keys());
    let dup_v = DataValue::from_str_with_options(r#"{"k":1,"k":2}"#, &arena, &allow_dups).unwrap();
    assert_eq!(dup_v.len(), Some(2));
    assert_eq!(dup_v["k"].as_i64(), Some(1));
}

#[test]
fn native_finite_numeric_policy() {
    let arena = Bump::new();
    let opts = generous_strict(NumberPolicy::NativeFinite);

    // i64 boundaries and JS-unsafe integers within i64 succeed as exact integers.
    for (input, expected) in [
        ("0", 0i64),
        ("9223372036854775807", i64::MAX),
        ("-9223372036854775808", i64::MIN),
        ("9007199254740993", 9_007_199_254_740_993),
        ("-9007199254740993", -9_007_199_254_740_993),
    ] {
        let v = DataValue::from_str_with_options(input, &arena, &opts).unwrap();
        assert_eq!(
            v,
            DataValue::Number(NumberValue::Integer(expected)),
            "{input}"
        );
        assert_eq!(v.as_i64(), Some(expected), "{input}");
    }

    // Integer-syntax overflow is rejected before f64 fallback.
    for over in [
        "9223372036854775808",
        "9223372036854775809",
        "-9223372036854775809",
        "123456789012345678901234567890",
        "-123456789012345678901234567890",
    ] {
        let err = DataValue::from_str_with_options(over, &arena, &opts).unwrap_err();
        assert_eq!(err.kind, StrictParseErrorKind::IntegerOverflow, "{over}");
        assert_eq!(err.position, 0);
    }

    // Exponent/float overflow to infinity is rejected.
    for inf in ["1e400", "-1e400", "1e99999", "1.8e308", "-1.8e308"] {
        let err = DataValue::from_str_with_options(inf, &arena, &opts).unwrap_err();
        assert_eq!(err.kind, StrictParseErrorKind::NonFiniteNumber, "{inf}");
        assert_eq!(err.position, 0);
    }

    // Non-zero underflow to zero is rejected, while subnormals and authored zeros succeed.
    for underflow in [
        "1e-400",
        "-1e-400",
        "1e-325",
        "0.0000001e-320",
        "-9e-999999999999999999999999",
    ] {
        let err = DataValue::from_str_with_options(underflow, &arena, &opts).unwrap_err();
        assert_eq!(
            err.kind,
            StrictParseErrorKind::NumberUnderflow,
            "{underflow}"
        );
        assert_eq!(err.position, 0);
    }

    for subnormal in ["5e-324", "-5e-324", "2.2250738585072014e-308"] {
        let v = DataValue::from_str_with_options(subnormal, &arena, &opts).unwrap();
        let f = v.as_f64().unwrap();
        assert!(f != 0.0 && f.is_finite(), "{subnormal} -> {f}");
    }

    for pos_zero in [
        "0.0",
        "0e0",
        "0E+100",
        "0e-9999",
        "0.000e-999999999999999999999999",
    ] {
        let v = DataValue::from_str_with_options(pos_zero, &arena, &opts).unwrap();
        let f = v.as_f64().unwrap();
        assert_eq!(f, 0.0, "{pos_zero}");
        assert!(!f.is_sign_negative(), "{pos_zero} should be +0.0");
    }

    // Negative zero preserves its sign across integer, decimal, and exponent spellings in strict mode.
    for neg_zero in ["-0", "-0.0", "-0e0", "-0E-9999", "-0.000e100"] {
        let v = DataValue::from_str_with_options(neg_zero, &arena, &opts).unwrap();
        assert!(matches!(v, DataValue::Number(NumberValue::Float(_))));
        let f = v.as_f64().unwrap();
        assert_eq!(f, 0.0, "{neg_zero}");
        assert!(f.is_sign_negative(), "{neg_zero} should preserve -0.0 sign");
    }

    // Default parser continues returning Integer(0) for "-0".
    let legacy_neg_zero = DataValue::from_str("-0", &arena).unwrap();
    assert!(matches!(
        legacy_neg_zero,
        DataValue::Number(NumberValue::Integer(0))
    ));
}

#[test]
fn safe_integers_numeric_policy() {
    let arena = Bump::new();
    let opts = generous_strict(NumberPolicy::SafeIntegers);

    // Safe integer boundaries succeed.
    for (input, expected) in [
        ("0", 0i64),
        ("9007199254740991", MAX_SAFE_INTEGER),
        ("-9007199254740991", MIN_SAFE_INTEGER),
    ] {
        let v = DataValue::from_str_with_options(input, &arena, &opts).unwrap();
        assert_eq!(v.as_i64(), Some(expected), "{input}");
    }

    // Safe integral values written with decimal or exponent succeed as floats.
    for (input, expected) in [
        ("9007199254740991.0", MAX_SAFE_INTEGER as f64),
        ("-9007199254740991.0", MIN_SAFE_INTEGER as f64),
        ("9007199254740991e0", MAX_SAFE_INTEGER as f64),
        ("9.007199254740991e15", MAX_SAFE_INTEGER as f64),
        ("90071992547409910e-1", MAX_SAFE_INTEGER as f64),
        ("0.00009007199254740991e20", MAX_SAFE_INTEGER as f64),
        ("0.1", 0.1),
        ("9007199254740990.5", 9_007_199_254_740_990.5),
    ] {
        let v = DataValue::from_str_with_options(input, &arena, &opts).unwrap();
        assert_eq!(v.as_f64(), Some(expected), "{input}");
    }

    // Unsafe integers in integer, decimal, or exponent spelling are rejected,
    // as are fractional values that round to an integral f64 outside the safe range.
    for unsafe_int in [
        "9007199254740992",
        "-9007199254740992",
        "9007199254740993",
        "-9007199254740993",
        "9223372036854775807",
        "-9223372036854775808",
        "9223372036854775808",
        "9007199254740992.0",
        "-9007199254740992.0",
        "9007199254740993.0",
        "-9007199254740993.0",
        "9007199254740993e0",
        "9.007199254740993e15",
        "90071992547409930e-1",
        "0.00009007199254740992e20",
        "1e16",
        "1e20",
        "-1e20",
        "1.5e20",
        "9007199254740991.5",
    ] {
        let err = DataValue::from_str_with_options(unsafe_int, &arena, &opts).unwrap_err();
        assert_eq!(
            err.kind,
            StrictParseErrorKind::SafeIntegerRangeExceeded,
            "{unsafe_int}"
        );
        assert_eq!(err.position, 0, "{unsafe_int}");
    }

    // Overflow and underflow still report NonFiniteNumber and NumberUnderflow.
    assert_eq!(
        DataValue::from_str_with_options("1e400", &arena, &opts)
            .unwrap_err()
            .kind,
        StrictParseErrorKind::NonFiniteNumber
    );
    assert_eq!(
        DataValue::from_str_with_options("1e-400", &arena, &opts)
            .unwrap_err()
            .kind,
        StrictParseErrorKind::NumberUnderflow
    );
}

#[test]
fn zero_copy_borrowing_utf8_offsets_and_arena_reset_lifecycle() {
    let input = " \n{\"é\":\"hello\",\"x\":\"a\\nb\"}\r\t";
    let mut arena = Bump::new();
    let opts = generous_strict(NumberPolicy::NativeFinite);

    let v = DataValue::from_str_with_options(input, &arena, &opts).unwrap();
    let s = v["é"].as_str().unwrap();
    let offset = input.find("hello").unwrap();
    assert_eq!(
        s.as_ptr(),
        input.as_bytes()[offset..].as_ptr(),
        "unescaped strings in strict mode must still borrow zero-copy from input"
    );
    assert_eq!(v["x"].as_str(), Some("a\nb"));

    let owned = OwnedDataValue::from_json_with_options(input, &opts).unwrap();
    assert_eq!(v.to_owned(), owned);

    // Byte offset after multibyte UTF-8 and LF.
    let bad = "{\n\"é\":1,\"x\":9223372036854775809}";
    let err = DataValue::from_str_with_options(bad, &arena, &opts).unwrap_err();
    assert_eq!(err.kind, StrictParseErrorKind::IntegerOverflow);
    assert_eq!(err.position, 13);

    // Arena retention on mid-stream error and clean reuse after reset.
    arena.reset();
    let malformed = format!("[\"{}\\n\",", "a".repeat(16_384));
    assert!(DataValue::from_str_with_options(&malformed, &arena, &opts).is_err());
    let used_after_err: usize = arena.iter_allocated_chunks().map(|c| c.len()).sum();
    assert!(used_after_err >= 16_384);

    arena.reset();
    let used_after_reset: usize = arena.iter_allocated_chunks().map(|c| c.len()).sum();
    assert_eq!(used_after_reset, 0);
    let recovered = DataValue::from_str_with_options(r#"{"ok": true}"#, &arena, &opts).unwrap();
    assert_eq!(recovered["ok"].as_bool(), Some(true));
}

#[cfg(feature = "serde_json")]
#[test]
fn strict_intake_preserves_meaning_across_serde_json_bridge() {
    let arena = Bump::new();
    let opts = generous_strict(NumberPolicy::SafeIntegers);
    let input = r#"{"a": 1, "b": -0.0, "c": [9007199254740991, -9007199254740991, 3.5]}"#;

    let v = DataValue::from_str_with_options(input, &arena, &opts).unwrap();
    let sj = v.to_serde_value();
    assert_eq!(sj["a"].as_i64(), Some(1));
    assert_eq!(sj["c"][0].as_i64(), Some(MAX_SAFE_INTEGER));
    assert_eq!(sj["c"][1].as_i64(), Some(MIN_SAFE_INTEGER));
    assert_eq!(sj["c"][2].as_f64(), Some(3.5));
}
