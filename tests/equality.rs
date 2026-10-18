//! `PartialEq` must be an equivalence relation over every value the crate
//! can hold, objects that repeat a key included (issue #3), and the arena
//! and owned sides must agree.

use std::collections::BTreeMap;

use bumpalo::Bump;
use datavalue_rs::{DataValue, NumberValue, OwnedDataValue as V};

fn obj(pairs: &[(&str, V)]) -> V {
    V::Object(
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect(),
    )
}

fn int(i: i64) -> V {
    V::Number(NumberValue::Integer(i))
}

#[test]
fn issue_3_reflexive_with_repeated_key() {
    let dup = obj(&[("b", int(1)), ("b", int(2))]);
    assert_eq!(dup, dup.clone());

    let arena = Bump::new();
    assert_eq!(dup.view_in(&arena), dup.view_in(&arena));
}

#[test]
fn issue_3_symmetric_with_repeated_key() {
    let x = obj(&[("a", int(1)), ("a", int(1))]);
    let y = obj(&[("a", int(1)), ("b", int(2))]);
    assert_ne!(x, y);
    assert_ne!(y, x);

    let arena = Bump::new();
    assert_ne!(x.view_in(&arena), y.view_in(&arena));
    assert_ne!(y.view_in(&arena), x.view_in(&arena));
}

#[test]
fn repeats_of_a_key_compare_in_order() {
    // Distinct keys: order-insensitive, as before.
    assert_eq!(
        obj(&[("a", int(1)), ("b", int(2))]),
        obj(&[("b", int(2)), ("a", int(1))])
    );
    // Repeats of one key: in order, so lookup (first occurrence) agrees.
    let x = obj(&[("a", int(1)), ("a", int(2))]);
    let y = obj(&[("a", int(2)), ("a", int(1))]);
    assert_ne!(x, y);
    assert_ne!(x["a"], y["a"]);
    // Other keys may move freely between the repeats.
    assert_eq!(
        obj(&[("a", int(1)), ("b", int(3)), ("a", int(2))]),
        obj(&[("b", int(3)), ("a", int(1)), ("a", int(2))])
    );
}

#[test]
fn repeated_keys_through_every_entry_point() {
    let json = r#"{"a":1,"b":true,"a":2}"#;
    let same = r#"{"b":true,"a":1,"a":2}"#;
    let swapped = r#"{"a":2,"b":true,"a":1}"#;

    let arena = Bump::new();
    let p = |s| DataValue::from_str(s, &arena).unwrap();
    assert_eq!(p(json), p(json));
    assert_eq!(p(json), p(same));
    assert_ne!(p(json), p(swapped));

    let o = |s| V::from_json(s).unwrap();
    assert_eq!(o(json), o(json));
    assert_eq!(o(json), o(same));
    assert_ne!(o(json), o(swapped));
    assert_eq!(o(json).view_in(&arena), p(json));
    assert_eq!(o(json).to_arena(&arena), p(same));

    #[cfg(feature = "serde_json")]
    {
        let s = |s| serde_json::from_str::<V>(s).unwrap();
        assert_eq!(s(json), s(json));
        assert_eq!(s(json), o(same));
        assert_ne!(s(json), s(swapped));
    }
}

#[test]
fn wide_objects_beyond_inline_bitset() {
    // > 64 pairs takes the heap bitset; reverse order defeats the fast path.
    let pairs: Vec<(String, V)> = (0..150).map(|i| (format!("k{}", i % 70), int(i))).collect();
    let mut rev = pairs.clone();
    rev.reverse();
    let x = V::Object(pairs.clone());
    assert_eq!(x, x.clone());
    // Reversing reorders the repeats of each key, so it is not equal...
    assert_ne!(x, V::Object(rev.clone()));
    // ...but moving whole keys around keeps each key's repeats in order.
    let mut by_key = pairs.clone();
    by_key.sort_by(|a, b| b.0.cmp(&a.0)); // stable: repeats keep their order
    assert_eq!(x, V::Object(by_key.clone()));

    let arena = Bump::new();
    assert_eq!(x.view_in(&arena), V::Object(by_key).view_in(&arena));
    assert_ne!(x.view_in(&arena), V::Object(rev).view_in(&arena));
}

/// Reference model: for each key, the sequence of its values.
fn model(v: &V) -> BTreeMap<&str, Vec<&V>> {
    let mut m: BTreeMap<&str, Vec<&V>> = BTreeMap::new();
    for (k, v) in v.as_object().unwrap() {
        m.entry(k.as_str()).or_default().push(v);
    }
    m
}

#[test]
fn exhaustive_small_objects_form_an_equivalence() {
    let keys = ["a", "b"];
    let values = [
        int(1),
        V::Number(NumberValue::Float(1.0)), // equal to int(1)
        int(2),
        obj(&[("a", int(1)), ("a", int(2))]),
        obj(&[("a", int(2)), ("a", int(1))]),
    ];
    let pairs: Vec<(&str, V)> = keys
        .iter()
        .flat_map(|k| values.iter().map(move |v| (*k, v.clone())))
        .collect();

    // Every object of 0..=3 pairs drawn from `pairs`.
    let mut objects: Vec<V> = vec![obj(&[])];
    let mut layer: Vec<Vec<(&str, V)>> = vec![vec![]];
    for _ in 0..3 {
        layer = layer
            .iter()
            .flat_map(|prefix| {
                pairs.iter().map(move |p| {
                    let mut next = prefix.clone();
                    next.push(p.clone());
                    next
                })
            })
            .collect();
        objects.extend(layer.iter().map(|ps| obj(ps)));
    }

    let arena = Bump::new();
    let views: Vec<DataValue> = objects.iter().map(|o| o.view_in(&arena)).collect();
    let n = objects.len();
    let eq: Vec<Vec<bool>> = (0..n)
        .map(|i| (0..n).map(|j| objects[i] == objects[j]).collect())
        .collect();

    for i in 0..n {
        assert!(eq[i][i], "not reflexive: {}", objects[i]);
        for j in 0..n {
            let (x, y) = (&objects[i], &objects[j]);
            assert_eq!(eq[i][j], eq[j][i], "not symmetric: {x} vs {y}");
            assert_eq!(
                eq[i][j],
                views[i] == views[j],
                "arena disagrees: {x} vs {y}"
            );

            let (mx, my) = (model(x), model(y));
            let expected = mx.len() == my.len()
                && mx
                    .iter()
                    .all(|(k, xs)| my.get(k).is_some_and(|ys| xs == ys));
            assert_eq!(eq[i][j], expected, "model disagrees: {x} vs {y}");

            if eq[i][j] {
                // Transitive: equal values have the same equal-set.
                assert_eq!(eq[i], eq[j], "not transitive via {x} == {y}");
                for k in keys {
                    assert_eq!(x[k], y[k], "lookup disagrees on {k}: {x} vs {y}");
                }
            }
        }
    }
}

#[test]
fn numbers_compare_exactly_inside_values() {
    // 2^53 + 1 rounds to 2^53 as f64. Comparing through `as f64` made both
    // integers equal the float while differing from each other.
    let two_53 = 9_007_199_254_740_992_i64;
    let f = V::Number(NumberValue::Float(two_53 as f64));
    assert_eq!(int(two_53), f);
    assert_ne!(int(two_53 + 1), f);
    assert_ne!(f, int(two_53 + 1));
    assert_ne!(obj(&[("n", int(two_53 + 1))]), obj(&[("n", f.clone())]));

    // i64::MAX + 1 overflows to Float(2^63): one more, not equal.
    let max = NumberValue::Integer(i64::MAX);
    let next = max.add(&NumberValue::Integer(1));
    assert_ne!(V::Number(max), V::Number(next));
}
