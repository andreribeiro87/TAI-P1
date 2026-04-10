use std::collections::HashSet;

/// Returns the shortest human-readable form of a metric value for bar annotations.
pub(super) fn format_bar_value(v: f64) -> String {
    if v >= 100.0 {
        format!("{:.0}", v)
    } else if v >= 10.0 {
        format!("{:.1}", v)
    } else if v >= 1.0 {
        format!("{:.2}", v)
    } else {
        format!("{:.3}", v)
    }
}

/// Returns the items of `iter` deduplicated while preserving first-seen order.
pub(super) fn unique_ordered<'a>(iter: impl Iterator<Item = &'a str>) -> Vec<&'a str> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for s in iter {
        if seen.insert(s) {
            out.push(s);
        }
    }
    out
}
