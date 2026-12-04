use std::{env, fmt::Display};

pub const TARGETS: [f64; 3] = [1e-2, 1e-4, 1e-8];
pub const HIT_COLUMNS: &str = "hit_1e_2,hit_1e_4,hit_1e_8";

#[derive(Clone, Copy, Default)]
pub struct TargetHits([Option<usize>; TARGETS.len()]);

impl TargetHits {
    pub fn record(&mut self, calls: usize, gap: f64) {
        for (hit, target) in self.0.iter_mut().zip(TARGETS) {
            if gap <= target {
                hit.get_or_insert(calls);
            }
        }
    }

    pub fn csv_fields(self) -> String {
        self.0.map(csv_optional).join(",")
    }
}

pub fn csv_optional<T: Display>(value: Option<T>) -> String {
    value.map_or_else(String::new, |value| value.to_string())
}

pub fn budget_from_args(default: usize) -> Result<usize, String> {
    let mut args = env::args().skip(1);
    match (args.next().as_deref(), args.next(), args.next()) {
        (None, None, None) => Ok(default),
        (Some("--budget"), Some(budget), None) => budget
            .parse()
            .map_err(|_| "--budget needs a nonnegative integer".into()),
        _ => Err("expected no arguments or --budget N".into()),
    }
}
