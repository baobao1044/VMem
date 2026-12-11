// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

use std::collections::HashMap;

/// FDP / MiDAS lifetime temperature streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum StreamTemp {
    HotMetadata = 0,
    WarmMutable = 1,
    CoolData = 2,
    ColdArchive = 3,
}

impl StreamTemp {
    /// Converts a raw byte tag into a `StreamTemp`, if valid.
    pub fn from_u8(val: u8) -> Option<Self> {
        match val {
            0 => Some(Self::HotMetadata),
            1 => Some(Self::WarmMutable),
            2 => Some(Self::CoolData),
            3 => Some(Self::ColdArchive),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct KeyHistory {
    last_tick: u64,
    ema_interval: f64,
    update_count: u32,
    state: StreamTemp,
}

/// MiDAS + FDP Lifetime Stream Classifier.
///
/// Models per-key update-interval distributions (log-bucketed histogram + EMA)
/// and a 4-state Markov transition matrix so frequently invalidated blocks
/// are isolated from cold write-once archive blocks.
#[derive(Debug, Clone)]
pub struct MidasClassifier {
    keys: HashMap<u64, KeyHistory>,
    interval_hist: [u64; 32],
    total_intervals: u64,
    transition_counts: [[u64; 4]; 4],
    stream_counts: [u64; 4],
}

impl Default for MidasClassifier {
    fn default() -> Self {
        Self::new()
    }
}

impl MidasClassifier {
    /// Creates a new `MidasClassifier` with empty history and uniform priors.
    pub fn new() -> Self {
        Self {
            keys: HashMap::new(),
            interval_hist: [0; 32],
            total_intervals: 0,
            transition_counts: [[0; 4]; 4],
            stream_counts: [0; 4],
        }
    }

    /// Records a write/update for `key_hash` at `now_tick` and returns its
    /// assigned FDP `StreamTemp`.
    pub fn record_and_classify(
        &mut self,
        key_hash: u64,
        now_tick: u64,
        is_metadata: bool,
    ) -> StreamTemp {
        if let Some(entry) = self.keys.get_mut(&key_hash) {
            let dt = now_tick.saturating_sub(entry.last_tick);
            let bucket = Self::interval_bucket(dt);
            self.interval_hist[bucket] += 1;
            self.total_intervals += 1;

            if entry.update_count == 1 {
                entry.ema_interval = dt as f64;
            } else {
                // EWMA smoothing over update intervals
                entry.ema_interval = 0.5 * (dt as f64) + 0.5 * entry.ema_interval;
            }
            entry.last_tick = now_tick;
            entry.update_count = entry.update_count.saturating_add(1);

            let prev = entry.state;
            let candidate = if is_metadata {
                StreamTemp::HotMetadata
            } else {
                Self::classify_by_interval(
                    entry.ema_interval,
                    entry.update_count,
                    &self.interval_hist,
                    self.total_intervals,
                )
            };

            // Markov transition hysteresis: avoid sudden 2+ step demotions on a
            // single noisy interval when prior state had strong persistence.
            let next = Self::apply_markov_step(prev, candidate, &self.transition_counts);
            self.transition_counts[prev as usize][next as usize] += 1;
            entry.state = next;
            self.stream_counts[next as usize] += 1;
            next
        } else {
            let initial = if is_metadata {
                StreamTemp::HotMetadata
            } else {
                // Write-once / first-seen bulk data defaults to ColdArchive
                // until a subsequent invalidation/update proves mutability.
                StreamTemp::ColdArchive
            };
            self.keys.insert(
                key_hash,
                KeyHistory {
                    last_tick: now_tick,
                    ema_interval: 0.0,
                    update_count: 1,
                    state: initial,
                },
            );
            self.stream_counts[initial as usize] += 1;
            initial
        }
    }

    /// Returns the empirical Markov transition probability matrix `P(next | prev)`.
    pub fn transition_matrix(&self) -> [[f64; 4]; 4] {
        let mut mat = [[0.0_f64; 4]; 4];
        for (i, row) in self.transition_counts.iter().enumerate() {
            let sum: u64 = row.iter().sum();
            if sum > 0 {
                for (j, &c) in row.iter().enumerate() {
                    mat[i][j] = c as f64 / sum as f64;
                }
            }
        }
        mat
    }

    /// Returns cumulative classifications per stream `[Hot, Warm, Cool, Cold]`.
    pub fn stream_counts(&self) -> [u64; 4] {
        self.stream_counts
    }

    #[inline]
    fn interval_bucket(dt: u64) -> usize {
        if dt == 0 {
            0
        } else {
            (63 - dt.leading_zeros() as usize).min(31)
        }
    }

    fn quantile_threshold(hist: &[u64; 32], total: u64, num: u64, den: u64) -> f64 {
        if total == 0 {
            return 0.0;
        }
        let target = (total * num).div_ceil(den);
        let mut acc = 0u64;
        for (b, &count) in hist.iter().enumerate() {
            acc += count;
            if acc >= target {
                return (1u64 << b) as f64;
            }
        }
        (1u64 << 31) as f64
    }

    fn classify_by_interval(
        ema_interval: f64,
        update_count: u32,
        hist: &[u64; 32],
        total_intervals: u64,
    ) -> StreamTemp {
        // Combine fixed physical timescales with empirical distribution quantiles
        // once enough update intervals have been observed.
        let (warm_cut, cool_cut) = if total_intervals >= 32 {
            let q50 = Self::quantile_threshold(hist, total_intervals, 1, 2);
            let q80 = Self::quantile_threshold(hist, total_intervals, 4, 5);
            (q50.clamp(16.0, 512.0), q80.clamp(256.0, 8192.0))
        } else {
            (128.0, 2048.0)
        };

        if update_count >= 8 && ema_interval <= 8.0 {
            StreamTemp::HotMetadata
        } else if ema_interval <= warm_cut {
            StreamTemp::WarmMutable
        } else if ema_interval <= cool_cut {
            StreamTemp::CoolData
        } else {
            StreamTemp::ColdArchive
        }
    }

    fn apply_markov_step(
        prev: StreamTemp,
        candidate: StreamTemp,
        transitions: &[[u64; 4]; 4],
    ) -> StreamTemp {
        let p = prev as u8;
        let c = candidate as u8;
        if c == 0 {
            return StreamTemp::HotMetadata;
        }
        // Promotions (hotter) happen immediately; demotions (colder) step at most
        // one level at a time if the Markov chain shows strong stay-in-state bias.
        if c > p + 1 {
            let row = &transitions[p as usize];
            let stay = row[p as usize];
            let total: u64 = row.iter().sum();
            if total >= 4 && stay * 2 >= total {
                return StreamTemp::from_u8(p + 1).unwrap_or(candidate);
            }
        }
        candidate
    }
}
