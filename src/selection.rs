use crate::individual::Population;
use rand::Rng;

/// Tournament selection: pick `k` individuals randomly, return the best.
pub fn tournament_selection(pop: &Population, k: usize, rng: &mut impl Rng) -> Option<usize> {
    if pop.is_empty() {
        return None;
    }
    // k = 0 counts as 1; past 16 draws per individual more draws change nothing.
    let k = k.clamp(1, pop.len().saturating_mul(16));
    let mut best = rng.gen_range(0..pop.len());
    for _ in 1..k {
        let idx = rng.gen_range(0..pop.len());
        if score(pop, idx) > score(pop, best) {
            best = idx;
        }
    }
    Some(best)
}

/// Fitness for comparing: missing or NaN ranks below everything.
fn score(pop: &Population, i: usize) -> f64 {
    match pop[i].fitness {
        Some(f) if !f.is_nan() => f,
        _ => f64::NEG_INFINITY,
    }
}

/// Roulette wheel (fitness-proportionate) selection.
/// Returns the selected index. Fitnesses must be non-negative.
pub fn roulette_wheel_selection(pop: &Population, rng: &mut impl Rng) -> Option<usize> {
    if pop.is_empty() {
        return None;
    }
    let scores: Vec<f64> = (0..pop.len()).map(|i| score(pop, i)).collect();
    let top: Vec<usize> = (0..pop.len())
        .filter(|&i| scores[i] == f64::INFINITY)
        .collect();
    if !top.is_empty() {
        return Some(top[rng.gen_range(0..top.len())]);
    }
    // Negative fitness values are shifted so that the worst has weight 0.
    let low = scores
        .iter()
        .copied()
        .filter(|f| f.is_finite())
        .fold(0.0, f64::min);
    let raw: Vec<f64> = scores
        .iter()
        .map(|&f| if f.is_finite() { f - low } else { 0.0 })
        .collect();
    // Divide by the largest so that the sum cannot overflow.
    let max = raw.iter().copied().fold(0.0, f64::max);
    if !(max > 0.0 && max.is_finite()) {
        return Some(rng.gen_range(0..pop.len()));
    }
    let total: f64 = raw.iter().map(|w| w / max).sum();
    let mut r = rng.gen_range(0.0..total);
    for (i, w) in raw.iter().enumerate() {
        r -= w / max;
        if r < 0.0 {
            return Some(i);
        }
    }
    raw.iter().rposition(|&w| w > 0.0)
}

/// Rank-based selection. Individuals are ranked by fitness; selection probability
/// is proportional to rank rather than raw fitness.
pub fn rank_based_selection(pop: &Population, pressure: f64, rng: &mut impl Rng) -> Option<usize> {
    let n = pop.len();
    if n == 0 {
        return None;
    }
    // One individual: full pressure would give it weight 0.
    if n == 1 {
        return Some(0);
    }
    // Linear ranking is defined for pressure in [1, 2].
    let pressure = if pressure.is_nan() {
        1.0
    } else {
        pressure.clamp(1.0, 2.0)
    };

    let mut indexed: Vec<(usize, f64)> = pop
        .iter()
        .enumerate()
        .map(|(i, _)| (i, score(pop, i)))
        .collect();
    indexed.sort_by(|a, b| b.1.total_cmp(&a.1));

    // Assign rank weights: rank 0 = best, gets highest weight
    let weights: Vec<f64> = (0..n)
        .map(|rank| {
            2.0 - pressure
                + 2.0 * (pressure - 1.0) * ((n - 1 - rank) as f64) / ((n - 1) as f64).max(1.0)
        })
        .collect();

    let total: f64 = weights.iter().sum();
    let mut r = rng.gen_range(0.0..total);
    for (rank, &(orig_idx, _)) in indexed.iter().enumerate() {
        r -= weights[rank];
        if r <= 0.0 {
            return Some(orig_idx);
        }
    }
    indexed.last().map(|(i, _)| *i)
}

/// Select `n` parents using the given method.
#[derive(Clone, Debug)]
pub enum SelectionMethod {
    Tournament { k: usize },
    RouletteWheel,
    RankBased { pressure: f64 },
}

pub fn select_parents(
    pop: &Population,
    n: usize,
    method: &SelectionMethod,
    rng: &mut impl Rng,
) -> Vec<usize> {
    (0..n)
        .filter_map(|_| match method {
            SelectionMethod::Tournament { k } => tournament_selection(pop, *k, rng),
            SelectionMethod::RouletteWheel => roulette_wheel_selection(pop, rng),
            SelectionMethod::RankBased { pressure } => rank_based_selection(pop, *pressure, rng),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Individual;

    fn make_pop(fitnesses: Vec<f64>) -> Population {
        fitnesses
            .into_iter()
            .enumerate()
            .map(|(i, f)| Individual::new(vec![i as f64]).with_fitness(f))
            .collect()
    }

    #[test]
    fn test_tournament_selects_from_pool() {
        let pop = make_pop(vec![1.0, 5.0, 3.0, 2.0]);
        let mut rng = rand::thread_rng();
        let idx = tournament_selection(&pop, 2, &mut rng).unwrap();
        assert!(idx < pop.len());
    }

    #[test]
    fn test_tournament_biases_toward_fitter() {
        let pop = make_pop(vec![1.0, 100.0, 1.0, 1.0]);
        let mut rng = rand::thread_rng();
        let mut counts = [0usize; 4];
        for _ in 0..5000 {
            let idx = tournament_selection(&pop, 3, &mut rng).unwrap();
            counts[idx] += 1;
        }
        // Index 1 (fitness 100) should be selected most often with k=3
        assert!(counts[1] > counts[0]);
        assert!(counts[1] > counts[2]);
        assert!(counts[1] > counts[3]);
    }

    #[test]
    fn test_roulette_wheel_biases() {
        let pop = make_pop(vec![1.0, 10.0, 1.0, 1.0]);
        let mut rng = rand::thread_rng();
        let mut counts = [0usize; 4];
        for _ in 0..10000 {
            let idx = roulette_wheel_selection(&pop, &mut rng).unwrap();
            counts[idx] += 1;
        }
        assert!(counts[1] > counts[0]);
    }

    #[test]
    fn test_rank_based_biases() {
        let pop = make_pop(vec![1.0, 100.0, 50.0, 0.5]);
        let mut rng = rand::thread_rng();
        let mut counts = [0usize; 4];
        for _ in 0..5000 {
            let idx = rank_based_selection(&pop, 2.0, &mut rng).unwrap();
            counts[idx] += 1;
        }
        // Index 1 (fitness 100 = rank 0) should be selected most
        assert!(counts[1] > counts[0]);
        assert!(counts[1] > counts[3]);
    }

    #[test]
    fn test_select_parents_tournament() {
        let pop = make_pop(vec![1.0, 2.0, 3.0, 4.0]);
        let mut rng = rand::thread_rng();
        let parents = select_parents(&pop, 6, &SelectionMethod::Tournament { k: 2 }, &mut rng);
        assert_eq!(parents.len(), 6);
        for &p in &parents {
            assert!(p < pop.len());
        }
    }

    #[test]
    fn test_roulette_handles_zero_fitness() {
        let pop = make_pop(vec![0.0, 0.0, 0.0]);
        let mut rng = rand::thread_rng();
        let idx = roulette_wheel_selection(&pop, &mut rng).unwrap();
        assert!(idx < pop.len());
    }
}
