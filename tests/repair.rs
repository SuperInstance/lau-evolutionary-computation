#![allow(clippy::type_complexity)]

use lau_evolutionary_computation::*;
use rand::{rngs::StdRng, SeedableRng};
use std::cell::RefCell;
use std::rc::Rc;

#[test]
fn nsga2_tournament_keeps_the_better_parent() {
    let seen = Rc::new(RefCell::new(Vec::new()));
    let log = seen.clone();
    let f: Box<dyn Fn(&[f64]) -> f64> = Box::new(move |x| {
        log.borrow_mut().push(x[0]);
        x[0]
    });
    let cfg = NSGA2Config {
        pop_size: 400,
        genome_len: 1,
        bounds: vec![(0.0, 1.0)],
        max_generations: 1,
        crossover_rate: 0.0,
        mutation_sigma: 0.0,
        mutation_rate: 0.0,
    };
    run_nsga2(&cfg, &[f]).unwrap();
    let s = seen.borrow();
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    // Children are copies of parents picked by tournament on "larger is better".
    assert!(mean(&s[400..800]) > mean(&s[..400]) + 0.08);
}

#[test]
fn nan_is_not_on_the_pareto_front() {
    let mk = |o: Vec<f64>| Individual::new(vec![0.0]).with_objectives(o);
    let pop = vec![mk(vec![f64::NAN, 9.0]), mk(vec![1.0, 1.0])];
    assert_eq!(extract_pareto_front(&pop), vec![1]);
}

#[test]
fn a_saved_individual_loads_again() {
    let mut a = Individual::new(vec![1.0]).with_fitness(f64::NEG_INFINITY);
    a.crowding_distance = f64::INFINITY;
    let b: Individual = serde_json::from_str(&serde_json::to_string(&a).unwrap()).unwrap();
    assert_eq!(b.fitness, Some(f64::NEG_INFINITY));
    assert_eq!(b.crowding_distance, f64::INFINITY);
}

#[test]
fn short_genomes_do_not_panic() {
    let a = Individual::new(vec![1.0]);
    let mut rng = StdRng::seed_from_u64(1);
    let (c, _) = single_point_crossover(&a, &a, &mut rng);
    assert_eq!(c.genome, vec![1.0]);
}

#[test]
fn sharing_makes_crowded_negative_fitness_worse() {
    let mut pop = vec![Individual::new(vec![0.0]).with_fitness(-4.0); 2];
    fitness_sharing(&mut pop, 1.0);
    assert_eq!(pop[0].fitness, Some(-8.0));
}

#[test]
fn empty_and_unknown_are_not_the_optimum() {
    assert!(sphere(&[]).is_nan());
    assert!(rosenbrock(&[1.0]).is_nan());
    let t = GPTree::Terminal(GPTerminal::Var("y".into()));
    assert!(t.eval(&Default::default()).is_nan());
}

#[test]
fn roulette_prefers_the_better_of_negative_values() {
    let pop = vec![
        Individual::new(vec![0.0]).with_fitness(-100.0),
        Individual::new(vec![1.0]).with_fitness(-1.0),
    ];
    let mut rng = StdRng::seed_from_u64(2);
    let p = SelectionMethod::RouletteWheel;
    let picks = select_parents(&pop, 200, &p, &mut rng);
    assert!(picks.iter().filter(|&&i| i == 1).count() > 190);
}

#[test]
fn ga_stays_inside_its_bounds() {
    let cfg = GAConfig {
        pop_size: 20,
        genome_len: 3,
        bounds: vec![(0.0, 1.0); 3],
        max_generations: 30,
        mutation: MutationMethod::Gaussian {
            rate: 1.0,
            sigma: 1.0,
        },
        ..Default::default()
    };
    let r = run_ga(&cfg, &|x| x.iter().sum());
    let r = r.unwrap();
    assert!(r
        .best_individual
        .genome
        .iter()
        .all(|g| (0.0..=1.0).contains(g)));
}

#[test]
fn rank_selection_over_one_individual_at_full_pressure() {
    use lau_evolutionary_computation::{rank_based_selection, Individual};
    let pop = vec![Individual::new(vec![0.0]).with_fitness(1.0)];
    let mut rng = rand::thread_rng();
    assert_eq!(rank_based_selection(&pop, 2.0, &mut rng), Some(0));
}
