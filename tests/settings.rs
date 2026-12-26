use lau_evolutionary_computation::*;

#[test]
fn settings_that_cannot_run_are_errors() {
    for (pop_size, strategy) in [
        (3, DEStrategy::Rand1Bin { f: 0.8, cr: 0.9 }),
        (5, DEStrategy::Rand2Bin { f: 0.8, cr: 0.9 }),
        (2, DEStrategy::Best1Bin { f: 0.8, cr: 0.9 }),
    ] {
        let cfg = DEConfig {
            pop_size,
            strategy,
            ..Default::default()
        };
        assert!(run_de(&cfg, &sphere).is_err());
    }
    let cfg = GAConfig {
        bounds: vec![(0.0, 1.0); 2],
        ..Default::default()
    };
    assert!(run_ga(&cfg, &sphere).is_err());
    assert!(run_ga(&GAConfig::default(), &|_| f64::NAN).is_err());
}
