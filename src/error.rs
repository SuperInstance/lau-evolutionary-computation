/// A setting or a value that the library cannot work with.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvoError(pub String);

impl std::fmt::Display for EvoError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for EvoError {}

pub(crate) fn require(ok: bool, what: &str) -> Result<(), EvoError> {
    if ok {
        Ok(())
    } else {
        Err(EvoError(what.to_string()))
    }
}

/// Most genes (population size times genome length) a run will hold.
pub(crate) const MAX_GENES: usize = 10_000_000;

pub(crate) fn check_shape(
    pop_size: usize,
    genome_len: usize,
    bounds: &[(f64, f64)],
) -> Result<(), EvoError> {
    require(pop_size >= 1, "pop_size must be at least 1")?;
    require(genome_len >= 1, "genome_len must be at least 1")?;
    require(
        pop_size.saturating_mul(genome_len) <= MAX_GENES,
        "pop_size * genome_len is over 10 million",
    )?;
    check_bounds(genome_len, bounds)
}

pub(crate) fn check_bounds(len: usize, bounds: &[(f64, f64)]) -> Result<(), EvoError> {
    require(bounds.len() >= len, "fewer bounds than genes")?;
    require(
        bounds[..len]
            .iter()
            .all(|&(lo, hi)| lo < hi && (hi - lo).is_finite()),
        "each bound needs finite lo < hi",
    )
}
