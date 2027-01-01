#![allow(clippy::type_complexity, clippy::manual_memcpy, clippy::while_let_loop)]

pub mod crossover;
pub mod de;
pub mod diversity;
mod error;
pub mod fitness;
pub mod ga;
pub mod gp;
pub mod individual;
pub mod mutation;
pub mod nsga2;
mod num;
pub mod selection;

pub use crossover::*;
pub use de::*;
pub use diversity::*;
pub use error::EvoError;
pub use fitness::*;
pub use ga::*;
pub use gp::*;
pub use individual::*;
pub use mutation::*;
pub use nsga2::*;
pub use selection::*;
