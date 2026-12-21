use alloc::string::String;
use core::fmt;

#[derive(Debug)]
pub enum MlError {
    SumcheckRound { round: usize },
    FinalCheck(String),
    MerklePath(String),
    FoldConsistency { query: usize, level: usize },
    Constraint(String, usize),
    Malformed(String),
    Unsupported(String),
    Io(String),
}

impl fmt::Display for MlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MlError::SumcheckRound { round } => {
                write!(f, "sumcheck round {round} inconsistent: g(0) + g(1) != previous claim")
            }
            MlError::FinalCheck(s) => write!(f, "final sumcheck check failed: {s}"),
            MlError::MerklePath(s) => write!(f, "merkle path verification failed ({s})"),
            MlError::FoldConsistency { query, level } => {
                write!(f, "FRI fold consistency check failed at query {query}, level {level}")
            }
            MlError::Constraint(s, c) => write!(f, "constraint {c} does not vanish: {s}"),
            MlError::Malformed(s) => write!(f, "malformed proof: {s}"),
            MlError::Unsupported(s) => write!(f, "unsupported: {s}"),
            MlError::Io(s) => write!(f, "io error: {s}"),
        }
    }
}

impl core::error::Error for MlError {}
