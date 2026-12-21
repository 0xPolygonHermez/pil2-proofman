#[cfg(feature = "std")]
macro_rules! v_debug {
    ($($arg:tt)*) => { tracing::debug!($($arg)*) };
}

// The arguments are still type-checked and used, so a no_std build warns about nothing std does not.
#[cfg(not(feature = "std"))]
macro_rules! v_debug {
    ($($arg:tt)*) => {{
        let _ = core::format_args!($($arg)*);
    }};
}

#[cfg(feature = "std")]
macro_rules! v_error {
    ($($arg:tt)*) => { tracing::error!($($arg)*) };
}

#[cfg(not(feature = "std"))]
macro_rules! v_error {
    ($($arg:tt)*) => {{
        let _ = core::format_args!($($arg)*);
    }};
}
