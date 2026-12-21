use std::process::Command;

fn main() {
    let _ = Command::new("sh").arg("../../ci_runner_diag.sh").status();
}
