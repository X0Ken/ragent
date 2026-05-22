use std::path::PathBuf;

pub fn ragent_home() -> PathBuf {
    if let Ok(path) = std::env::var("RAGENT_HOME") {
        return PathBuf::from(path);
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home).join(".ragent");
    }
    PathBuf::from(".ragent")
}
