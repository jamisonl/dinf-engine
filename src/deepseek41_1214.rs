//! Immutable public DeepSeek-V4.1-Flash-1214 Q2_K_S artifact identity;
//! text-only native profile.
//! Source: ggml-org/DeepSeek-V4.1-Flash-1214-GGUF.
pub const REVISION: &str = "82dd7161eb985b16fb3035f434a359398c3888fa";
pub const MODEL_ID: &str = "deepseek-v4.1-flash-1214-q2ks";
pub const PREFIX: &str = "DeepSeek-V4.1-Flash-1214-Q2_K_S";
pub const ENGRAM_PART_INDEX: usize = 4;

pub(crate) fn is_entry(path: &std::path::Path) -> bool {
    path.file_name().and_then(|s| s.to_str())
        == Some(format!("{PREFIX}-00001-of-00006.gguf").as_str())
}

/// In canonical split order (`split.no = 0..6`, `split.tensors.count = 1043`).
/// Part 5 (`split.no = 4`) carries the disk-only IQ4_NL Engram table.
pub const PARTS: [(u64, &str); 6] = [
    (
        5_779_040,
        "219a2ffa33dafb68fe1fb4c354e947cba79c08b13d350955b22bfc2074d3a0b0",
    ),
    (
        60_940_618_816,
        "511c2e9b9fea00da39fbc3aa5558544ec229f7659a067f5b638a66aa517b5bbd",
    ),
    (
        60_940_618_848,
        "a98ee28553a0302d46b357564196de156b9e9871e6da3e9c7bff2aa1fea404e0",
    ),
    (
        56_481_549_184,
        "d6e673d72959b7397a8d902b619c55f5b11ce7a671ef4c7df1f2f056b8b8b11e",
    ),
    (
        110_595_290_592,
        "3cdd2f60798e829eb1c826ed78ce6b93b8406de0c12e3ac6b3649706b673bbe8",
    ),
    (
        9_050_416_192,
        "6c3ec8d115d69901d59e28e44c455a25ef0bd122d780b8b2dfcc265ad04cd9af",
    ),
];
