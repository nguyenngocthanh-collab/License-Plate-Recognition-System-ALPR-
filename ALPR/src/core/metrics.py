import re


def normalize_plate_text(text: str | None) -> str:
    """Normalize license plate text to uppercase alphanumeric characters."""
    if not text:
        return ""
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def levenshtein_distance(source: str, target: str) -> int:
    """Compute Levenshtein edit distance D(i, j) per Report Section 2.7.2."""
    m, n = len(source), len(target)
    if m == 0:
        return n
    if n == 0:
        return m

    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if source[i - 1] == target[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )

    return dp[m][n]


def character_accuracy(predicted: str | None, ground_truth: str) -> float:
    """Compute character-level accuracy percentage (0-100%) using normalized strings."""
    gt_norm = normalize_plate_text(ground_truth)
    if not gt_norm:
        return 0.0
    pred_norm = normalize_plate_text(predicted)
    dist = levenshtein_distance(pred_norm, gt_norm)
    correct = max(0, len(gt_norm) - dist)
    return (correct / len(gt_norm)) * 100.0


def is_sequence_match(predicted: str | None, ground_truth: str) -> bool:
    """Check exact sequence match after standard alphanumeric normalization."""
    gt_norm = normalize_plate_text(ground_truth)
    pred_norm = normalize_plate_text(predicted)
    return bool(gt_norm) and pred_norm == gt_norm
