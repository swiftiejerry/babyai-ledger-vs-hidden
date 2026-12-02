"""Pure-data paired statistics for the frozen V3 five-arm design."""

from __future__ import annotations

import math


class StatisticsContractError(ValueError):
    pass


def _strict_count(value, name, maximum=None):
    if type(value) is not int or value < 0 or (maximum is not None and value > maximum):
        raise StatisticsContractError(f"{name} must be an integer count in range")


def _beta_continued_fraction(a, b, x):
    """Numerical Recipes continued fraction for the incomplete beta function."""
    max_iterations = 300
    epsilon = 3.0e-14
    floor = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < floor:
        d = floor
    d = 1.0 / d
    result = d
    for m in range(1, max_iterations + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < floor:
            d = floor
        c = 1.0 + aa / c
        if abs(c) < floor:
            c = floor
        d = 1.0 / d
        result *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < floor:
            d = floor
        c = 1.0 + aa / c
        if abs(c) < floor:
            c = floor
        d = 1.0 / d
        delta = d * c
        result *= delta
        if abs(delta - 1.0) <= epsilon:
            return result
    raise StatisticsContractError("incomplete beta continued fraction did not converge")


def _regularized_incomplete_beta(x, a, b):
    if not 0.0 <= x <= 1.0 or a <= 0 or b <= 0:
        raise StatisticsContractError("invalid beta CDF arguments")
    if x == 0.0:
        return 0.0
    if x == 1.0:
        return 1.0
    log_term = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    front = math.exp(log_term)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _beta_continued_fraction(a, b, x) / a
    return 1.0 - front * _beta_continued_fraction(b, a, 1.0 - x) / b


def _beta_quantile(probability, a, b):
    if not 0.0 < probability < 1.0:
        if probability == 0.0:
            return 0.0
        if probability == 1.0:
            return 1.0
        raise StatisticsContractError("beta quantile probability must be in [0, 1]")
    low, high = 0.0, 1.0
    for _ in range(100):
        midpoint = (low + high) / 2.0
        cdf = _regularized_incomplete_beta(midpoint, a, b)
        if cdf < probability:
            low = midpoint
        else:
            high = midpoint
    return (low + high) / 2.0


def clopper_pearson_lower(successes, trials, tail_alpha):
    _strict_count(successes, "successes")
    _strict_count(trials, "trials", maximum=None)
    if trials < 1 or successes > trials:
        raise StatisticsContractError("require 0 <= successes <= trials and trials > 0")
    if type(tail_alpha) not in (float, int) or type(tail_alpha) is bool or not 0 < tail_alpha < 1:
        raise StatisticsContractError("tail_alpha must lie strictly between zero and one")
    if successes == 0:
        return 0.0
    return _beta_quantile(float(tail_alpha), successes, trials - successes + 1)


def clopper_pearson_upper(successes, trials, tail_alpha):
    _strict_count(successes, "successes")
    _strict_count(trials, "trials")
    if trials < 1 or successes > trials:
        raise StatisticsContractError("require 0 <= successes <= trials and trials > 0")
    if type(tail_alpha) not in (float, int) or type(tail_alpha) is bool or not 0 < tail_alpha < 1:
        raise StatisticsContractError("tail_alpha must lie strictly between zero and one")
    if successes == trials:
        return 1.0
    return _beta_quantile(1.0 - float(tail_alpha), successes + 1, trials - successes)


def _margin_fraction(margin):
    """A margin as (numerator, denominator) so `Delta >= margin` is an integer test."""
    if type(margin) is not tuple or len(margin) != 2 or any(type(item) is not int or item < 1 for item in margin):
        raise StatisticsContractError("margin must be a (numerator, denominator) pair of positive ints")
    return margin


def contrast_from_counts(a, b, common_success, common_failure, n, *, tail_alpha, meaningful_margin, positive_margin_fraction):
    numerator, denominator = _margin_fraction(positive_margin_fraction)
    for name, value in (("a", a), ("b", b), ("common_success", common_success), ("common_failure", common_failure)):
        _strict_count(value, name, maximum=n)
    _strict_count(n, "n")
    if n < 1 or a + b + common_success + common_failure != n:
        raise StatisticsContractError("paired cells must be non-negative and sum to n")
    lower = clopper_pearson_lower(a, n, tail_alpha) - clopper_pearson_upper(b, n, tail_alpha)
    upper = clopper_pearson_upper(a, n, tail_alpha) - clopper_pearson_lower(b, n, tail_alpha)
    estimate = (a - b) / n
    if upper < 0:
        category = "JOINT_WORSE"
    # Delta >= 0.10 is tested as (a - b) * 10 >= n: no float rounding at the boundary.
    elif (a - b) * denominator >= numerator * n and lower > 0:
        category = "POSITIVE_INCREMENT"
    elif upper < meaningful_margin:
        category = "NO_MEANINGFUL_INCREMENT"
    else:
        category = "UNCERTAIN"
    return {
        "a": a,
        "b": b,
        "common_success": common_success,
        "common_failure": common_failure,
        "n": n,
        "estimate": estimate,
        "interval": {"lower": lower, "upper": upper},
        "category": category,
        "detectable": lower > 0,
        "mcnemar_exact_two_sided_p": exact_mcnemar_p(a, b),
    }


def exact_mcnemar_p(a, b):
    _strict_count(a, "a")
    _strict_count(b, "b")
    discordant = a + b
    if discordant == 0:
        return 1.0
    tail = min(a, b)
    probability = 0.0
    # Recurrence is stable for the small/medium discordant counts used here.
    term = 2.0 ** (-discordant)
    probability += term
    for index in range(1, tail + 1):
        term *= (discordant - index + 1) / index
        probability += term
    return min(1.0, 2.0 * probability)


def _quantile(sorted_values, probability):
    if not sorted_values:
        return None
    position = (len(sorted_values) - 1) * probability
    low = int(math.floor(position))
    high = int(math.ceil(position))
    if low == high:
        return float(sorted_values[low])
    fraction = position - low
    return float(sorted_values[low] * (1.0 - fraction) + sorted_values[high] * fraction)


def _flatten_numeric(value, output):
    if type(value) in (int, float) and type(value) is not bool:
        if not math.isfinite(value):
            raise StatisticsContractError("hidden vector contains a non-finite value")
        output.append(float(value))
    elif type(value) is list:
        for item in value:
            _flatten_numeric(item, output)
    else:
        raise StatisticsContractError("hidden vector is not a numeric list")


def _contrast(pairs, treated, comparator, *, tail_alpha, meaningful_margin, positive_margin_fraction):
    y_treated = [pair["outcomes"][treated] for pair in pairs]
    y_comparator = [pair["outcomes"][comparator] for pair in pairs]
    a = sum(left == 1 and right == 0 for left, right in zip(y_treated, y_comparator))
    b = sum(left == 0 and right == 1 for left, right in zip(y_treated, y_comparator))
    common_success = sum(left == 1 and right == 1 for left, right in zip(y_treated, y_comparator))
    common_failure = sum(left == 0 and right == 0 for left, right in zip(y_treated, y_comparator))
    return contrast_from_counts(
        a, b, common_success, common_failure, len(pairs),
        tail_alpha=tail_alpha,
        meaningful_margin=meaningful_margin,
        positive_margin_fraction=positive_margin_fraction,
    )


def summarize_pairs(pairs, parameters):
    """Apply the frozen gates, categories and branch table to recalculated pairs.

    `parameters` is the typed dict returned by `state_core.lock_parameters`.
    Thresholds are read from those numeric fields only.
    """
    if type(pairs) is not list or not pairs:
        raise StatisticsContractError("pairs must be a non-empty list")
    alpha = parameters["tail_alpha_per_bound"]
    meaningful_margin = parameters["no_meaningful_margin"]
    positive_fraction = parameters["positive_margin_fraction"]
    fault_numerator, fault_denominator = _margin_fraction(parameters["fault_damage_fraction"])
    expected_pairs = parameters["paired_opportunities"]
    ref_threshold = parameters["reference_health_min_successes"]
    min_joint_delta = parameters["fault_damage_min_delta_joint"]
    arms = ("00", "10", "01", "11", "R")

    outcomes = {arm: [pair["outcomes"][arm] for pair in pairs] for arm in arms}
    for arm, values in outcomes.items():
        if any(type(value) is not int or value not in (0, 1) for value in values):
            raise StatisticsContractError(f"invalid recalculated outcome for arm {arm}")
    n = len(pairs)
    success_counts = {arm: sum(values) for arm, values in outcomes.items()}
    h = _contrast(pairs, "11", "10", tail_alpha=alpha, meaningful_margin=meaningful_margin, positive_margin_fraction=positive_fraction)
    l = _contrast(pairs, "11", "01", tail_alpha=alpha, meaningful_margin=meaningful_margin, positive_margin_fraction=positive_fraction)
    delta_joint = (success_counts["11"] - success_counts["00"]) / n
    interaction = (
        success_counts["11"] - success_counts["10"] - success_counts["01"] + success_counts["00"]
    ) / n
    delta_ref = (success_counts["11"] - success_counts["R"]) / n

    joint_reference_mismatches = sum(
        not (
            pair["episodes"]["11"]["outcome"] == pair["episodes"]["R"]["outcome"]
            and pair["episodes"]["11"]["reward"] == pair["episodes"]["R"]["reward"]
            and pair["episodes"]["11"]["steps"] == pair["episodes"]["R"]["steps"]
        )
        for pair in pairs
    )
    technical_pass = n == expected_pairs and joint_reference_mismatches == 0
    reference_pass = success_counts["R"] >= ref_threshold
    # Integer form of delta_joint >= 0.10: (S11 - S00) * 10 >= n.
    fault_pass = (success_counts["11"] - success_counts["00"]) * fault_denominator >= fault_numerator * n
    gates = {
        "technical": {
            "pass": technical_pass,
            "pairs": n,
            "expected_pairs": expected_pairs,
            "joint_reference_mismatches": joint_reference_mismatches,
        },
        "reference_health": {"pass": reference_pass, "successes": success_counts["R"], "minimum": ref_threshold},
        "fault_damage": {"pass": fault_pass, "delta_joint": delta_joint, "minimum": min_joint_delta},
    }

    both_success_diffs = [
        pair["episodes"]["10"]["steps"] - pair["episodes"]["11"]["steps"]
        for pair in pairs
        if pair["outcomes"]["10"] == 1 and pair["outcomes"]["11"] == 1
    ]
    sorted_diffs = sorted(both_success_diffs)
    step_signs = {
        "negative": sum(value < 0 for value in both_success_diffs),
        "zero": sum(value == 0 for value in both_success_diffs),
        "positive": sum(value > 0 for value in both_success_diffs),
    }
    proposal_differences = sum(
        pair["proposed_action_after_event"]["10"] != pair["proposed_action_after_event"]["11"]
        for pair in pairs
    )
    t_norms = []
    t_zero_count = 0
    for pair in pairs:
        values = []
        _flatten_numeric(pair["t_star"], values)
        t_norms.append(math.sqrt(sum(value * value for value in values)))
        if all(value == 0.0 for value in values):
            t_zero_count += 1

    descriptive = {
        "delta_joint": delta_joint,
        "interaction": interaction,
        "delta_ref": delta_ref,
        "mcnemar_exact_two_sided_p": {"H": h["mcnemar_exact_two_sided_p"], "L": l["mcnemar_exact_two_sided_p"]},
        "steps_to_success_arm10_minus_arm11_when_both_succeed": {
            "n": len(both_success_diffs),
            "median": _quantile(sorted_diffs, 0.5),
            "q1": _quantile(sorted_diffs, 0.25),
            "q3": _quantile(sorted_diffs, 0.75),
            "mean": (sum(both_success_diffs) / len(both_success_diffs)) if both_success_diffs else None,
            "sign_counts": step_signs,
        },
        "first_post_event_proposal_diff_10_vs_11": {
            "count": proposal_differences,
            "n": n,
            "share": proposal_differences / n,
        },
        "t_star_l2_norm": {
            "n": len(t_norms),
            "mean": sum(t_norms) / len(t_norms),
            "median": _quantile(sorted(t_norms), 0.5),
            "minimum": min(t_norms),
            "maximum": max(t_norms),
            "all_zero_count": t_zero_count,
        },
    }

    if not technical_pass:
        status = "STOP_TECHNICAL"
    elif not (reference_pass and fault_pass):
        status = "NO_IDENTIFICATION"
    else:
        status = "VALID_RUN"
    categories = None
    branch = None
    if status == "VALID_RUN":
        categories = {"H": h["category"], "L": l["category"]}
        branch = _branch(categories)
    else:
        # A category is a verdict; none is issued unless every gate passed.
        h = {**h, "category": None}
        l = {**l, "category": None}
    return {
        "status": status,
        "n": n,
        "success_counts": success_counts,
        "contrasts": {
            "H": {"meaning": "Delta_H = mean(Y11 - Y10)", **h},
            "L": {"meaning": "Delta_L = mean(Y11 - Y01)", **l},
        },
        "gates": gates,
        "categories": categories,
        "branch": branch,
        "descriptive": descriptive,
        "paper_drafting_authorized": False,
        "paper_qualification": "NOT_READY",
    }


def _branch(categories):
    h = categories["H"]
    l = categories["L"]
    if "JOINT_WORSE" in (h, l):
        return "JOINT_OVER_REPAIR"
    if h == "NO_MEANINGFUL_INCREMENT" and l == "POSITIVE_INCREMENT":
        return "LEDGER_SUFFICIENT"
    if h == "POSITIVE_INCREMENT" and l == "POSITIVE_INCREMENT":
        return "BOTH_COMPONENTS_NEEDED"
    if h == "POSITIVE_INCREMENT" and l == "NO_MEANINGFUL_INCREMENT":
        return "HIDDEN_SUFFICIENT"
    if h == "NO_MEANINGFUL_INCREMENT" and l == "NO_MEANINGFUL_INCREMENT":
        return "EITHER_SUFFICIENT"
    return "PARTIAL"


def anchor_values(n=1000, *, tail_alpha=0.00625):
    """Diagnostic helper used by pure-data fixtures for frozen numerical anchors."""
    return {
        "upper_0": clopper_pearson_upper(0, n, tail_alpha),
        "lower_10": clopper_pearson_lower(10, n, tail_alpha),
        "upper_10": clopper_pearson_upper(10, n, tail_alpha),
        "lower_30": clopper_pearson_lower(30, n, tail_alpha),
        "upper_30": clopper_pearson_upper(30, n, tail_alpha),
        "lower_100": clopper_pearson_lower(100, n, tail_alpha),
        "upper_100": clopper_pearson_upper(100, n, tail_alpha),
        "lower_880": clopper_pearson_lower(880, n, tail_alpha),
        "upper_880": clopper_pearson_upper(880, n, tail_alpha),
    }
