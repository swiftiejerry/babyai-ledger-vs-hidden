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


def _contrast_from_pairs(pairs, treated, comparator, parameters, category_order):
    outcomes_t = [pair["outcomes"][treated] for pair in pairs]
    outcomes_c = [pair["outcomes"][comparator] for pair in pairs]
    a = sum(left == 1 and right == 0 for left, right in zip(outcomes_t, outcomes_c))
    b = sum(left == 0 and right == 1 for left, right in zip(outcomes_t, outcomes_c))
    common_success = sum(left == 1 and right == 1 for left, right in zip(outcomes_t, outcomes_c))
    common_failure = sum(left == 0 and right == 0 for left, right in zip(outcomes_t, outcomes_c))
    result = contrast_from_counts(
        a, b, common_success, common_failure, len(pairs),
        tail_alpha=parameters["tail_alpha_per_bound"],
        meaningful_margin=parameters["no_meaningful_margin"],
        positive_margin_fraction=parameters["positive_margin_fraction"],
    )
    lower = result["interval"]["lower"]
    upper = result["interval"]["upper"]
    if category_order == "S":
        category = no_fault_category(lower, upper, parameters["no_effect_margin"])
    else:
        category = result["category"]
    result["category"] = category
    return result


def no_fault_category(lower, upper, margin):
    if lower > 0:
        return "RESET_HELPS_WITHOUT_FAULT"
    if upper < 0:
        return "RESET_HURTS_WITHOUT_FAULT"
    if upper < margin and lower > -margin:
        return "NO_EFFECT_WITHOUT_FAULT"
    return "UNCERTAIN"


def summarize_pairs(pairs, parameters):
    if type(pairs) is not list or not pairs:
        raise StatisticsContractError("pairs must be a non-empty list")
    n = len(pairs)
    required = set(pairs[0]["outcomes"])
    if any(set(pair["outcomes"]) != required for pair in pairs):
        raise StatisticsContractError("paired outcomes do not share an arm set")
    for arm in required:
        if any(type(pair["outcomes"][arm]) is not int or pair["outcomes"][arm] not in (0, 1) for pair in pairs):
            raise StatisticsContractError(f"invalid recalculated outcome for arm {arm}")
    success_counts = {arm: sum(pair["outcomes"][arm] for pair in pairs) for arm in sorted(required)}
    contrasts = {}
    categories = {}
    if {"11", "10"} <= required:
        contrasts["H"] = _contrast_from_pairs(pairs, "11", "10", parameters, "H")
        categories["H"] = contrasts["H"]["category"]
    if {"11", "01"} <= required:
        contrasts["L"] = _contrast_from_pairs(pairs, "11", "01", parameters, "L")
        categories["L"] = contrasts["L"]["category"]
    if {"Nz", "N"} <= required:
        contrasts["S"] = _contrast_from_pairs(pairs, "Nz", "N", parameters, "S")
        categories["S"] = contrasts["S"]["category"]

    joint_reference_mismatches = 0
    if {"11", "R"} <= required:
        joint_reference_mismatches = sum(
            any(pair["episodes"]["11"][field] != pair["episodes"]["R"][field]
                for field in ("outcome", "reward", "steps"))
            for pair in pairs
        )
    technical_pass = n == parameters["paired_opportunities"] and joint_reference_mismatches == 0
    gates = {
        "technical": {
            "pass": technical_pass,
            "pairs": n,
            "expected_pairs": parameters["paired_opportunities"],
            "joint_reference_mismatches": joint_reference_mismatches,
        },
        "joint_reference": {"pass": "R" not in required or joint_reference_mismatches == 0, "mismatches": joint_reference_mismatches},
    }
    if "R" in required:
        reference_count = success_counts["R"]
        reference_minimum = parameters["reference_health_min_successes"]
        gate = 4 * reference_count >= 3 * n
        fault_pass = False
        joint_delta = None
        if {"11", "00"} <= required:
            fault_pass = (success_counts["11"] - success_counts["00"]) * 10 >= n
            joint_delta = (success_counts["11"] - success_counts["00"]) / n
        gates["reference_health"] = {"pass": gate, "successes": reference_count, "minimum_fraction": [3, 4], "minimum_count_at_n": (3 * n + 3) // 4}
        gates["fault_damage"] = {"pass": fault_pass, "delta_joint": joint_delta, "minimum_fraction": [1, 10]}
    else:
        gates["reference_health"] = None
        gates["fault_damage"] = None
    gates_pass = all(item["pass"] for item in gates.values() if type(item) is dict)
    if "R" not in required and {"N", "Nz"} == required:
        gates_pass = True
    status = "STOP_TECHNICAL" if not gates["technical"]["pass"] else ("VALID_RUN" if gates_pass else "UNHEALTHY")
    if status != "VALID_RUN":
        categories = {key: None for key in categories}
        for contrast in contrasts.values():
            contrast["category"] = None

    descriptive = {"success_counts": success_counts}
    if {"11", "00"} <= required:
        descriptive["delta_joint"] = (success_counts["11"] - success_counts["00"]) / n
    if "H" in contrasts and "L" in contrasts:
        descriptive["mcnemar_exact_two_sided_p"] = {key: contrasts[key]["mcnemar_exact_two_sided_p"] for key in ("H", "L")}
    if "S" in contrasts:
        descriptive.setdefault("mcnemar_exact_two_sided_p", {})["S"] = contrasts["S"]["mcnemar_exact_two_sided_p"]
    return {
        "status": status,
        "healthy": status == "VALID_RUN",
        "n": n,
        "success_counts": success_counts,
        "contrasts": contrasts,
        "gates": gates,
        "categories": categories if status == "VALID_RUN" else None,
        "branch": None,
        "descriptive": descriptive,
        "paper_drafting_authorized": False,
        "paper_qualification": "NOT_READY",
    }


def cross_controller_summary(controller_summaries, parameters):
    """Apply frozen H/L replication rules; report S as category counts only."""
    rules = parameters["replication_rules"]
    new_ids = ("C1", "C2", "C3", "C4")
    valid = [controller for controller in new_ids if controller_is_valid(controller_summaries.get(controller, {}), parameters["paired_opportunities"])]
    result = {"valid_new_controllers": valid, "valid_count": len(valid)}
    if len(valid) < 3:
        return {
            **result,
            "status": "INSUFFICIENT_VALID_CONTROLLERS",
            "H": "INSUFFICIENT_VALID_CONTROLLERS",
            "L": "INSUFFICIENT_VALID_CONTROLLERS",
            "S_category_counts": _s_category_counts(controller_summaries),
        }

    def evaluate(contrast, replicate_category, contradict_categories):
        categories = [controller_summaries[controller].get("categories", {}).get(contrast) for controller in valid]
        replicated = sum(category == replicate_category for category in categories)
        contradicted = sum(category in contradict_categories for category in categories)
        if replicated >= 3:
            status = "REPLICATED"
        elif contradicted >= 2:
            status = "NOT_REPLICATED"
        else:
            status = "INCONCLUSIVE"
        return {"status": status, "valid_replicates": replicated, "valid_contradictions": contradicted, "valid_categories": categories}

    return {
        **result,
        "status": "SUFFICIENT_VALID_CONTROLLERS",
        "H": evaluate("H", "JOINT_WORSE", {"NO_MEANINGFUL_INCREMENT", "POSITIVE_INCREMENT"}),
        "L": evaluate("L", "POSITIVE_INCREMENT", {"JOINT_WORSE", "NO_MEANINGFUL_INCREMENT"}),
        "S_category_counts": _s_category_counts(controller_summaries),
    }


def controller_is_valid(summary, expected_opportunities):
    if type(summary) is not dict:
        return False
    gates = summary.get("gates")
    return (
        summary.get("training_attempts") == 1
        and summary.get("training_status") == "PASS"
        and summary.get("smoke_status") == "DEV_REGRESSION_PASS"
        and summary.get("status") == "VALID_RUN"
        and summary.get("n") == expected_opportunities
        and type(gates) is dict
        and gates.get("technical", {}).get("pass") is True
        and gates.get("joint_reference", {}).get("pass") is True
        and gates.get("reference_health", {}).get("pass") is True
        and gates.get("fault_damage", {}).get("pass") is True
    )


def _s_category_counts(controller_summaries):
    counts = {}
    for controller in ("C0", "C1", "C2", "C3", "C4"):
        category = controller_summaries.get(controller, {}).get("categories", {}).get("S")
        if category is not None:
            counts[category] = counts.get(category, 0) + 1
    return counts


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


def anchor_values(n=1000, *, tail_alpha=0.05 / 26):
    """Diagnostic helper used by pure-data fixtures for frozen numerical anchors."""
    return {
        "upper_0": clopper_pearson_upper(0, n, tail_alpha),
        "lower_29": clopper_pearson_lower(29, n, tail_alpha),
        "upper_29": clopper_pearson_upper(29, n, tail_alpha),
    }
