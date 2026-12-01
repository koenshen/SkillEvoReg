"""Training-level progress from paired dev observations in the SkillEvoReg host."""
import math


def observe_progress(previous, *, step, planned_steps, rho, z, valid=True, delta=0.5,
                     k=3, min_steps=10, lam=0.6):
    previous = previous or {}
    if (step != previous.get("step", 0) + 1 or not 1 <= step <= planned_steps
            or previous.get("stopped") or not math.isfinite(z)):
        raise ValueError("Expected one finite observation per committed training step")
    if not (0 <= rho <= 1 and math.isfinite(delta) and delta >= 0
            and 0 < lam <= 1 and min_steps >= 0 and k > 0):
        raise ValueError("Invalid training early-stop settings")

    threshold = max(min_steps, math.ceil(planned_steps * rho))
    ema = previous.get("ema", 0.0)
    cusum = previous.get("cusum", 0.0)
    flat = 0
    if valid:
        ema = lam * z + (1 - lam) * ema
        cusum = max(0.0, cusum + z - delta)
        flat = previous.get("flat_steps", 0) + 1 if cusum == 0 else 0
    stopped = threshold <= step < planned_steps and flat >= k
    return {
        "step": step, "planned_steps": planned_steps, "threshold_step": threshold,
        "rho": rho, "min_steps": min_steps, "patience": k, "delta": delta, "lambda": lam,
        "signal_valid": valid, "z": z if valid else None, "ema": ema, "cusum": cusum,
        "flat_steps": flat, "stopped": stopped,
        "reason": "no_progress" if stopped else ("budget_exhausted" if step == planned_steps else None),
    }
