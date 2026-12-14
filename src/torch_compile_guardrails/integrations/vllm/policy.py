"""Resolve the server-owned policy and explicitly enabled test controls."""


def resolve_policy(data, *, mode, threshold, allow_all_override, enable_test_controls):
    requested = data.get("threshold", threshold)
    if (
        not isinstance(requested, (int, float))
        or isinstance(requested, bool)
        or not 0 <= requested <= 1
    ):
        raise ValueError("invalid threshold")
    if requested != threshold and not enable_test_controls:
        raise ValueError("request threshold differs from server policy")
    all_allow = data.get("all_allow", False)
    audit = data.get("audit", False)
    if not isinstance(all_allow, bool) or not isinstance(audit, bool):
        raise ValueError("test controls must be booleans")
    if mode == "strict" and all_allow and not allow_all_override:
        raise ValueError("all-allow override is disabled")
    if audit and not enable_test_controls:
        raise ValueError("audit output is disabled")
    return float(requested), mode != "strict" or all_allow
