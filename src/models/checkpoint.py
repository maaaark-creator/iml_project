"""Load the original backbone while explicitly initializing a new auxiliary readout."""


def restore_model_state(model, state_dict):
    current = set(model.state_dict())
    supplied = set(state_dict)
    missing = current - supplied
    unexpected = supplied - current
    allowed = {name for name in current if name.startswith("state_readout.")}
    if unexpected or missing - allowed or (missing and missing != allowed):
        raise RuntimeError(f"Checkpoint mismatch: missing={sorted(missing)}, unexpected={sorted(unexpected)}")
    model.load_state_dict(state_dict, strict=not missing)
    return ["state_readout"] if missing else []
