"""Private personalization generation and exact chat capability marker."""

_EPOCH = "_history_epoch"


def memory_epoch(preferences):
    epoch = (preferences or {}).get(_EPOCH, 0)
    return epoch if type(epoch) is int and epoch >= 0 else 0


def memory_epoch_matches(preferences, epoch):
    return (
        isinstance(preferences, dict) and preferences.get("enabled", True) is True
        and type(epoch) is int and epoch == memory_epoch(preferences)
    )


def public_preferences(preferences):
    # Internal opt-in generation is never sent to the UI or model.
    return {key: value for key, value in (preferences or {}).items() if key != _EPOCH}


def with_memory_epoch(previous, updated):
    previous, updated = previous or {}, public_preferences(updated)
    epoch = memory_epoch(previous)
    old_enabled = previous.get("enabled", True) is True
    new_enabled = updated.get("enabled", True) is True
    # Only an actual change to effective personalization invalidates older
    # recommendations. Re-saving identical settings is idempotent; changing
    # hidden disabled values has no effect until memory is explicitly enabled.
    def ranking_values(values):
        return (str(values.get("cuisine") or "").casefold(), values.get("spice") or "any")

    if old_enabled != new_enabled or (
        old_enabled and new_enabled and ranking_values(previous) != ranking_values(updated)
    ):
        epoch += 1
    if epoch:
        updated[_EPOCH] = epoch
    return updated


CAPABILITY_EPOCH = "_chat_history_epoch"

def capability_epoch_current(data, actor, preferences):
    if not isinstance(data, dict):
        return False
    marker = data.get(CAPABILITY_EPOCH)
    if marker is None:
        return True  # unrelated direct commerce capability
    return (isinstance(marker, dict) and marker.get("actor") == actor
            and memory_epoch_matches(preferences, marker.get("epoch")))
