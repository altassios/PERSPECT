"""Checked indexes for the paper's user–article pairs and DT-PENS profile rows."""
from perspect.utils.io import iter_jsonl, pair_key


def unique_index(records, key=pair_key):
    result = {}
    for record in records:
        identifier = key(record)
        if identifier in result:
            raise ValueError(f"Duplicate key: {identifier}")
        result[identifier] = record
    return result


def require_coverage(expected, actual):
    missing = set(expected) - set(actual)
    extra = set(actual) - set(expected)
    if missing or extra:
        raise ValueError(f"Pair coverage mismatch: {len(missing)} missing, {len(extra)} unexpected")


def load_pairs_index(pairs_path):
    return unique_index(iter_jsonl(pairs_path))


def load_profiles_index(profiles_path):
    return unique_index(iter_jsonl(profiles_path), lambda p: p["row_index"])


def row_index_of(record, pairs):
    pair = pairs[pair_key(record)]
    row = record.get("row_index")
    if row is not None and row != pair["row_index"]:
        raise ValueError(f"Profile mismatch for {pair_key(record)}")
    return pair["row_index"]


def profile_for(record, pairs, profiles):
    profile = profiles[row_index_of(record, pairs)]
    if profile["UserID"] != record["UserID"]:
        raise ValueError(f"Profile user mismatch for {pair_key(record)}")
    return profile


def summary_text(record):
    for key in ("summary", "generated_summary"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value
    raise ValueError("Missing or blank summary")
