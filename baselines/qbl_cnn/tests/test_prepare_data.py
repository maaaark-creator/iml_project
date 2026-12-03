from quickdraw.prepare_data import assign_splits, stable_rank


def test_stable_rank_is_repeatable():
    assert stable_rank("123", 2026) == stable_rank("123", 2026)
    assert stable_rank("123", 2026) != stable_rank("123", 2027)


def test_assign_splits_has_exact_counts_and_no_overlap():
    records = [{"key_id": str(index)} for index in range(10)]
    assigned = assign_splits(records, {"train": 6, "val": 2, "test": 2}, seed=2026)
    assert len(assigned) == 10
    assert len({row["key_id"] for row in assigned}) == 10
    assert sum(row["split"] == "train" for row in assigned) == 6
    assert sum(row["split"] == "val" for row in assigned) == 2
    assert sum(row["split"] == "test" for row in assigned) == 2

