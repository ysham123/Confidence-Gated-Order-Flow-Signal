import polars as pl

from model.splits import apply_split, compute_split_bounds


def test_split_is_strictly_chronological_and_non_overlapping():
    df = pl.DataFrame({
        "grid_ts": list(range(100)),
        "symbol": (["A", "B"] * 50),
    })
    bounds = compute_split_bounds(df, train_frac=0.6, val_frac=0.2)
    train, val, test = apply_split(df, bounds)

    assert train.height + val.height + test.height == df.height
    if train.height and val.height:
        assert train["grid_ts"].max() < val["grid_ts"].min()
    if val.height and test.height:
        assert val["grid_ts"].max() < test["grid_ts"].min()


def test_split_boundary_is_shared_across_symbols():
    # Interleaved timestamps per symbol -- the cut must still land on the
    # same wall-clock instant for both, not the same row-count per symbol.
    df = pl.DataFrame({
        "grid_ts": [0, 0, 1, 1, 2, 2, 3, 3, 4, 4],
        "symbol": ["A", "B"] * 5,
    })
    bounds = compute_split_bounds(df, train_frac=0.5, val_frac=0.25)
    train, val, test = apply_split(df, bounds)
    # every symbol present in train has grid_ts strictly less than every
    # symbol present in val/test
    if train.height and (val.height or test.height):
        other = pl.concat([val, test]) if val.height and test.height else (
            val if val.height else test)
        assert train["grid_ts"].max() < other["grid_ts"].min()
