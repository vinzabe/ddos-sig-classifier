from ddossig.simulate import make_dataset


def test_realistic_imbalance():
    _, y, _ = make_dataset(5000, seed=0)
    rate = y.mean()
    assert 0.003 < rate < 0.03, rate     # ~1%, genuinely imbalanced


def test_flash_crowd_labelled_benign():
    _, y, kinds = make_dataset(3000, seed=0)
    for label, kind in zip(y, kinds, strict=True):
        if kind == "flash":
            assert label == 0            # a flash crowd is NOT an attack


def test_attack_volume_overlaps_flash_crowd():
    """The simulation must be hard: if attacks were all 100x spikes the problem
    would be trivial and the metrics meaningless."""
    X, y, kinds = make_dataset(8000, seed=0)
    atk_pps = X[y == 1][:, 0]
    flash_pps = X[[i for i, k in enumerate(kinds) if k == "flash"]][:, 0]
    assert len(atk_pps) and len(flash_pps)
    # some attacks sit inside the flash-crowd volume band
    assert (atk_pps < flash_pps.max()).any()


def test_all_features_present():
    X, _, _ = make_dataset(100, seed=0)
    assert X.shape[1] == 8
