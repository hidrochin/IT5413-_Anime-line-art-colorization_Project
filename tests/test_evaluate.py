import pandas as pd
import pytest

import scripts.evaluate as evaluate
from tests.fake_data import FakeLPIPS


@pytest.fixture(autouse=True)
def fake_lpips(monkeypatch):
    monkeypatch.setattr(evaluate, "LPIPS", FakeLPIPS)


def run(tree, *argv):
    return evaluate.evaluate(evaluate.parse_args([
        "--eval-dir", str(tree / "data/eval"), "--device", "cpu", *argv,
    ]))


def test_self_ref_paired_metrics(eval_tree):
    common = ["--mode", "self_ref", "--metrics", "psnr,ssim,ms_ssim,lpips,diversity,edge_f1"]
    good = run(eval_tree, "--model", "good", "--pred-dir", str(eval_tree / "outputs/good/self_ref"),
               "--out", str(eval_tree / "results/good_self_ref.csv"), *common)
    noisy = run(eval_tree, "--model", "noisy", "--pred-dir", str(eval_tree / "outputs/noisy/self_ref"),
                "--out", str(eval_tree / "results/noisy_self_ref.csv"), *common)
    assert good["n_ids"] == 4 and good["n_seeds"] == 3
    assert good["psnr"] == pytest.approx(100.0)
    assert good["lpips"] == pytest.approx(0.0)
    assert good["diversity"] == pytest.approx(0.0)
    assert noisy["psnr"] < 30 and noisy["diversity"] > 0
    assert good["edge_f1"] > noisy["edge_f1"]
    df = pd.read_csv(eval_tree / "results/good_self_ref.csv")
    assert len(df) == 1 and df.loc[0, "model"] == "good"


def test_per_image_table_matches_row(eval_tree):
    per_image = eval_tree / "results/per_image/noisy_self_ref.csv"
    row = run(eval_tree, "--model", "noisy", "--mode", "self_ref", "--metrics", "psnr,lpips,diversity,edge_f1",
              "--pred-dir", str(eval_tree / "outputs/noisy/self_ref"), "--out", str(eval_tree / "r.csv"),
              "--per-image", str(per_image))
    df = pd.read_csv(per_image)
    assert list(df["id"]) == ["img000", "img001", "img002", "img003"]
    # every id has the same number of seeds, so the mean of the per-id means is the row's mean
    for metric in ("psnr", "lpips", "diversity", "edge_f1", "edge_precision"):
        assert df[metric].mean() == pytest.approx(row[metric], rel=1e-5)


def test_bootstrap_intervals(tmp_path):
    import numpy as np

    from scripts.bootstrap_ci import bootstrap

    rng = np.random.default_rng(0)
    ids = [f"img{i:03d}" for i in range(200)]
    low = pd.DataFrame({"id": ids, "diversity": rng.normal(0.02, 0.01, 200)})
    high = pd.DataFrame({"id": ids, "diversity": low["diversity"] * 3})
    out = bootstrap({"low": low, "high": high}, ["diversity", "lpips"], [("high", "low")], 2000, 0.95, 0)
    mean = out[(out.run == "low") & (out.stat == "mean")].iloc[0]
    assert mean.ci_low < mean.estimate < mean.ci_high and mean.n_ids == 200
    diff = out[(out.run == "high:low") & (out.stat == "diff")].iloc[0]
    assert diff.ci_low > 0
    ratio = out[(out.run == "high:low") & (out.stat == "ratio")].iloc[0]
    assert ratio.estimate == pytest.approx(3.0) and ratio.ci_low == pytest.approx(3.0)  # exact 3x on every id
    assert "lpips" not in set(out.metric)  # metrics missing from the tables are skipped
    again = bootstrap({"low": low, "high": high}, ["diversity"], [("high", "low")], 2000, 0.95, 0)
    pd.testing.assert_frame_equal(out[out.metric == "diversity"].reset_index(drop=True), again)


def test_rows_append(eval_tree):
    out = eval_tree / "results/good_self_ref.csv"
    for _ in range(2):
        run(eval_tree, "--model", "good", "--mode", "self_ref", "--metrics", "psnr",
            "--pred-dir", str(eval_tree / "outputs/good/self_ref"), "--out", str(out))
    assert len(pd.read_csv(out)) == 2


def test_cross_ref_color_distance(eval_tree):
    kw = ["--mode", "cross_ref", "--metrics", "color_dist"]
    good = run(eval_tree, "--model", "good", "--pred-dir", str(eval_tree / "outputs/good/cross_ref"),
               "--out", str(eval_tree / "r1.csv"), *kw)
    other = run(eval_tree, "--model", "other", "--pred-dir", str(eval_tree / "outputs/other/cross_ref"),
                "--out", str(eval_tree / "r2.csv"), *kw)
    assert good["color_dist"] == pytest.approx(0.0, abs=1e-6)
    assert other["color_dist"] > good["color_dist"]


def test_paired_metric_rejected_in_cross_ref(eval_tree):
    with pytest.raises(ValueError, match="not valid"):
        run(eval_tree, "--model", "good", "--mode", "cross_ref", "--metrics", "psnr",
            "--pred-dir", str(eval_tree / "outputs/good/cross_ref"))


def test_missing_outputs(eval_tree):
    (eval_tree / "outputs/good/self_ref/img000_s0.png").unlink()
    for s in (1, 2):
        (eval_tree / f"outputs/good/self_ref/img003_s{s}.png").unlink()
    (eval_tree / "outputs/good/self_ref/img003_s0.png").unlink()
    args = ["--model", "good", "--mode", "self_ref", "--metrics", "psnr",
            "--pred-dir", str(eval_tree / "outputs/good/self_ref"), "--out", str(eval_tree / "r.csv")]
    with pytest.raises(ValueError, match="no output"):
        run(eval_tree, *args)
    row = run(eval_tree, *args, "--allow-partial")
    assert row["n_ids"] == 3


def test_mode_scores_only_its_own_test_set(eval_tree):
    # A cross_ref-only image (another test set) in gt/: self_ref must neither require nor score it.
    import shutil

    eval_dir = eval_tree / "data/eval"
    shutil.copy(eval_dir / "gt/img000.png", eval_dir / "gt/xchar__face_0.png")
    row = run(eval_tree, "--model", "gt", "--mode", "self_ref", "--metrics", "psnr",
              "--pred-dir", str(eval_dir / "gt"), "--out", str(eval_tree / "gt.csv"))
    assert row["n_ids"] == 4


def test_ground_truth_as_sanity_run(eval_tree):
    row = run(eval_tree, "--model", "gt", "--mode", "self_ref", "--metrics", "psnr,edge_f1,diversity",
              "--pred-dir", str(eval_tree / "data/eval/gt"), "--out", str(eval_tree / "gt.csv"))
    assert row["n_seeds"] == 1 and row["psnr"] == pytest.approx(100.0)
