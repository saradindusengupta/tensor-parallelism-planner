import shutil
from pathlib import Path

from PIL import Image

from mgpu_bench.charts import chart_d1_tp_sweep, chart_d2_nccl, chart_d3_kv_cliff

FIXTURES = Path(__file__).parent / "fixtures"


def _stage_results(tmp_path: Path, files: dict) -> Path:
    indir = tmp_path / "results"
    indir.mkdir()
    for src_name, dst_name in files.items():
        shutil.copy(FIXTURES / src_name, indir / dst_name)
    return indir


def _assert_slide_png(path: Path) -> None:
    assert path.exists(), f"{path} was not produced"
    assert path.stat().st_size > 0
    with Image.open(path) as im:
        assert im.size == (1600, 900)


def test_chart_d2_nccl(tmp_path):
    indir = _stage_results(tmp_path, {"nccl_sample.json": "nccl.json"})
    outdir = tmp_path / "figures"
    chart_d2_nccl(indir, outdir)
    _assert_slide_png(outdir / "d2_nccl.png")


def test_chart_d1_tp_sweep(tmp_path):
    indir = _stage_results(tmp_path, {"tp_sweep_sample.json": "tp_sweep.json"})
    outdir = tmp_path / "figures"
    chart_d1_tp_sweep(indir, outdir)
    _assert_slide_png(outdir / "d1_tp_sweep.png")


def test_chart_d3_kv_cliff(tmp_path):
    indir = _stage_results(tmp_path, {"kv_cliff_sample.json": "kv_cliff.json"})
    outdir = tmp_path / "figures"
    chart_d3_kv_cliff(indir, outdir)
    _assert_slide_png(outdir / "d3_kv_cliff.png")


def test_chart_d3_kv_cliff_missing_file_skips_gracefully(tmp_path):
    indir = tmp_path / "results"
    indir.mkdir()
    outdir = tmp_path / "figures"
    chart_d3_kv_cliff(indir, outdir)  # no kv_cliff.json — D3 is conditional
    assert not (outdir / "d3_kv_cliff.png").exists()


def test_all_three_charts_together(tmp_path):
    indir = _stage_results(
        tmp_path,
        {
            "nccl_sample.json": "nccl.json",
            "tp_sweep_sample.json": "tp_sweep.json",
            "kv_cliff_sample.json": "kv_cliff.json",
        },
    )
    outdir = tmp_path / "figures"
    chart_d2_nccl(indir, outdir)
    chart_d1_tp_sweep(indir, outdir)
    chart_d3_kv_cliff(indir, outdir)
    for name in ("d2_nccl.png", "d1_tp_sweep.png", "d3_kv_cliff.png"):
        _assert_slide_png(outdir / name)
