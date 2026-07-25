from pathlib import Path

from mgpu_bench.demos import _parse_nccl_stdout

FIXTURE = Path(__file__).parent / "fixtures" / "nccl_sample.txt"


def test_skips_comment_and_blank_lines():
    text = FIXTURE.read_text()
    points = _parse_nccl_stdout(text)
    for point in points:
        assert point["size_bytes"] > 0


def test_extracts_correct_columns():
    text = FIXTURE.read_text()
    points = _parse_nccl_stdout(text)
    assert points[0] == {"size_bytes": 1024, "time_us": 12.34, "busbw_gbps": 0.15}
    assert points[-1] == {
        "size_bytes": 268435456,
        "time_us": 4440.50,
        "busbw_gbps": 105.79,
    }


def test_excludes_summary_and_header_lines():
    text = FIXTURE.read_text()
    points = _parse_nccl_stdout(text)
    # 19 data rows in the fixture; the trailing "# Avg bus bandwidth" and
    # "# Out of bounds values" lines must not leak through as spurious points.
    assert len(points) == 19


def test_spans_expected_size_range():
    text = FIXTURE.read_text()
    points = _parse_nccl_stdout(text)
    sizes = [p["size_bytes"] for p in points]
    assert min(sizes) == 1024
    assert max(sizes) == 268435456


def test_handles_empty_input():
    assert _parse_nccl_stdout("") == []


def test_handles_malformed_row_gracefully():
    text = "        1024           256     float     sum      -1     notanumber\n"
    assert _parse_nccl_stdout(text) == []
