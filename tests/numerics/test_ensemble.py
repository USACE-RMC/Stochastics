"""``ParameterEnsemble``: the reference digest and equal-weight resampling, the readers and the writers.

The ``G17`` literals below are .NET's ``double.ToString("G17", CultureInfo.InvariantCulture)``.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import zlib
from pathlib import Path

import numpy as np
import pytest

from pynumerics.distributions import GeneralizedExtremeValue
from stochastics._dotnet import format_g17
from stochastics.frequency.ensemble import CONTRACT, ParameterEnsemble
from stochastics.random import MersenneTwister

ROWS = [[30.0, 6.0, -0.1], [31.5, 5.5, 0.05]]


@pytest.mark.parametrize(("value", "text"), [
    (0.1, "0.10000000000000001"), (1e20, "1E+20"), (1e-5, "1.0000000000000001E-05"), (-0.0, "-0"),
    (100.0, "100"), (1.7976931348623157e308, "1.7976931348623157E+308"), (5e-324, "4.9406564584124654E-324"),
    (1e-4, "0.0001"), (12345678901234567.0, "12345678901234568"), (1e16, "10000000000000000"),
    (2.5e-7, "2.4999999999999999E-07"), (-3.75, "-3.75"),
])
def test_format_g17_matches_dotnet(value: float, text: str) -> None:
    assert format_g17(value) == text


def test_format_g17_refuses_non_finite_values() -> None:
    for bad in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError):
            format_g17(bad)


def test_digest_matches_the_reference() -> None:
    weighted = ParameterEnsemble("GeneralizedExtremeValue", ROWS, [0.25, 0.75])
    assert weighted.digest == "d0579852c03037a52308a640fff012c5ba3a0d7f7e960c207e23a9503d7c6ef4"
    text = "30|6|-0.10000000000000001;0.25\n31.5|5.5|0.050000000000000003;0.75\n"
    assert weighted.digest == hashlib.sha256(text.encode("utf-8")).hexdigest()
    zero = ParameterEnsemble("GeneralizedExtremeValue", ROWS + [[29.0, 6.5, -0.2]], [0.0, 0.0, 0.0])
    assert zero.digest == "aa81e585300653a736f24cc9a71d2ae5ecb8f419e2f36bfe3cfdbe26f43c676e"
    unweighted = ParameterEnsemble("GeneralizedExtremeValue", ROWS + [[29.0, 6.5, -0.2]])
    assert unweighted.digest == zero.digest, "Rows without weights digest with the ParameterSet default of zero."


def test_equal_weight_resampling_matches_the_reference() -> None:
    weighted = ParameterEnsemble("GeneralizedExtremeValue", ROWS, [0.25, 0.75])
    served = weighted.equal_weight(1)
    assert served.values.tolist() == [[31.5, 5.5, 0.05], [31.5, 5.5, 0.05]]
    assert served.weights.tolist() == [1.0, 1.0]
    equal = ParameterEnsemble("GeneralizedExtremeValue", ROWS, [0.5, 0.5])
    assert equal.equal_weight(1) is equal, "Equal weights keep the rows and their order."


def _literal_draws(weights: list[float], count: int, seed: int) -> list[int]:
    """Literal transcription of ``FrequencyCurve.DrawWeightedRows``."""
    total = 0.0
    for weight in weights:
        total += max(0.0, weight)
    cumulative, running = [], 0.0
    for weight in weights:
        running += max(0.0, weight) / total if total > 0.0 else 1.0 / len(weights)
        cumulative.append(running)
    cumulative[-1] = 1.0
    generator = MersenneTwister(seed)
    rows = []
    for _ in range(count):
        u = generator.next_double()
        row = 0
        while row < len(cumulative) - 1 and u >= cumulative[row]:
            row += 1
        rows.append(row)
    return rows


@pytest.mark.parametrize("weights", [[0.1, 0.0, 0.6, 0.3, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0], [5.0, 1.0, 1.0, 1.0, 2.0]])
def test_draw_weighted_rows_matches_the_linear_walk(weights: list[float]) -> None:
    ensemble = ParameterEnsemble("Gumbel", [[float(i), 1.0] for i in range(5)], weights)
    assert ensemble.draw_weighted_rows(500, 31337).tolist() == _literal_draws(weights, 500, 31337)


def test_validation_mirrors_copy_and_check_rows() -> None:
    with pytest.raises(ValueError, match="family"):
        ParameterEnsemble("NoSuchFamily", [[1.0, 2.0]])
    with pytest.raises(ValueError, match="at least one"):
        ParameterEnsemble("Gumbel", np.empty((0, 2)))
    with pytest.raises(ValueError, match="2 values"):
        ParameterEnsemble("Gumbel", [[1.0, 2.0, 3.0]])
    with pytest.raises(ValueError, match="non-finite"):
        ParameterEnsemble("Gumbel", [[1.0, 2.0], [math.nan, 1.0]])
    with pytest.raises(ValueError, match="invalid weight"):
        ParameterEnsemble("Gumbel", [[1.0, 2.0]], [-1.0])
    with pytest.raises(ValueError, match="one entry"):
        ParameterEnsemble("Gumbel", [[1.0, 2.0]], [1.0, 2.0])
    ensemble = ParameterEnsemble("Gumbel", [[1.0, 2.0]])
    assert not ensemble.values.flags.writeable and ensemble.size == 1
    with pytest.raises(AttributeError):
        ensemble.family = "Normal"  # type: ignore[misc]


def test_rows_materialize_as_distributions() -> None:
    ensemble = ParameterEnsemble("GeneralizedExtremeValue", ROWS + [[30.0, -1.0, 0.0]])
    assert ensemble.valid_mask().tolist() == [True, True, False]
    distributions = ensemble.distributions()
    assert distributions[0] == GeneralizedExtremeValue(30.0, 6.0, -0.1) and distributions[2] is None
    quantiles = ensemble.quantiles([0.5, 0.99])
    assert quantiles[0].tolist() == GeneralizedExtremeValue(30.0, 6.0, -0.1).inverse_cdf(np.array([0.5, 0.99])).tolist()
    assert np.all(np.isnan(quantiles[2]))


def test_json_round_trip_and_contract(tmp_path: Path) -> None:
    ensemble = ParameterEnsemble("PearsonTypeIII", [[4.232, 0.153, 0.401], [4.1, 0.16, 0.2]], [0.4, 0.6],
                                 source="unit test")
    path = tmp_path / "ensemble.json"
    text = ensemble.to_json(path)
    record = json.loads(text)
    assert record["contract"] == CONTRACT and record["version"] == "1.0" and record["digest"] == ensemble.digest
    for source in (path, str(path), text):
        again = ParameterEnsemble.from_json(source)
        assert again == ensemble and hash(again) == hash(ensemble)
    record["values"][0][0] = 4.3
    with pytest.raises(ValueError, match="digest"):
        ParameterEnsemble.from_json(json.dumps(record))
    with pytest.raises(ValueError, match="record"):
        ParameterEnsemble.from_json(json.dumps({"contract": "other"}))


def test_csv_round_trip_through_the_bestfit_reader(tmp_path: Path) -> None:
    ensemble = ParameterEnsemble("KappaFour", [[100.0, 10.0, -0.1, -0.4], [101.0, 9.5, 0.1 / 3.0, 0.2]], [0.3, 0.7])
    path = ensemble.to_csv(tmp_path / "k4.csv")
    assert path.read_text(encoding="utf-8").splitlines()[0] == "Xi,Alpha,Kappa,Hondo,Weight"
    again = ParameterEnsemble.from_bestfit(path, "KappaFour")
    assert again.values.tobytes() == ensemble.values.tobytes() and again.digest == ensemble.digest
    assert again.source == "k4.csv"


def test_bestfit_reader_maps_headers_and_skips_blank_rows(tmp_path: Path) -> None:
    path = tmp_path / "bestfit.csv"
    path.write_text("Set,Location,Scale,Shape,Log Likelihood,Weight\n1,30,6,-0.1,-55.2,0.25\n\n"
                    "2,31.5,5.5,0.05,-56.0,0.75\n", encoding="utf-8")
    ensemble = ParameterEnsemble.from_bestfit(path, "GeneralizedExtremeValue", source="posterior")
    assert ensemble.values.tolist() == ROWS and ensemble.weights.tolist() == [0.25, 0.75]
    assert ensemble.digest == "d0579852c03037a52308a640fff012c5ba3a0d7f7e960c207e23a9503d7c6ef4"
    pearson = tmp_path / "lp3.csv"
    pearson.write_text("mean,std_dev,SKEW\n3.1,0.2,0.1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Sigma"):
        ParameterEnsemble.from_bestfit(pearson, "LogPearsonTypeIII")
    pearson.write_text("mean,standard deviation,SKEW\n3.1,0.2,x\n", encoding="utf-8")
    with pytest.raises(ValueError, match="row 2"):
        ParameterEnsemble.from_bestfit(pearson, "LogPearsonTypeIII")
    pearson.write_text("mean,standard deviation,SKEW\n3.1,0.2,0.1\n", encoding="utf-8")
    assert ParameterEnsemble.from_bestfit(pearson, "LogPearsonTypeIII").weights is None


def test_bestfit_reader_reads_xlsx(tmp_path: Path) -> None:
    openpyxl = pytest.importorskip("openpyxl")
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.append(["Mu", "Sigma", "Gamma", "Weight"])
    sheet.append([3.1, 0.2, 0.1, 1.0])
    sheet.append([3.0, 0.25, -0.2, 3.0])
    path = tmp_path / "lp3.xlsx"
    workbook.save(path)
    ensemble = ParameterEnsemble.from_bestfit(path, "LogPearsonTypeIII")
    assert ensemble.values.tolist() == [[3.1, 0.2, 0.1], [3.0, 0.25, -0.2]] and ensemble.weights.tolist() == [1.0, 3.0]


def test_parquet_writer(tmp_path: Path) -> None:
    pq = pytest.importorskip("pyarrow.parquet")
    ensemble = ParameterEnsemble("Gumbel", [[10.0, 2.0], [11.0, 2.5]], [1.0, 2.0])
    table = pq.read_table(ensemble.to_parquet(tmp_path / "gumbel.parquet"))
    assert table.column_names == ["Xi", "Alpha", "Weight"]
    assert table.column("Xi").to_pylist() == [10.0, 11.0]
    assert table.schema.metadata[b"digest"].decode() == ensemble.digest


def _curve_xml(values: list[list[float]], weights: list[float], digest: str | None, imported: bool = True,
               family: str = "GeneralizedExtremeValue") -> str:
    """Return a minimal serialized FrequencyCurve XML element."""
    rows = "".join(f'<ParameterSet Values="{"|".join(format_g17(v) for v in row)}" Fitness="0" '
                   f'Weight="{format_g17(w)}" />' for row, w in zip(values, weights, strict=True))
    raw = zlib.compressobj(9, zlib.DEFLATED, -15)
    payload = raw.compress(f"<Rows>{rows}</Rows>".encode()) + raw.flush()
    encoded = base64.b64encode(payload).decode("ascii")
    digest_attribute = f' EnsembleDigest="{digest}"' if digest else ""
    return (f'<FrequencyCurve Name="Basin 24-hour" EnsembleImported="{imported}"{digest_attribute}>'
            f'<ParentDistribution><Distribution Type="{family}" Xi="30" Alpha="6" Kappa="-0.1" /></ParentDistribution>'
            f'<ImportedEnsemble Encoding="deflate-base64">{encoded}</ImportedEnsemble></FrequencyCurve>')


def test_from_curve_xml(tmp_path: Path) -> None:
    digest = "d0579852c03037a52308a640fff012c5ba3a0d7f7e960c207e23a9503d7c6ef4"
    xml = _curve_xml(ROWS, [0.25, 0.75], digest)
    ensemble = ParameterEnsemble.from_curve_xml(xml)
    assert ensemble.values.tolist() == ROWS and ensemble.digest == digest and ensemble.source == "Basin 24-hour"
    path = tmp_path / "curve.xml"
    path.write_text(xml, encoding="utf-8")
    assert ParameterEnsemble.from_curve_xml(path).digest == digest
    with pytest.raises(ValueError, match="does not match"):
        ParameterEnsemble.from_curve_xml(_curve_xml(ROWS, [0.25, 0.75], "0" * 64))
    with pytest.raises(ValueError, match="no imported ensemble"):
        ParameterEnsemble.from_curve_xml(_curve_xml(ROWS, [0.25, 0.75], None, imported=False))
    with pytest.raises(ValueError, match="is not implemented"):
        ParameterEnsemble.from_curve_xml(_curve_xml(ROWS, [0.25, 0.75], None, family="NoSuchFamily"))


def test_log_families_carry_their_logarithm_base() -> None:
    # Arrange: mu = 1 is a median of e in the natural base and of 10 in the default (older records') base.
    natural = ParameterEnsemble("LogNormal", [[1.0, 0.1]], base=math.e)
    default = ParameterEnsemble("LogNormal", [[1.0, 0.1]])

    # Act / Assert
    assert natural.base == math.e and default.base == 10.0
    assert natural.quantiles([0.5])[0, 0] == pytest.approx(math.e, rel=1e-12)
    assert default.quantiles([0.5])[0, 0] == pytest.approx(10.0, rel=1e-12)
    assert natural.distributions()[0].base == math.e
    assert natural != default and natural.digest == default.digest
    assert ParameterEnsemble("LogPearsonTypeIII", [[1.0, 0.1, 0.0]], base=math.e).quantiles([0.5])[0, 0] == \
        pytest.approx(math.e, rel=1e-9)
    assert ParameterEnsemble("LogNormal", [[1.0, 0.1], [1.2, 0.2]], [1.0, 3.0], base=2.0).equal_weight(7).base == 2.0
    with pytest.raises(ValueError, match="base"):
        ParameterEnsemble("LogNormal", [[1.0, 0.1]], base=1.0)
    with pytest.raises(ValueError, match="base"):
        ParameterEnsemble("Gumbel", [[10.0, 2.0]], base=math.e)


def test_the_base_round_trips_and_an_older_record_reads_as_base_ten(tmp_path: Path) -> None:
    # Arrange
    natural = ParameterEnsemble("LogNormal", [[1.0, 0.1]], base=math.e)

    # Act
    record = json.loads(natural.to_json())
    older = dict(record)
    del older["base"]

    # Assert
    assert record["base"] == math.e and ParameterEnsemble.from_json(json.dumps(record)) == natural
    assert ParameterEnsemble.from_json(json.dumps(older)).base == 10.0
    assert "base" not in json.loads(ParameterEnsemble("Gumbel", [[10.0, 2.0]]).to_json())
    pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    assert pq.read_schema(natural.to_parquet(tmp_path / "e.parquet")).metadata[b"base"] == repr(math.e).encode()
