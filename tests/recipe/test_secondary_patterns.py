"""The recipe's secondary pattern summaries: validation, Parquet round trip, refusals and unchanged identities."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow
import pytest
from pynumerics import copulas as rmc_copulas
from pynumerics import distributions as rmc_distributions
from recipe.secondary_pattern_cases import CASES, IDENTITY_FILE, identity, platform_key, shared_record, volume_primary
from secondary_world import hydrograph_patterns

from stochastics.recipe import PatternSummaryTable, Recipe, RecipeValidationError
from stochastics.recipe.model import SECONDARY_TOKEN_PATTERN
from stochastics.recipe.parquet import (
    MANIFEST_FILE,
    SECONDARY_PATTERN_MEMBER_PREFIX,
    read_recipe,
    secondary_pattern_file_name,
    write_recipe,
)
from stochastics.recipe.secondaries import CopulaLinkedSecondary, SeasonalSecondary, add_secondaries

TOKEN_A = "a" * 64 + "#0"
TOKEN_D = "d" * 64 + "#2"
PRIMARY_ROWS = 4


def secondary_patterns(rows: int):
    """Hydrograph summaries whose later rows (beyond the primary's four) are eligible in every month."""
    eligible = np.ones((rows, 12), dtype=bool)
    eligible[1:PRIMARY_ROWS, :6] = False
    weights = np.ones(rows)
    weights[PRIMARY_ROWS:] = 10.0
    return hydrograph_patterns(weights, eligible, 120.0 + 30.0 * np.arange(rows), np.zeros(rows))


def copula(token: str = TOKEN_A, rows: int = 7) -> CopulaLinkedSecondary:
    """A Gumbel-copula secondary with its own pattern set of ``rows`` summaries."""
    return CopulaLinkedSecondary(token, rmc_copulas.GumbelCopula(1.5), rmc_distributions.Gumbel(400.0, 80.0),
                                 secondary_patterns(rows), 48.0)


def with_copula(mode: str = "PointEstimate", realizations: int = 1, secondary_mode: str = "default") -> Recipe:
    """A volume-frequency primary of four patterns with a copula-linked secondary of seven."""
    return add_secondaries(volume_primary(mode, realizations), [copula()], mode=secondary_mode)


# -- the member in memory ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("secondary_mode", ["default"])
@pytest.mark.parametrize(("mode", "realizations"), [("PointEstimate", 1), ("FullUncertainty", 3)])
def test_a_secondary_pattern_set_larger_than_the_primary_is_stored_and_indexed(mode: str, realizations: int,
                                                                              secondary_mode: str) -> None:
    # Act
    recipe = with_copula(mode, realizations, secondary_mode)

    # Assert
    assert recipe.patterns.rows == PRIMARY_ROWS
    assert list(recipe.secondary_patterns) == [TOKEN_A]
    table = recipe.secondary_patterns[TOKEN_A]
    assert table.equals(secondary_patterns(7))
    ids = recipe.events()[f"pattern_id__{TOKEN_A}"]
    assert ids.max() >= PRIMARY_ROWS
    assert ids.max() < table.rows
    declaration = recipe.manifest.configuration["secondaries"]["declarations"][TOKEN_A]
    assert declaration["pattern_table_sha256"] == table.content_sha256


def test_the_member_is_frozen_and_sorted_by_token() -> None:
    # Arrange
    primary = volume_primary()

    # Act
    recipe = add_secondaries(primary, [copula(TOKEN_D, 5), copula(TOKEN_A, 7)])

    # Assert
    assert list(recipe.secondary_patterns) == [TOKEN_A, TOKEN_D]
    with pytest.raises(TypeError):
        recipe.secondary_patterns[TOKEN_A] = secondary_patterns(2)  # type: ignore[index]


def test_recipes_without_copula_secondaries_store_no_member() -> None:
    # Act
    seasonal = add_secondaries(volume_primary(), [SeasonalSecondary("b" * 64 + "#0", "knn", shared_record())])

    # Assert
    assert dict(volume_primary().secondary_patterns) == {}
    assert dict(seasonal.secondary_patterns) == {}


def test_secondaries_added_twice_keep_the_first_tokens_table() -> None:
    # Arrange
    once = add_secondaries(volume_primary(), [copula(TOKEN_A, 7)])

    # Act
    twice = add_secondaries(once, [copula(TOKEN_D, 5)])

    # Assert
    assert list(twice.secondary_patterns) == [TOKEN_A, TOKEN_D]
    assert twice.secondary_patterns[TOKEN_A].equals(once.secondary_patterns[TOKEN_A])


# -- refusals ------------------------------------------------------------------------------------------------------

def _refused(make, code: str) -> None:
    with pytest.raises(RecipeValidationError) as caught:
        make()
    assert caught.value.code == code


def without_recorded_hash(recipe: Recipe) -> Recipe:
    """The recipe with the declarations' recorded pattern-table hashes removed (so only the column rules apply)."""
    configuration = json.loads(json.dumps(dict(recipe.manifest.configuration)))
    for declaration in configuration["secondaries"]["declarations"].values():
        declaration.pop("pattern_table_sha256", None)
    return replace(recipe, manifest=replace(recipe.manifest, configuration=configuration))


@pytest.mark.parametrize("strip", [False, True])
def test_a_pattern_column_without_its_secondary_table_is_refused(strip: bool) -> None:
    recipe = with_copula()
    if strip:
        recipe = without_recorded_hash(recipe)
    _refused(lambda: replace(recipe, secondary_patterns={}), "secondary-patterns-missing")


def test_a_recorded_pattern_table_without_the_table_is_refused_on_a_declared_recipe() -> None:
    recipe = with_copula()
    _refused(lambda: Recipe(manifest=recipe.manifest, chunks=(), realizations=recipe.realizations),
             "secondary-patterns-missing")


def test_a_pattern_id_beyond_the_secondary_table_is_refused() -> None:
    recipe = without_recorded_hash(with_copula())
    _refused(lambda: replace(recipe, secondary_patterns={TOKEN_A: secondary_patterns(PRIMARY_ROWS)}),
             "pattern-reference")


def test_a_table_other_than_the_recorded_one_is_refused() -> None:
    recipe = with_copula()
    other = secondary_patterns(9)
    _refused(lambda: replace(recipe, secondary_patterns={TOKEN_A: other}), "input-fingerprint")


def test_a_table_no_column_indexes_is_refused() -> None:
    recipe = with_copula()
    tables = {TOKEN_A: recipe.secondary_patterns[TOKEN_A], TOKEN_D: secondary_patterns(2)}
    _refused(lambda: replace(recipe, secondary_patterns=tables), "secondary-patterns-unused")


@pytest.mark.parametrize("tables", [
    {"not-a-token": secondary_patterns(2)},
    {TOKEN_A.upper(): secondary_patterns(2)},
    {TOKEN_A: "patterns"},
    {TOKEN_A: PatternSummaryTable.empty()},
    [("token", "table")],
])
def test_malformed_members_are_refused(tables) -> None:
    _refused(lambda: replace(volume_primary(), secondary_patterns=tables), "secondary-patterns")


# -- Parquet -------------------------------------------------------------------------------------------------------

def test_the_file_name_spells_the_token_and_refuses_other_names() -> None:
    # Assert
    assert secondary_pattern_file_name(TOKEN_D) == f"secondary-patterns-{'d' * 64}-2.parquet"
    assert SECONDARY_TOKEN_PATTERN.match(TOKEN_D)
    for bad in ("a#0", TOKEN_A + "/..", 7):
        with pytest.raises(ValueError, match="content token"):
            secondary_pattern_file_name(bad)  # type: ignore[arg-type]


@pytest.mark.parametrize(("mode", "realizations"), [("PointEstimate", 1), ("FullUncertainty", 3)])
def test_the_member_round_trips_byte_for_byte(tmp_path: Path, mode: str, realizations: int) -> None:
    # Arrange
    recipe = add_secondaries(volume_primary(mode, realizations), [copula(TOKEN_D, 5), copula(TOKEN_A, 7)])

    # Act
    written = write_recipe(tmp_path / "first", recipe)
    restored = read_recipe(tmp_path / "first")
    write_recipe(tmp_path / "second", restored)

    # Assert
    first = {p.name: p.read_bytes() for p in sorted((tmp_path / "first").iterdir())}
    second = {p.name: p.read_bytes() for p in sorted((tmp_path / "second").iterdir())}
    assert first == second
    assert {secondary_pattern_file_name(TOKEN_A), secondary_pattern_file_name(TOKEN_D)} <= set(first)
    member = written.members[SECONDARY_PATTERN_MEMBER_PREFIX + TOKEN_A]
    assert member.file == secondary_pattern_file_name(TOKEN_A)
    assert member.rows == 7
    assert member.content_sha256 == recipe.secondary_patterns[TOKEN_A].content_sha256
    assert restored.fingerprint == recipe.fingerprint
    assert list(restored.secondary_patterns) == [TOKEN_A, TOKEN_D]
    for token, table in recipe.secondary_patterns.items():
        assert restored.secondary_patterns[token].equals(table)
    assert restored.events().equals(recipe.events())


def _rewrite_members(folder: Path, change) -> None:
    """Edit the members of a written manifest (outside the fingerprint)."""
    path = folder / MANIFEST_FILE
    document = json.loads(path.read_bytes())
    change(document["members"])
    path.write_bytes(json.dumps(document).encode("utf-8"))


@pytest.mark.parametrize(("damage", "code"), [
    (lambda folder: (folder / secondary_pattern_file_name(TOKEN_A)).unlink(), "member-missing"),
    (lambda folder: (folder / secondary_pattern_file_name(TOKEN_A)).write_bytes(b"PAR1"), "member-digest"),
    (lambda folder: _rewrite_members(folder, lambda m: m.pop(SECONDARY_PATTERN_MEMBER_PREFIX + TOKEN_A)),
     "secondary-patterns-missing"),
    (lambda folder: _rewrite_members(folder, lambda m: m[SECONDARY_PATTERN_MEMBER_PREFIX + TOKEN_A].update(
        file="patterns.parquet")), "member-metadata"),
    (lambda folder: _rewrite_members(folder, lambda m: m.update(
        {SECONDARY_PATTERN_MEMBER_PREFIX + "../x": m["patterns"]})), "member-metadata"),
])
def test_the_reader_refuses_damaged_or_missing_secondary_members(tmp_path: Path, damage, code: str) -> None:
    # Arrange
    folder = tmp_path / "recipe"
    write_recipe(folder, with_copula())
    damage(folder)

    # Act / Assert
    _refused(lambda: read_recipe(folder), code)


def test_a_secondary_member_of_another_token_is_refused(tmp_path: Path) -> None:
    # Arrange: the file of TOKEN_D is renamed and recorded as TOKEN_A's.
    folder = tmp_path / "recipe"
    write_recipe(folder, add_secondaries(volume_primary(), [copula(TOKEN_D, 7)]))
    source = folder / secondary_pattern_file_name(TOKEN_D)
    source.rename(folder / secondary_pattern_file_name(TOKEN_A))

    def swap(members: dict) -> None:
        record = members.pop(SECONDARY_PATTERN_MEMBER_PREFIX + TOKEN_D)
        members[SECONDARY_PATTERN_MEMBER_PREFIX + TOKEN_A] = dict(record, file=secondary_pattern_file_name(TOKEN_A))

    _rewrite_members(folder, swap)

    # Act / Assert: the file's member metadata names TOKEN_D.
    _refused(lambda: read_recipe(folder), "member-metadata")


# -- the unchanged identities of recipes without the member --------------------------------------------------------

@pytest.mark.parametrize("name", list(CASES))
@pytest.mark.usefixtures("pinned_generator_version")
def test_recipes_without_secondary_patterns_keep_their_identities(tmp_path: Path, name: str) -> None:
    # Arrange
    recorded = json.loads(IDENTITY_FILE.read_text(encoding="utf-8")).get(platform_key())
    if recorded is None:
        pytest.skip(f"no identities were recorded on {platform_key()}")
    expected = recorded["cases"][name]

    # Act
    recipe = CASES[name]()
    actual = identity(recipe, tmp_path / name)
    restored = read_recipe(tmp_path / name)

    # Assert: the decisions and every writer-independent content hash, then the files themselves.
    assert dict(recipe.secondary_patterns) == {}
    assert actual["recipe_fingerprint"] == expected["recipe_fingerprint"]
    assert actual["content"] == expected["content"]
    assert sorted(actual["files"]) == sorted(expected["files"])
    assert restored.fingerprint == expected["recipe_fingerprint"]
    if pyarrow.__version__ == recorded["pyarrow"]:
        assert actual["files"] == expected["files"]
        assert actual["manifest_sha256"] == expected["manifest_sha256"]
