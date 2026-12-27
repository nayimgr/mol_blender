import json

import pytest

from mol_blender import chain_scheme, core
from mol_blender.presets import preset_path, required_capabilities

SCHEME_PRESETS = ("flare_clay", "flare_sand", "flare_fur", "flare_glass", "crest_clay", "crest_clay_dark",
                  "crest_ligand", "crest_ligand_dark")


def style(name="flare_clay"):
    return json.loads(preset_path(name).read_text())


def resolved(lengths, **scheme):
    doc = style()
    doc["geometry"]["chain_scheme"].update(scheme)
    core.validate_style_document(doc)
    return chain_scheme.resolve(doc, lengths, list(lengths))


def chains(doc, name):
    return next((s["selection"]["chain"] for s in doc["styles"] if s["name"] == name), None)


def test_auto_highlights_small_partners_and_grades_neutral_context():
    doc = resolved({"C": 316, "B": 318, "D": 317, "A": 163, "E": 165})
    assert chains(doc, "highlight_cartoon") == ["A", "E"]
    assert chains(doc, "context_cartoon") == ["C", "B", "D"]
    palettes = doc["geometry"]["chain_sequence_palettes"]
    assert palettes["A"] == chain_scheme.NAMED_PALETTES["flare"]
    neutrals = [palettes[c] for c in "CBD"]
    assert all(a == b for a, b in neutrals) and len({a for a, _ in neutrals}) == 3
    assert "chain_scheme" not in doc["geometry"]
    core.validate_style_document(doc)  # The resolved form is an ordinary style.


def test_similar_lengths_highlight_one_chain_and_single_chain_drops_context():
    assert chains(resolved({"A": 100, "B": 101}), "highlight_cartoon") == ["A"]
    alone = resolved({"X": 80})
    assert chains(alone, "highlight_cartoon") == ["X"] and chains(alone, "context_cartoon") is None


def test_explicit_chains_and_flat_palette_steps():
    doc = resolved({"A": 100, "B": 300, "C": 300}, highlight_chains=["B", "C"], highlight_mode="chain",
                   highlight="crest")
    palettes = doc["geometry"]["chain_sequence_palettes"]
    assert palettes["B"][0] == palettes["B"][1] != palettes["C"][0]
    with pytest.raises(ValueError, match="Available chains: A"):
        resolved({"A": 10}, highlight_chains=["Z"])


def test_styles_without_scheme_are_untouched():
    doc = style("mint_sky_assembly")
    assert chain_scheme.resolve(doc, {"A": 1}, ["A"]) is doc


@pytest.mark.parametrize("name", SCHEME_PRESETS)
def test_scheme_presets_need_no_chain_letters(name):
    doc = core.load_and_validate_style_json(preset_path(name))
    assert not any("chain" in s["selection"] or "chain" in s["selection"].get("query", "") for s in doc["styles"])
    assert "geometry.chain_scheme" in required_capabilities(doc)


def test_texture_capabilities_and_invalid_combinations():
    assert "material.fur" in required_capabilities(style("flare_fur"))
    assert "material.grain" in required_capabilities(style("flare_sand"))
    bad = style()
    del bad["geometry"]["chain_scheme"]
    with pytest.raises(core.StyleValidationError, match="role requires"):
        core.validate_style_document(bad)
    both = style()
    both["geometry"]["chain_sequence_palettes"] = {"*": ["#000000", "#FFFFFF"]}
    with pytest.raises(core.StyleValidationError, match="not both"):
        core.validate_style_document(both)
    moving = style("flare_fur")
    moving["output"]["animation"] = {"mode": "none", "states": [1, 2]}
    with pytest.raises(core.StyleValidationError, match="static fur"):
        core.validate_style_document(moving)


def test_ligand_presets_highlight_no_chain_until_named():
    doc = chain_scheme.resolve(style("crest_ligand"), {"A": 100, "B": 300}, ["A", "B"])
    assert chains(doc, "highlight_cartoon") is None and chains(doc, "context_cartoon") == ["A", "B"]
    named = style("crest_ligand")
    named["geometry"]["chain_scheme"]["highlight_chains"] = ["A"]
    assert chains(chain_scheme.resolve(named, {"A": 100, "B": 300}, ["A", "B"]), "highlight_cartoon") == ["A"]
