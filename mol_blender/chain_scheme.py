"""Neutral context chains plus highlighted chains, resolved for each structure.

Presets describe roles ("highlight", "context") instead of chain letters. The
renderer resolves them once, after loading, into the existing explicit
chain_sequence_palettes and chain selections. Standard library only.
"""
from __future__ import annotations

import copy

# Eight evenly spaced colors from seaborn's sequential palettes (BSD-3-Clause).
NAMED_PALETTES = {
    "flare": ["#EDB081", "#E98D6B", "#E3685C", "#D14A61", "#B13C6C", "#8F3371", "#6C2B6D", "#4B2362"],
    "crest": ["#86BE91", "#68AF90", "#509E90", "#3D8E8E", "#2A7D8C", "#1D6C8A", "#1F5985", "#27457C"],
    "mako": ["#28192E", "#3B2E5D", "#40498E", "#366A9F", "#348BA6", "#38AAAC", "#55CAAD", "#A1DFB9"],
    "rocket": ["#2A1636", "#541E4E", "#841E5A", "#B41658", "#DD2C45", "#F06043", "#F5946B", "#F6C19F"],
}
# "auto" highlights small partners: chains near the shortest length, when that
# length is clearly below the longest chain's. Otherwise only one chain.
AUTO_MAX_RATIO = 0.7
AUTO_LENGTH_TOLERANCE = 1.1


def palette_colors(value):
    return list(NAMED_PALETTES[value]) if isinstance(value, str) else list(value)


def sample(colors, position):
    """Interpolate a hex ramp in sRGB; position runs from 0 to 1."""
    if len(colors) == 1:
        return colors[0].upper()
    scaled = min(1.0, max(0.0, position)) * (len(colors) - 1)
    low = min(int(scaled), len(colors) - 2)
    weight = scaled - low
    pair = [[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in (colors[low], colors[low + 1])]
    return "#" + "".join(f"{round(a * (1 - weight) + b * weight):02X}" for a, b in zip(*pair))


def highlighted_chains(requested, protein_lengths, all_chains):
    if requested == "none":
        return []
    if requested != "auto":
        missing = [chain for chain in requested if chain not in all_chains]
        if missing:
            raise ValueError(f"highlight_chains not in the structure: {', '.join(missing)}. "
                             f"Available chains: {', '.join(all_chains)}")
        return list(dict.fromkeys(requested))
    if not protein_lengths:
        return []
    shortest, longest = min(protein_lengths.values()), max(protein_lengths.values())
    if shortest <= AUTO_MAX_RATIO * longest:
        return [c for c, n in protein_lengths.items() if n <= AUTO_LENGTH_TOLERANCE * shortest]
    return [next(iter(protein_lengths))]


def resolve(style, protein_lengths, all_chains):
    """Return a style without chain_scheme/role; unchanged when neither is used.

    protein_lengths maps chain ID to residue count, all_chains lists every
    polymer chain, both in file order.
    """
    scheme = style.get("geometry", {}).get("chain_scheme")
    if not scheme:
        return style
    style = copy.deepcopy(style)
    del style["geometry"]["chain_scheme"]
    all_chains = list(all_chains)
    highlight = highlighted_chains(scheme.get("highlight_chains", "auto"), protein_lengths, all_chains)
    context = [chain for chain in all_chains if chain not in highlight]
    ramp, neutral = palette_colors(scheme["highlight"]), palette_colors(scheme["context"])
    # Ligand-only chains take the middle neutral.
    palettes = {"*": [sample(neutral, .5)] * 2}
    for index, chain in enumerate(context):
        palettes[chain] = [sample(neutral, index / (len(context) - 1) if len(context) > 1 else .5)] * 2
    for index, chain in enumerate(highlight):
        palettes[chain] = (ramp if scheme.get("highlight_mode", "sequence") == "sequence"
                           else [sample(ramp, (index + .5) / len(highlight))] * 2)
    style["geometry"]["chain_sequence_palettes"] = palettes
    styles = []
    for entry in style["styles"]:
        role = entry.get("selection", {}).pop("role", None)
        if role:
            chains = highlight if role == "highlight" else context
            if not chains:
                continue  # A single-chain structure has no context to draw.
            entry["selection"]["chain"] = chains
        styles.append(entry)
    style["styles"] = styles
    return style
