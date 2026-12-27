"""Hair strands grown from the rendered surface of materials with `fur`.

Strands are real Cycles curves in a separate object; molecular geometry is not
changed. Imported only within Blender. One angstrom is 0.01 world units.
"""
from __future__ import annotations

import bpy
import numpy as np

ANGSTROM = 0.01
POINTS = 6
MAX_STRANDS = 1_500_000


def _read(collection, name, width, dtype=np.float32):
    values = np.empty(len(collection) * width, dtype=dtype)
    collection.foreach_get(name, values)
    return values.reshape(-1, width) if width > 1 else values


def _corner_colors(mesh, attribute, vertices, loops, polygons):
    """Triangle-corner colors for a point, corner or face attribute."""
    data = mesh.attributes.get(attribute)
    if data is None:
        raise RuntimeError(f"Fur surface has no {attribute} attribute")
    colors = _read(data.data, "color", 4)
    index = {"POINT": vertices, "CORNER": loops, "FACE": np.repeat(polygons[:, None], 3, 1)}[data.domain]
    return colors[index]


def _strand_material(name, config, colored):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    bsdf = tree.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.85
    bsdf.inputs["Specular IOR Level"].default_value = 0.12
    # Darker roots give the coat depth without a glossy hair shader.
    info = tree.nodes.new("ShaderNodeHairInfo")
    ramp = tree.nodes.new("ShaderNodeMapRange")
    ramp.inputs["To Min"].default_value = 1.0 - config["root_darkening"]
    ramp.inputs["To Max"].default_value = 1.3  # Offset the light lost between strands.
    tree.links.new(info.outputs["Intercept"], ramp.inputs["Value"])
    shade = tree.nodes.new("ShaderNodeVectorMath")
    shade.operation = "SCALE"
    if colored:
        attribute = tree.nodes.new("ShaderNodeAttribute")
        attribute.attribute_name = "StrandColor"
        tree.links.new(attribute.outputs["Color"], shade.inputs[0])
    else:
        from mol_blender.geometry import linear_color
        shade.inputs[0].default_value = linear_color(config["base_color"])[:3]
    tree.links.new(ramp.outputs["Result"], shade.inputs["Scale"])
    tree.links.new(shade.outputs["Vector"], bsdf.inputs["Base Color"])
    tree.links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])
    return material


def _grow(obj, mesh, slots, config, attribute, rng):
    mesh.calc_loop_triangles()
    triangles = mesh.loop_triangles
    faces = _read(triangles, "material_index", 1, np.int32)
    keep = np.isin(faces, slots)
    if not keep.any():
        return None
    vertices = _read(triangles, "vertices", 3, np.int32)[keep]
    loops = _read(triangles, "loops", 3, np.int32)[keep]
    polygons = _read(triangles, "polygon_index", 1, np.int32)[keep]
    matrix = np.array(obj.matrix_world, dtype=np.float64)
    points = _read(mesh.vertices, "co", 3) @ matrix[:3, :3].T + matrix[:3, 3]
    normals = _read(mesh.vertices, "normal", 3) @ np.linalg.inv(matrix[:3, :3])
    corners = points[vertices]
    area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1) / 2
    total = area.sum()
    if total <= 0:
        return None
    count = int(round(total / ANGSTROM ** 2 * config["density"]))
    if count > MAX_STRANDS:
        raise ValueError(f"Fur needs {count} strands (limit {MAX_STRANDS}); lower materials.*.fur.density "
                         "or give fur to fewer chains")
    if count < 1:
        return None
    chosen = rng.choice(len(area), size=count, p=area / total)
    u, v = rng.random(count), rng.random(count)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    weights = np.stack([1 - u - v, u, v], axis=1)[:, :, None]
    roots = (corners[chosen] * weights).sum(1)
    direction = (normals[vertices[chosen]] * weights).sum(1)
    direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-9)
    # Each strand leans in its own direction, and progressively along its length.
    lean = rng.normal(size=(count, 3))
    lean -= direction * (lean * direction).sum(1, keepdims=True)
    lean /= np.maximum(np.linalg.norm(lean, axis=1, keepdims=True), 1e-9)
    length = config["length_angstrom"] * ANGSTROM * rng.uniform(.65, 1.0, size=(count, 1))
    side = np.cross(direction, lean)
    t = np.linspace(0, 1, POINTS)
    strands = np.empty((count, POINTS, 3), dtype=np.float32)
    phase = rng.uniform(0, 2 * np.pi, size=(count, 1))
    for i, step in enumerate(t):
        bend = lean * config["bend"] * step ** 2
        angle = phase + step * 2 * np.pi
        curl = config["curl"] * .25 * step * (lean * np.cos(angle) + side * np.sin(angle))
        strands[:, i] = roots + length * (direction * step + bend + curl)
    colors = None
    if attribute:
        colors = (_corner_colors(mesh, attribute, vertices, loops, polygons)[chosen] * weights).sum(1)
    return strands, colors


def add_fur(objects, material_config, *, seed=0, follow_color=False):
    """Grow strands on every created object; returns the strand count."""
    furry = {name: cfg for name, cfg in material_config.items() if cfg.get("fur")}
    if not furry:
        return 0
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    rng = np.random.default_rng(seed)
    total, seen = 0, set()
    for obj in objects:
        if obj.as_pointer() in seen or obj.type != "MESH" or obj.hide_render:
            continue
        seen.add(obj.as_pointer())
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        try:
            names = [material.name if material else "" for material in mesh.materials]
            for name, cfg in furry.items():
                slots = [i for i, slot in enumerate(names) if slot == name]
                if not slots:
                    continue
                attribute = "Color" if follow_color else cfg.get("color_attribute")
                grown = _grow(obj, mesh, slots, cfg["fur"], attribute, rng)
                if grown is None:
                    continue
                strands, colors = grown
                count = len(strands)
                curves = bpy.data.hair_curves.new(f"Fur {name}")
                curves.add_curves([POINTS] * count)
                curves.attributes["position"].data.foreach_set("vector", strands.ravel())
                taper = np.linspace(1, .25, POINTS, dtype=np.float32) * cfg["fur"]["radius_angstrom"] * ANGSTROM
                radius = curves.attributes.get("radius") or curves.attributes.new("radius", "FLOAT", "POINT")
                radius.data.foreach_set("value", np.tile(taper, count))
                if colors is not None:
                    strand_color = curves.attributes.new("StrandColor", "FLOAT_COLOR", "CURVE")
                    strand_color.data.foreach_set("color", colors.astype(np.float32).ravel())
                curves.materials.append(_strand_material(
                    f"Fur {name}", {**cfg["fur"], "base_color": cfg.get("base_color", "#A9C7E7")}, colors is not None))
                bpy.context.scene.collection.objects.link(bpy.data.objects.new(f"Fur {name} {total}", curves))
                total += count
        finally:
            evaluated.to_mesh_clear()
    if not total:
        raise RuntimeError("Fur material produced no strands: its style has no mesh surface")
    return total
