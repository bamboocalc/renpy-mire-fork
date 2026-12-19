# Copyright 2004-2026 Tom Rothamel <pytom@bishoujo.us>
#
# Permission is hereby granted, free of charge, to any person
# obtaining a copy of this software and associated documentation files
# (the "Software"), to deal in the Software without restriction,
# including without limitation the rights to use, copy, modify, merge,
# publish, distribute, sublicense, and/or sell copies of the Software,
# and to permit persons to whom the Software is furnished to do so,
# subject to the following conditions:
#
# The above copyright notice and this permission notice shall be
# included in all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
# EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
# MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
# NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
# LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
# OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
# WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

"""Replay one Waterfront measurement using Mire's existing Linux probe and isolated game mirror."""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path


def instrument(probe, size, lead, keep_home):
    """Check the cache and actual GLTexture.loaded flags separately. Stop polling if the cache cannot fit a set."""
    probe = probe.replace("init 999 python:", "init 999 python:\n    config.enable_steam = False")
    start = probe.index("    $ renpy.set_physical_size")
    end = probe.index("    $ gltf_sway_enabled", start)
    probe = (
        probe[:start]
        + f"""    $ renpy.display.draw.info["max_window_size"] = {size}
    $ renpy.set_physical_size({size})
"""
        + probe[end:]
    )
    if keep_home:
        probe = probe.replace(
            "    $ renpy.free_memory()", "    $ _active_location_prediction_images = ()\n    $ renpy.free_memory()"
        )
    else:
        pos = probe.index("    $ renpy.free_memory()")
        probe = (
            probe[:pos]
            + """    $ _set_location_prediction_assets(n for n in _active_location_prediction_images if not n.startswith("bg "))
"""
            + probe[pos:]
        )
    start = probe.index("            begin = time.perf_counter()")
    end = probe.index("            renpy.pause(0.05", start)
    probe = (
        probe[:start]
        + f"""            from renpy.gl2 import assimp
            assert models
            lead_start = time.perf_counter()
            if {lead} and key == "day_cold":
                renpy.start_predict(*models)
                _gltf_predict_imports(models)
                renpy.pause({lead}, hard=True)
            begin = time.perf_counter()
            deadline = begin + 60.0
            prepare_gltf_background(image)
            prepared = time.perf_counter()
            renpy.scene()
            renpy.show(image)
            shown = time.perf_counter()
            while not _gltf_models_ready(models, uploaded=False) and time.perf_counter() < deadline:
                renpy.pause(0.1, hard=True)
            ready = time.perf_counter()
            def loaded_counts():
                textures = set()
                for model in models:
                    data = assimp.cache.get(model.cache_key)
                    if data is None:
                        raise RuntimeError("Model unavailable during readiness check for " + key)
                    textures.update(t for t in model.visit() if getattr(t, "cache", False) and not assimp._is_null_texture(t))
                entries = [_imcache.cache.get(t) for t in textures]
                loaded = sum(1 for e in entries if e and e.texture is not None and _imcache._texture_loaded(e.texture))
                return loaded, len(textures)
            initial, count = loaded_counts()
            loaded = initial
            while loaded < count and time.perf_counter() < deadline:
                renpy.pause(0.1, hard=True)
                loaded, count = loaded_counts()
            upload = time.perf_counter()
            if {lead} and key == "day_cold":
                renpy.stop_predict(*models)
"""
        + probe[end:]
    )
    pos = probe.index("            rlz4_results.append(")
    end = probe.index('"prepare_s"', pos)
    return (
        probe[:pos]
        + """            first = next((t - begin for t in renpy.display.interface.frame_times if t >= shown), None)
            used = {t for m in models for t in m.visit() if getattr(t, "cache", False)}
            aliases = [f for t in used for f in t.predict_files() if config.renamed_files.get(f.lower(), "").startswith("rlz4/")]
            if aliases:
                with renpy.file(aliases[0]) as stream:
                    assert stream.read(4) == b"RLZ4"
            rlz4_results.append({"case": key, "first_draw_s": first, "lead_s": begin - lead_start,
                "rlz4_inputs": len(aliases),
                "loaded_at_cache": initial, "loaded": loaded, "required": count, "upload_s": upload - begin,
                "runtime_aliases": sum(t.startswith("rlz4/") for t in config.renamed_files.values()),
                "rg8_maps": sum(bool(getattr(e, "rg8", False)) for e in _imcache.cache.values()),
                "rg8_cache_savings_mib": sum(e.width * e.height * 2 * 1.34 for e in _imcache.cache.values()
                                             if getattr(e, "rg8", False)) / 1024**2,
                """
        + probe[end:]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="New directory for JSON, captures and logs")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--overlay", type=Path, help="Verified RLZ4 asset root. Omit for QOI.")
    mode.add_argument("--runtime", action="store_true", help="Use the game's installed runtime image aliases.")
    parser.add_argument("--lead", type=float, choices=(0, 0.8, 2), default=0)
    parser.add_argument("--keep-home", action="store_true")
    parser.add_argument("--uhd", action="store_true")
    args = parser.parse_args()
    args.engine = Path.cwd()
    sys.path.insert(0, str(args.engine.parent / "tmoma/tools"))
    import benchmark_rlz4_textures as bench

    args.set = "waterfront"
    args.autocap = 0
    names = bench.SET_MODELS[args.set]
    arm = "runtime" if args.runtime else "rlz4" if args.overlay else "qoi"
    if args.overlay:
        args.overlay = args.overlay.resolve(strict=True)
    pins = bench.pins(names, args.overlay) if args.overlay else {}
    bg = (args.overlay or bench.PROJECT_ROOT / "game") / "images/bg"
    paths = {bg / name for name in names}
    for name in names:
        doc, _ = bench.read_glb((bg / name).read_bytes())
        for image in doc["images"]:
            path = (bg / image["uri"]).resolve(strict=True)
            if path.parent != (bg / "shared_textures").resolve():
                raise ValueError(f"Unexpected texture path {path}")
            paths.add(path)

    size = (3840, 2160) if args.uhd else (1280, 720)
    bench.PROBE = instrument(bench.PROBE, size, args.lead, args.keep_home)
    if args.runtime:
        paths.update((bg.parents[1] / "rlz4").rglob("*.rlz4"))
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as work:
        args.stage_dir = Path(work) / "stage"
        os.environ.update(
            HOME=work,
            RENPY_NO_STEAM="1",
            SDL_VIDEO_DRIVER="offscreen",
            SDL_AUDIO_DRIVER="dummy",
            RENPY_RENDERER="gl2",
            RENPY_CENTER_WINDOW="1",
            PYTHONDONTWRITEBYTECODE="1",
        )
        bench.mirror(bench.PROJECT_ROOT / "game", args.stage_dir / "game")
        result = bench.run(args, arm, 0, pins, sorted(paths))
    assert result["renderer"]["renderer"] == "gl2" and tuple(result["physical_size"]) == size
    for case in result["cases"]:
        print(json.dumps({k: v for k, v in case.items() if k not in ("loading_draw", "steady_draw", "memory")}))
        if args.runtime:
            assert case["rlz4_inputs"] > 0
        assert case["required"] == case["loaded"] > 0 and case["first_draw_s"] is not None, case["case"]


if __name__ == "__main__":
    main()
