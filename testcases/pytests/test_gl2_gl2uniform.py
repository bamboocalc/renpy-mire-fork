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


"""
Tests for renpy.gl2.gl2uniform, the code that sets shader uniforms.
"""

import re
from pathlib import Path

import pytest

import renpy
from renpy.gl2.gl2uniform import UNIFORM_GETTER_CLASSES, GLTFDepthGetter, SamplerSetter
from renpy.uguu import GL_TEXTURE_2D


@pytest.mark.parametrize(
    ("uniform_name", "suffix"),
    [
        ("tex0", "tex0"),
        ("tex3", "tex3"),
        ("u_myuniform", "myuniform"),
        ("user_tex", "user_tex"),
        ("u_mask_LOCAL_test_DOT_part_2_11", "mask"),
    ],
)
def test_sampler_property_keys(uniform_name: str, suffix: str) -> None:
    """
    Per-sampler texture_wrap and texture_scaling properties are named after the sampler uniform, with the
    u_ prefix removed only when present. Model.texture(texture_wrap=...) sets texture_wrap_tex0 and friends,
    so the built-in tex samplers must keep their full names (#7486). A name like user_tex starts with "u"
    but not "u_", and must also be left alone. Every instance of a repeatable shader part uses the properties named
    after the sampler the part declares. Constructing the setter makes no GL calls, so the getter and
    location can be placeholders.
    """

    setter = SamplerSetter(uniform_name, "sampler2D", 0, None, 0, GL_TEXTURE_2D)

    assert setter.texture_wrap_key == "texture_wrap_" + suffix
    assert setter.texture_scaling_key == "texture_scaling_" + suffix


def test_depth_samplers_are_highp() -> None:
    """
    GLSL ES fragment shaders default sampler2D to lowp, and a texture lookup returns the sampler's precision.
    Drivers that lower lowp lookups to half floats can't hold the 1.5 / 2**24 depth peeling comparisons, so
    every built-in sampler bound to a depth texture has to be declared highp.
    """

    depth = {name for name, (getter, _type) in UNIFORM_GETTER_CLASSES.items() if getter is GLTFDepthGetter}
    source = (Path(renpy.__file__).parent / "common" / "_shaders.rpym").read_text(encoding="utf-8")
    declared = [(precision, name) for precision, name in re.findall(r"uniform\s+(?:(\w+)\s+)?sampler2D\s+(\w+);", source)
        if name in depth]

    assert {name for _precision, name in declared} == depth
    assert sorted({name for precision, name in declared if precision != "highp"}) == []


def test_array_setter_rejects_negative_length():
    """ArraySetter rejects negative lengths before allocating scratch and previous comparison buffers."""
    from renpy.gl2 import gl2uniform

    with pytest.raises(ValueError, match="negative"):
        gl2uniform.FloatArraySetter("u_arr", "float", 0, None, -1)

    setter = gl2uniform.FloatArraySetter("u_arr", "float", 0, None, 0)
    assert isinstance(setter, gl2uniform.ArraySetter)
