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

import pickle
from types import SimpleNamespace

import pytest

import renpy
from renpy.display.render import Render
from renpy.display.transition import Dissolve, ImageDissolve, MultipleTransition


def test_transition_stall_rebases_only_the_transition_and_its_timer():
    """The transition and pause must finish together, leaving unrelated animation clocks alone."""
    box = SimpleNamespace(start_times=[1.0, 2.0, 2.0], anim_times=[1.0, 2.0, 2.0])
    clocks = [(box, 1), (box, 2)]
    starts = {None: 2.0}
    renpy.display.core._rebase_transition(clocks, starts, 0.08)
    assert starts[None] == 2.0
    renpy.display.core._rebase_transition(clocks, starts, 0.3)
    assert starts[None] == 2.25
    assert box.start_times == box.anim_times == [1.0, 2.25, 2.25]


def test_multiple_transition_warms_once_per_target(mocker):
    """A changing incoming render must not force another hidden draw on each outgoing frame."""
    mocker.patch.object(renpy.config, "rebase_slow_draws", True)
    mocker.patch.object(renpy.display.render, "models", True)
    mocker.patch.object(renpy.game, "less_updates", False)
    draw = mocker.patch.object(renpy.display, "draw")
    incoming = mocker.Mock()
    transition = MultipleTransition.__new__(MultipleTransition)
    first = SimpleNamespace(delay=1.0)
    transition.transitions = [first, SimpleNamespace(delay=1.0)]
    mocker.patch.object(renpy.display.render, "render", side_effect=lambda d, *a: Render(80, 80) if d is first else incoming)
    mocker.patch.object(renpy.display.render, "redraw")
    for t in (0.0, 0.25, 0.5):
        transition.render(80, 80, t, t)
    draw.load_all_textures.assert_called_once()
    incoming.render_to_texture.assert_called_once_with()


class _CountingDisplayable(renpy.display.displayable.Displayable):
    def __init__(self, width=100, height=100):
        super().__init__()
        self.width = width
        self.height = height
        self.calls = 0

    def render(self, width, height, st, at):
        self.calls += 1
        return Render(self.width, self.height)


@pytest.mark.parametrize("cls", [Dissolve, ImageDissolve])
def test_freeze_old_caches_old_widget_and_drops_from_saves(cls, mocker):
    mocker.patch.object(renpy.display.render, "models", True)
    mocker.patch.object(renpy.display.transition, "render", side_effect=lambda d, w, h, st, at: d.render(w, h, st, at))
    old_d = _CountingDisplayable()
    new_d = _CountingDisplayable()
    if cls is Dissolve:
        t = Dissolve(1.0, old_widget=old_d, new_widget=new_d, freeze_old=True)
    else:
        mask = _CountingDisplayable()
        t = ImageDissolve(mask, 1.0, old_widget=old_d, new_widget=new_d, freeze_old=True)
        t.image = mask
    t.style = SimpleNamespace(mipmap=False)

    t.render(100, 100, 0.2, 0.2)
    t.render(100, 100, 0.6, 0.6)
    assert old_d.calls == 1
    assert new_d.calls == 2
    assert t._frozen_old is not None

    restored = pickle.loads(pickle.dumps(t))
    assert restored.freeze_old is True
    assert restored._frozen_old is None

    t.render(100, 100, 1.0, 1.0)
    assert t._frozen_old is None

    t.render(100, 100, 0.3, 0.3)
    assert old_d.calls == 2
    t.per_interact()
    assert t._frozen_old is None


@pytest.mark.parametrize("cls", [Dissolve, ImageDissolve])
def test_freeze_old_invalidates_on_size_generation_and_killed(cls, mocker):
    """Frozen old render is invalidated on size changes, context generation bumps, or killed renders."""
    loader = SimpleNamespace(generation=1)
    mocker.patch.object(renpy.display, "draw", SimpleNamespace(texture_loader=loader), create=True)
    mocker.patch.object(renpy.display.render, "models", True)
    mocker.patch.object(renpy.display.transition, "render", side_effect=lambda d, w, h, st, at: d.render(w, h, st, at))

    old_d = _CountingDisplayable()
    new_d = _CountingDisplayable()
    if cls is Dissolve:
        t = Dissolve(1.0, old_widget=old_d, new_widget=new_d, freeze_old=True)
    else:
        mask = _CountingDisplayable()
        t = ImageDissolve(mask, 1.0, old_widget=old_d, new_widget=new_d, freeze_old=True)
        t.image = mask
    t.style = SimpleNamespace(mipmap=False)
    assert "_frozen_key" in t.nosave

    t.render(100, 100, 0.2, 0.2)
    t.render(100, 100, 0.3, 0.3)
    assert old_d.calls == 1

    # Target size change forces re-render of old_widget.
    t.render(200, 100, 0.4, 0.4)
    assert old_d.calls == 2

    # Texture loader generation change forces re-render.
    loader.generation = 2
    t.render(200, 100, 0.5, 0.5)
    assert old_d.calls == 3

    # A killed frozen Render forces re-render.
    t._frozen_old.killed = True
    t.render(200, 100, 0.6, 0.6)
    assert old_d.calls == 4

    restored = pickle.loads(pickle.dumps(t))
    assert restored._frozen_key is None
