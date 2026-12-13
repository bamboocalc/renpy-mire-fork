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

"""Reachability across game data and rollback checkpoints."""

from renpy import rollback
from renpy.object import Object


def test_reached_visits_keys_values_and_cycles():
    key, item = object(), object()
    pair = (item, 42, 3.5, "text", b"bytes", False, None)
    children = [pair]
    root = {key: children}
    children.append(root)
    reachable = {}
    visits = []
    rollback.reached(root, reachable, lambda: visits.append(True))

    expected = (root, key, children, pair, *pair)
    assert set(reachable) == {id(v) for v in expected}
    assert all(reachable[id(v)] is v for v in expected)
    assert len(visits) == len(expected) + 1  # The cycle still yields to the autosave waiter.


def test_reached_visits_subclass_fields_and_respects_exclusions():
    class NamedValue(str):
        nosave = ("temporary",)

    class Inventory(list):
        pass

    saved, skipped = object(), object()
    name = NamedValue("story")
    name.saved = saved
    name.temporary = skipped
    items = Inventory()
    items.name = name

    reachable = {}
    rollback.reached(items, reachable, None)
    assert id(saved) in reachable
    assert id(skipped) not in reachable


def test_reached_honors_noreach_with_an_empty_nosave_list():
    class Filter:
        def __bool__(self):
            return False

        def __contains__(self, name):
            return name == "temporary"

    class State(Object):
        noreach = Filter()

    state = State()
    state.saved = object()
    state.temporary = object()
    reachable = {}
    rollback.reached(state, reachable, None)
    assert reachable[id(state.saved)] is state.saved
    assert id(state.temporary) not in reachable


def test_reached_keeps_empty_filter_fields_and_waits_for_repeated_none():
    state = Object()
    state.values = [None, None, state]
    reachable = {}
    visits = []
    rollback.reached(state, reachable, lambda: visits.append(True))

    assert list(reachable) == [id(state), id(state.values), id(None)]
    assert reachable[id(None)] is None
    assert len(visits) == 5


def test_reached_preserves_dfs_order_for_nested_containers_and_filters():
    class CustomContainer(dict):
        nosave = ("skipped",)

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.kept = "field-kept"
            self.skipped = "field-skipped"

        def __iter__(self):
            yield "iter-0"
            yield "iter-1"

    box = CustomContainer({"k0": ["v0", None]})
    outer = {"a": [1, (2, box), "tail"], "b": {"nested": [3, 4]}}
    reachable = {}
    visits = []
    rollback.reached(outer, reachable, lambda: visits.append(1))

    keys = list(reachable)
    assert id("field-skipped") not in reachable
    # Dict keys come before dict values in DFS order; custom container visits fields before __iter__ before values.
    assert keys.index(id("a")) < keys.index(id("b")) < keys.index(id("tail"))
    assert keys.index(id("field-kept")) < keys.index(id("iter-0")) < keys.index(id("iter-1")) < keys.index(id("v0"))
    assert reachable[id(box)] is box
    assert len(visits) >= len(keys)


def test_purge_unreachable_fast_matches_legacy_reachability(mocker):
    class CustomContainer(dict):
        nosave = ("skipped",)

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.kept = Object()
            self.skipped = Object()

        def __iter__(self):
            yield self.kept

    class Skip(rollback.NoRollback):
        def __init__(self):
            self.hidden = Object()

    class Filter:
        def __bool__(self):
            return False

        def __contains__(self, name):
            return name == "temporary"

    class Filtered(Object):
        noreach = Filter()

    filtered = Filtered()
    filtered.saved = Object()
    filtered.temporary = Object()
    box = CustomContainer({"k": [1, 2, {"nested": Object()}]})
    skip = Skip()
    dead = Object()

    log = rollback.RollbackLog()
    log.log = []
    roots = {"box": box, "filtered": filtered, "skip": skip, "scalar": "text", "none": None}

    mocker.patch.object(rollback.renpy.game, "contexts", [])
    log.purge_unreachable(roots, wait=None)

    legacy = {}
    rollback.NOROLLBACK_TYPES = (
        type(rollback),
        type(rollback.renpy.python.StoreModule) if False else rollback.SlottedNoRollback,
        rollback.SlottedNoRollback,
        type,
    )
    rollback._reach_fast([dead], set())  # exercise direct call without recursion
    for v in roots.values():
        rollback.reached(v, legacy, lambda: None)

    assert id(filtered.saved) in legacy
    assert id(filtered.temporary) not in legacy
    assert id(skip.hidden) not in legacy
    assert id(box.kept) in legacy
    assert id(box.skipped) not in legacy

    fast_ids = set()
    rollback._reach_fast(roots.values(), fast_ids)
    non_scalars = {k for k, v in legacy.items() if type(v) not in rollback._REACH_SCALARS}
    assert fast_ids == non_scalars
