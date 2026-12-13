import gc

import renpy
from renpy.display.core import Interface


def test_gc_freeze_and_unfreeze_preserve_and_release():
    """Post-init permanent objects can be frozen out of gen-2 GC scans and unfrozen on reload/exit."""
    gc.unfreeze()
    try:
        before = gc.get_freeze_count()
        keep = {"marker": [1, 2, 3]}
        gc.collect(2)
        gc.freeze()
        assert gc.get_freeze_count() >= before + 2
        gc.unfreeze()
        assert gc.get_freeze_count() == 0
        assert keep["marker"] == [1, 2, 3]
    finally:
        gc.unfreeze()


def test_consider_gc_defers_gen2_until_expensive_or_double_threshold(mocker):
    """Gen-2 GC defers to gen-1 during active frames until tasks_expensive=True or 2x threshold."""
    iface = Interface()
    calls = []
    mocker.patch.object(renpy.config, "manage_gc", True)
    mocker.patch.object(renpy.config, "idle_gc_count", 100)
    mocker.patch.object(renpy.config, "gc_thresholds", (100, 10, 20))
    mocker.patch("gc.collect", side_effect=calls.append)

    iface.tasks_expensive = False
    mocker.patch("gc.get_count", return_value=(100, 10, 20))
    iface.consider_gc()
    assert calls == [1]

    mocker.patch("gc.get_count", return_value=(100, 10, 40))
    iface.consider_gc()
    assert calls == [1, 2]

    iface.tasks_expensive = True
    mocker.patch("gc.get_count", return_value=(100, 10, 20))
    iface.consider_gc()
    assert calls == [1, 2, 2]
