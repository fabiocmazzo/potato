import pytest

from potato.world import Kind as K, NONE, Type as T, World

# 0,1 agents; 2 key; 3 box; 4 chest; 5 garden; 6 kitchen
TYPES = (T.AGENT, T.AGENT, T.OBJECT, T.CONTAINER, T.CONTAINER, T.LOCATION, T.LOCATION)
A, B, KEY, BOX, CHEST, GARDEN, KITCHEN = range(7)


def world(key=GARDEN, box=GARDEN, chest=GARDEN, a=GARDEN, b=KITCHEN):
    return World(TYPES, [a, b, key, box, chest, NONE, NONE])


def test_carried_items_move_with_the_agent():
    w = world(key=BOX, box=A)
    assert w.location(KEY) == GARDEN and w.depth(KEY) == 3
    assert w.apply(K.MOVE, (A, KITCHEN))
    assert w.location(KEY) == KITCHEN
    assert w.answer(K.Q_CONTAINER, KEY) == BOX and w.answer(K.Q_HOLDER, KEY) == NONE


def test_dropped_item_stays_behind():
    w = world(key=A)
    assert w.apply(K.DROP, (A, KEY)) and w.apply(K.MOVE, (A, KITCHEN))
    assert w.location(KEY) == GARDEN


@pytest.mark.parametrize("w, kind, args", [
    (world(), K.MOVE, (A, GARDEN)),                        # already there
    (world(key=KITCHEN), K.TAKE, (A, KEY)),                # elsewhere
    (world(key=BOX), K.TAKE, (A, KEY)),                    # inside something
    (world(key=A), K.GIVE, (A, B, KEY)),                   # receiver elsewhere
    (world(key=B), K.GIVE, (A, B, KEY)),                   # not the holder
    (world(), K.DROP, (A, KEY)),                           # not held
    (world(key=A, box=KITCHEN), K.INSERT, (A, KEY, BOX)),  # container elsewhere
    (world(key=A, box=B), K.INSERT, (A, KEY, BOX)),        # container carried elsewhere
    (world(box=A, chest=BOX), K.INSERT, (A, BOX, CHEST)),  # would create a cycle
    (world(key=BOX), K.REMOVE, (A, KEY, CHEST)),           # in another container
    (world(key=BOX, box=KITCHEN), K.REMOVE, (A, KEY, BOX)),
])
def test_failed_attempt_changes_nothing(w, kind, args):
    before = list(w.parent)
    assert not w.apply(kind, args)
    assert w.parent == before


@pytest.mark.parametrize("w, kind, args, item, parent", [
    (world(), K.TAKE, (A, KEY), KEY, A),
    (world(key=A, b=GARDEN), K.GIVE, (A, B, KEY), KEY, B),
    (world(key=A), K.INSERT, (A, KEY, BOX), KEY, BOX),
    (world(key=A, box=B, b=GARDEN), K.INSERT, (A, KEY, BOX), KEY, BOX),
    (world(key=BOX, box=CHEST), K.REMOVE, (A, KEY, BOX), KEY, A),
])
def test_successful_effects(w, kind, args, item, parent):
    others = [p for i, p in enumerate(w.parent) if i != item]
    assert w.apply(kind, args)
    assert w.parent[item] == parent
    assert [p for i, p in enumerate(w.parent) if i != item] == others


def test_observe_changes_nothing():
    w = world(key=BOX)
    before = list(w.parent)
    assert w.apply(K.OBSERVE, (A, KEY)) and w.parent == before
