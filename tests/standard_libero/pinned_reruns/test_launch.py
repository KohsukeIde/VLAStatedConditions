"""The cell population and the cell-to-argument mapping that run_pinned.py uses."""
import json
import shlex

import pytest

import pinned_launch as sub
from pinned_common import full_cells, smoke_cells


def test_population_order():
    cells = full_cells()
    assert len(cells) == len(set(cells)) == 1360
    assert cells[:10] == [('xvla', 'libero_10', None, None, t) for t in range(10)]
    assert cells[10:20] == [('xvla', 'libero_10', 10, None, t) for t in range(10)]
    assert cells[480] == ('xvla', 'libero_10', 5, None, 0)
    assert cells[960] == ('xvla', 'libero_object', None, 0, 0)
    assert cells[1000] == ('molmoact2', 'libero_object', None, 0, 0)
    assert cells[1280] == ('molmoact2', 'libero_10', None, None, 0)
    assert cells[1320] == ('vlajepa', 'libero_10', None, None, 0)
    assert full_cells((4, 1)) == full_cells((1, 4))
    assert len(full_cells((3,))) == 320
    for blocks in ((), (1, 1), (0,), (6,)):
        with pytest.raises(ValueError):
            full_cells(blocks)


def test_assignments_match_route_and_clear_inherited_values():
    for c in smoke_cells():
        line = sub.manifest_line(c, True)
        v = dict(w.split('=', 1) for w in shlex.split(line))
        assert sub.cell_from_line(line) == c + (v['ARM'],)
        assert v['EVAL_SCRIPT'] == 'eval_pinned.py'
        assert v['FIRST'] == v['LAST'] == v['SEED'] == '0'
        assert v['EPISODES'] == ('4' if c == smoke_cells()[0] else '2')
        assert v['EXTRA_ARGS'] == v['PINNED_SELFTEST'] == v['LEROBOT_FORCE_ASYNC'] == ''
        if c[0] == 'molmoact2':
            assert json.loads(v['RENAME_MAP_JSON']) == {'observation.images.image2': 'observation.images.wrist_image'}
        if c[0].startswith('smolvla'):
            assert v['BACKBONE'] == 'smolvla'
    assert sub.assignments(smoke_cells()[0], True, True)['EPISODES'] == '8'
    production = sub.assignments(('xvla', 'libero_10', 10, None, 3))
    assert production['EPISODES'] == '50' and production['HORIZON'] == '10' and production['ARM'] == 'pinned'
    assert production['FIRST'] == production['LAST'] == '3' and production['POLICY_PATH'] == 'ckpts/xvla'
