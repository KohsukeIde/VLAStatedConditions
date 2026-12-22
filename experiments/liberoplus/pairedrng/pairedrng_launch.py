"""Resolve a subset cell onto the existing LeRobot/OFT entry point without shell interpolation."""
import json
import os
from pathlib import Path
import shlex
import subprocess

from make_pairedrng_worklist import HERE, MODELS, SUITES, SEEDS, CONDITIONS, policies, read_ids


def launch(environ):
    env = dict(environ)
    model, suite, condition = (env[k] for k in ('MODEL', 'SUITE', 'CONDITION'))
    seed, start, count = (int(env[k]) for k in ('SEED', 'START', 'COUNT'))
    if model not in MODELS or suite not in SUITES or condition not in CONDITIONS or seed not in SEEDS:
        raise ValueError('unknown model/suite/condition or seed (must be 101, 202, 303)')
    if not (0 <= start < 100 and count > 0 and start + count <= 100):
        raise ValueError('START/COUNT must select a nonempty slice within the 100 ids')
    root = Path(env['WORK_ROOT']).resolve()
    ids = read_ids(env.get('PAIREDRNG_IDS_DIR', root / 'results'), suite)[start:start+count]
    tag = f'sel100_{start}_{start+count-1}'
    out = root / f'results/eval/pairedrng/{suite}/{model}_seed{seed}/{condition}/chunk_{tag}'
    if (out / 'eval_info.json').is_file():
        print(f'PAIREDRNG_SKIP {out}/eval_info.json')
        return 0
    # Do not inherit matrix overrides that would silently alter shipped configurations.
    env.update(HORIZON='', EXTRA_ARGS='', EXTRA_OFT_ARGS='', RENAME_MAP_JSON='', BACKBONE='',
               FORCE='0', EPISODES='1', TRIALS='1', FIRST=str(ids[0]), LAST=str(ids[-1]),
               IDS_JSON=json.dumps(ids), LEROBOT_INSTANCE_SEED=str(seed),
               OUT_ROOT='pairedrng', OUT_SUFFIX=f'_seed{seed}', CHUNK_TAG=tag,
               ENV_TYPE='libero_plus')
    oft = model in ('oft', 'oftplus_sii')
    venv = root / ('venvOFT' if oft else 'venvLP')
    env['PATH'] = str(venv / 'bin') + os.pathsep + env.get('PATH', '')
    if oft:
        ckpt = 'openvla_oft_plus' if model == 'oftplus_sii' else f'openvla_oft_libero_{suite.removeprefix("libero_")}'
        env.update(LABEL=model, CKPT=str(root / 'ckpts' / ckpt),
                   PAIREDRNG_OFT_OUT=str(out), PAIREDRNG_OFT_SEED=str(seed))
        route = HERE.parent / 'oft/run_oft_plus.sh'
    else:
        cfg = policies()[model]
        env.update(POLICY=model, POLICY_PATH=cfg['checkpoint'], BACKBONE=cfg['backbone'],
                   RENAME_MAP_JSON=cfg['rename_map'])
        route = HERE.parent / 'eval/run_eval.sh'
    if env.get('DRY_RUN') == '1':
        changed = {k: v for k, v in env.items() if environ.get(k) != v}
        print(' '.join(f'{k}={shlex.quote(v)}' for k, v in changed.items()) + ' bash ' + shlex.quote(str(route)))
        return 0
    interpreter = venv / 'bin' / ('python' if oft else 'python3')
    if not interpreter.is_file():
        raise ValueError(f'missing evaluator interpreter: {interpreter}')
    subprocess.run(['bash', str(route)], env=env, cwd=root, check=True)
    if not (out / 'eval_info.json').is_file():
        raise ValueError(f'evaluator exited without final output: {out}/eval_info.json')
    return 0


if __name__ == '__main__':
    raise SystemExit(launch(os.environ))
