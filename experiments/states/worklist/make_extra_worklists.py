#!/usr/bin/env python3
"""Worklists for the follow-up evaluations of the initial-state and adaptation studies.

Every item has the schema of experiments/states/worklist/pc_worklist.jsonl.gz and runs through the
same pinned runner (experiments/states/scratch/run_pin_cert.sh): episode e starts from initial state
e of the task, 20 initial states per item, the start seed is passed as in the state study. Items are
built from a template item of the original worklist with the same checkpoint kind and executed
horizon, so control mode, dtype and camera-key map are those of the original evaluations.

Sets (one JSONL file each in --out):

  refseed        VLA-JEPA (the reference) at its default horizon on every task's standard and five
                 translated conditions, start seeds 100, 200, 300 (spaced by more than the 20 initial
                 states, so no passed seed repeats seeds 0-2 or each other): a fresh draw of the
                 reference rollouts that select the conditions.
  heldout_ref    VLA-JEPA at its default horizon on five held-out translations per task (offsets
                 never used to select or report anything), start seeds 0, 1, 2.
  heldout_h10    the five compared models (pi0, pi0.5, SmolVLA, SmolVLA-LP, X-VLA) at h=10 on the
                 held-out translations, seeds 0, 1, 2.
  heldout_adapt  the base pi0.5 and 63 fine-tuned pi0.5 checkpoints of the adaptation study (seven
                 regimes x three tasks x three training seeds, random subset 11 for the random-subset
                 regimes) at h=5 on their task's held-out translations, seeds 0, 1, 2.
  base_pi05_h5   the base pi0.5 at h=5 on the tasks the adaptation study did not cover: standard
                 condition under seeds 0-9, translated conditions under seeds 0-2.
  base_h10_std   the base pi0.5 and SmolVLA at h=10, standard condition under seeds 3-9 (seeds 0-2
                 exist in the state study).
  base_smolvla_h5  the base SmolVLA at h=5 on every task: standard seeds 0-9, translated and
                 held-out conditions seeds 0-2.
  smolvla_scripted the SmolVLA checkpoints fine-tuned on the scripted demonstrations of tasks 0, 5, 8
                 (training seeds 1-3, same recipe as pi0.5) at h=5 (standard seeds 0-9, translated
                 and held-out seeds 0-2) and at h=10 (standard seeds 0-9, translated seeds 0-2).
  human_pi05, human_smolvla
                 pi0.5 and SmolVLA fine-tuned on each LIBERO-Object task's own human demonstrations
                 (experiments/adaptation/train/run_finetune_human.sh, training seeds 1-3, tasks 0-9),
                 evaluated like smolvla_scripted.

  python3 make_extra_worklists.py --template experiments/states/worklist/pc_worklist.jsonl.gz --out DIR
"""
import argparse
import copy
import gzip
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scratch'))
from pin_cert_common import command, digest, require, validate_item  # noqa: E402

STANDARD = ('0', '0')
MAIN = [('0.04', '0'), ('0.08', '0'), ('0.12', '0'), ('-0.08', '0'), ('0', '-0.08')]
HELDOUT = [('-0.04', '0'), ('0', '0.04'), ('0', '0.08'), ('0', '-0.04'), ('0.04', '0.04')]
TASKS = range(10)
ADAPT_TASKS = (0, 5, 8)
TRAIN_SEEDS = (1, 2, 3)
SMOLVLA_RENAME = {'observation.images.image': 'observation.images.camera1',
                  'observation.images.image2': 'observation.images.camera2'}


def templates(path):
    out = {}
    with gzip.open(path, 'rt') as fh:
        for line in fh:
            item = json.loads(line)
            ft = item['policy_path'].startswith('outputs/train/pi05_vla_curated')
            key = ('pi05_ft' if ft else item['policy_path'], item['nact'])
            out.setdefault(key, item)
    return out


def fs_name(policy_path):
    return policy_path.replace('/', '_')


def make(template, stem, part, policy_path, label, nact, task, cell, seed):
    """One campaign per task, as in the original worklist: the runner's result rows are keyed by
    (policy label, seed, dx, dy) within a campaign."""
    item = copy.deepcopy(template)
    dx, dy = cell
    name = fs_name(policy_path)
    campaign = '%s_t%d' % (stem, task)
    item.update(campaign=campaign, group='RB', part=part, policy_path=policy_path, policy_label=label,
                fs_name=name, nact=nact, task=task, dx=dx, dy=dy, seed=seed, n_episodes=20,
                output_dir='outputs/eval/%s/%s_s%d_%s_%s' % (campaign, name, seed, dx, dy),
                env={'RS_DX': dx, 'RS_DY': dy, 'RS_IDX': '10', 'RS_TASK': str(task)})
    if nact is not None:
        item['expected'] = dict(item['expected'], n_action_steps=nact)
    item.pop('id', None)
    item['argv'] = command(item)
    item['id'] = digest(item)[:24]
    validate_item(item)
    return item


def grid(template, campaign, part, policy_path, label, nact, tasks, cells_seeds):
    return [make(template, campaign, part, policy_path, label, nact, t, cell, seed)
            for t in tasks for cells, seeds in cells_seeds for cell in cells for seed in seeds]


def smolvla_template(tpl, nact):
    t = copy.deepcopy(tpl[('smolvla_official_ckpt', 10)])
    require(t['expected']['rename_map'] == SMOLVLA_RENAME, 'SmolVLA template lost its camera-key map')
    t['expected'] = dict(t['expected'], n_action_steps=nact)
    return t


def ft_items(campaign_stem, part, template_for, paths_by_task, label_prefix):
    """h=5: standard seeds 0-9, translated and held-out seeds 0-2; h=10: standard 0-9, translated 0-2."""
    items = []
    for nact, cells_seeds in ((5, [([STANDARD], range(10)), (MAIN + HELDOUT, range(3))]),
                              (10, [([STANDARD], range(10)), (MAIN, range(3))])):
        for task, paths in paths_by_task.items():
            for path in paths:
                items += grid(template_for(nact), '%s_h%d' % (campaign_stem, nact), part,
                              path, path if label_prefix is None else label_prefix, nact, [task], cells_seeds)
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--template', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    tpl = templates(args.template)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    vj = tpl[('vlajepa_official_ckpt', None)]
    h10 = {'pi0': ('pi0_official_ckpt', 10), 'pi0.5': ('pi05_libero_ckpt', 10),
           'SmolVLA': ('smolvla_official_ckpt', 10), 'SmolVLA-LP': ('smolvlap_official_ckpt', 10),
           'X-VLA': ('ckpts/xvla', 10)}
    pi05_h5 = tpl[('pi05_libero_ckpt', 5)]
    ft5, ft10 = tpl[('pi05_ft', 5)], tpl[('pi05_ft', 10)]

    sets = {}
    sets['refseed'] = grid(vj, 'pin_rb_refseed', 'ref_fresh_seed', 'vlajepa_official_ckpt', 'vjepa',
                           None, TASKS, [([STANDARD] + MAIN, (100, 200, 300))])
    sets['heldout_ref'] = grid(vj, 'pin_rb_heldout_ref', 'heldout_ref', 'vlajepa_official_ckpt', 'vjepa',
                               None, TASKS, [(HELDOUT, range(3))])
    sets['heldout_h10'] = []
    for name, key in h10.items():
        t = tpl[key]
        sets['heldout_h10'] += grid(t, 'pin_rb_heldout_h10', 'heldout_h10', t['policy_path'],
                                    t['policy_label'], 10, TASKS, [(HELDOUT, range(3))])

    # The 63 fine-tuned checkpoints of the adaptation study, each on its own task.
    with gzip.open(args.template, 'rt') as fh:
        adapt = sorted({(json.loads(l)['task'], json.loads(l)['policy_path']) for l in fh
                        if json.loads(l)['part'].startswith('adaptation')
                        and json.loads(l)['policy_path'].startswith('outputs/train/')
                        and 'n50s12' not in json.loads(l)['policy_path']
                        and 'n50s13' not in json.loads(l)['policy_path']})
    # Seven regimes x three tasks x three training seeds; the random-subset regimes keep subset 11.
    require(len(adapt) == 63, 'expected 63 fine-tuned checkpoints, found %d' % len(adapt))
    sets['heldout_adapt'] = []
    for task in ADAPT_TASKS:
        sets['heldout_adapt'] += grid(pi05_h5, 'pin_rb_heldout_adapt', 'heldout_adapt',
                                      'pi05_libero_ckpt', 'pi05_libero_ckpt', 5, [task], [(HELDOUT, range(3))])
    for task, path in adapt:
        sets['heldout_adapt'] += grid(ft5, 'pin_rb_heldout_adapt', 'heldout_adapt', path, path, 5,
                                      [task], [(HELDOUT, range(3))])

    other = [t for t in TASKS if t not in ADAPT_TASKS]
    sets['base_pi05_h5'] = grid(pi05_h5, 'pin_rb_base_pi05_h5', 'base_pi05_h5', 'pi05_libero_ckpt',
                                'pi05_libero_ckpt', 5, other, [([STANDARD], range(10)), (MAIN, range(3))])
    sets['base_pi05_h5'] += grid(pi05_h5, 'pin_rb_base_pi05_h5', 'base_pi05_h5', 'pi05_libero_ckpt',
                                 'pi05_libero_ckpt', 5, other, [(HELDOUT, range(3))])
    sets['base_h10_std'] = []
    for name in ('pi0.5', 'SmolVLA'):
        t = tpl[h10[name]]
        sets['base_h10_std'] += grid(t, 'pin_rb_base_h10_std', 'base_h10_std', t['policy_path'],
                                     t['policy_label'], 10, TASKS, [([STANDARD], range(3, 10))])
    sets['base_smolvla_h5'] = grid(smolvla_template(tpl, 5), 'pin_rb_base_smolvla_h5', 'base_smolvla_h5',
                                   'smolvla_official_ckpt', 'smolvla_official_ckpt', 5, TASKS,
                                   [([STANDARD], range(10)), (MAIN + HELDOUT, range(3))])

    smol_scripted = {t: ['outputs/train/smolvla_vla_curated_n200_task%d_ts%d/checkpoints/last/pretrained_model'
                         % (t, s) for s in TRAIN_SEEDS] for t in ADAPT_TASKS}
    sets['smolvla_scripted'] = ft_items('pin_rb_smolft', 'smolvla_scripted',
                                        lambda n: smolvla_template(tpl, n), smol_scripted, None)
    human = lambda model: {t: ['outputs/train/%s_vla_human_task%d_ts%d/checkpoints/last/pretrained_model'
                               % (model, t, s) for s in TRAIN_SEEDS] for t in TASKS}
    sets['human_pi05'] = ft_items('pin_rb_humpi05', 'human_pi05', lambda n: ft5 if n == 5 else ft10,
                                  human('pi05'), None)
    sets['human_smolvla'] = ft_items('pin_rb_humsmol', 'human_smolvla', lambda n: smolvla_template(tpl, n),
                                     human('smolvla'), None)

    ids = set()
    for name, items in sets.items():
        for it in items:
            require(it['id'] not in ids, 'duplicate work-item id in ' + name)
            ids.add(it['id'])
        dirs = [it['output_dir'] for it in items]
        require(len(dirs) == len(set(dirs)), 'duplicate output directory in ' + name)
        with (out / ('%s.jsonl' % name)).open('w') as fh:
            for it in items:
                fh.write(json.dumps(it, sort_keys=True) + '\n')
        print('%-18s %5d items  %6d episodes' % (name, len(items), 20 * len(items)))


if __name__ == '__main__':
    main()
