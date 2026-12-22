#!/usr/bin/env python3
"""Execute an explicit replay chunk; keep process exits separate from episode evidence."""
import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
BASE_ENV = dict(TORCHDYNAMO_DISABLE='1', TORCHINDUCTOR_DISABLE='1', MUJOCO_GL='egl',
                PYTHONUNBUFFERED='1', ROBOSUITE_LOG_FILE='/dev/null')


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp-' + str(os.getpid()))
    with temp.open('w') as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(str(temp), str(path))


def load_chunk(path):
    items = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not items or len({item['id'] for item in items}) != len(items):
        raise ValueError('empty chunk or duplicate work-item id')
    for item in items:
        if type(item.get('_pc_gpu')) is not int or item['_pc_gpu'] < 0:
            raise ValueError('each chunk item needs one non-negative GPU index')
    return items


def clean_item(item):
    return {key: value for key, value in item.items() if not key.startswith('_pc_')}


def output_path(root, item):
    path = Path(item['output_dir'])
    return path if path.is_absolute() else Path(root) / path


def checked(root, item):
    from pin_cert_validate import validate_eval
    try:
        return validate_eval(Path(root), item, require_exit=True)
    except (OSError, ValueError, KeyError, TypeError, AssertionError):
        return None


def has_cap(result):
    return any(record['steps'] == 280 and record['success'] is False
               for record in result['records'])


def extension(item, episodes):
    result = copy.deepcopy(item)
    result['id'] = item['id'] + '_states' + str(episodes)
    result['n_episodes'] = episodes
    result['output_dir'] = item['output_dir'].rstrip('/') + '_states' + str(episodes)
    args = []
    for arg in result['argv']:
        if arg.startswith('--eval.n_episodes='):
            arg = '--eval.n_episodes=' + str(episodes)
        elif arg.startswith('--output_dir='):
            arg = '--output_dir=' + result['output_dir']
        args.append(arg)
    result['argv'] = args
    return result


def shell_exit(returncode):
    return 128 - returncode if returncode < 0 else returncode


def run_process(command, root, env, log):
    started = time.time()
    with Path(log).open('w') as stream:
        proc = subprocess.Popen(command, cwd=str(root), env=env, stdin=subprocess.DEVNULL,
                                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        code = proc.wait()
    return dict(returncode=code, raw_exit=shell_exit(code), pid=proc.pid, started_at=started,
                finished_at=time.time(), command=command, host=socket.gethostname(), log=str(log))


def environment(root, item, gpu):
    """The evaluator environment: the caller's, the fixed route settings, the item's shift."""
    env = dict(os.environ)
    env.update(BASE_ENV)
    # An inherited shift would silently change every evaluation of the chunk.
    for key in list(env):
        if key.startswith('RS_'):
            del env[key]
    env.update({str(key): str(value) for key, value in item.get('env', {}).items()})
    if item.get('kind') != 'selftest':
        env.update(RS_DX=str(item['dx']), RS_DY=str(item['dy']),
                   RS_TASK=str(item['task']), RS_IDX='10')
    env['CUDA_VISIBLE_DEVICES'] = str(gpu)
    env['MUJOCO_EGL_DEVICE_ID'] = str(gpu)
    return env


def eval_command(root, item):
    item_file = output_path(root, item) / 'pinned_work_item.json'
    return [sys.executable, str(HERE / 'eval_pinned_cert.py'), '--work-item', str(item_file)]


def append_row(root, item, chunk, gpu, success):
    directory = Path(root) / ('results_' + item['campaign'])
    directory.mkdir(parents=True, exist_ok=True)
    prefix = 'policy=%s seed=%s dx=%s dy=%s ' % (item['policy_label'], item['seed'], item['dx'], item['dy'])
    # The lock handles a crash after acceptance but before the row was written.
    with (directory / '.pc_rows.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        expected = prefix + '| success=%.3f | exit=0' % success
        matches = [line for path in directory.glob('rows_*.txt')
                   for line in path.read_text().splitlines() if line.startswith(prefix)]
        if matches:
            if len(matches) != 1 or matches[0] != expected:
                raise ValueError('existing row disagrees with validated artifact or is duplicated: ' + prefix)
            return
        with (directory / ('rows_%s_gpu%d.txt' % (chunk, gpu))).open('a') as stream:
            stream.write(expected + '\n')
            stream.flush()
            os.fsync(stream.fileno())


def run_eval(root, item, chunk, gpu):
    directory = output_path(root, item)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.pc_eval.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        result = checked(root, item)
        if result is not None:
            return result
        item_file = directory / 'pinned_work_item.json'
        atomic_json(item_file, item)
        env = environment(root, item, gpu)
        for attempt in range(1, 4):
            attempt_id = str(time.time_ns()) + '-' + str(os.getpid())
            log = directory / ('pinned_eval.attempt-' + attempt_id + '.log')
            command = eval_command(root, item) + ['--attempt-id', attempt_id]
            process = run_process(command, root, env, log)
            process.update(attempt_id=attempt_id, work_item_id=item['id'], campaign=item['campaign'],
                           chunk=chunk, gpu=gpu, attempt_number=attempt)
            atomic_json(directory / ('pinned_process.attempt-' + attempt_id + '.json'), process)
            result = checked(root, item) if process['raw_exit'] == 0 else None
            accepted = result is not None and result['pointer']['attempt_id'] == attempt_id
            atomic_json(directory / 'pinned_status.json', dict(work_item_id=item['id'],
                campaign=item['campaign'], accepted=accepted, attempt_id=attempt_id,
                raw_exit=process['raw_exit'], returncode=process['returncode'],
                chunk=chunk, gpu=gpu, updated_at=time.time()))
            if accepted:
                return result
            print('EVAL_ABORT work_item=%s attempt=%s exit=%d returncode=%d gpu=%d log=%s' %
                  (item['id'], attempt_id, process['raw_exit'], process['returncode'], gpu, log), flush=True)
            if attempt < 3:
                time.sleep(10)
        return None


def execute_item(root, item, chunk, gpu):
    item = clean_item(item)
    if item.get('kind') == 'selftest':
        directory = Path(root) / 'outputs/eval/pin_cert_selftest'
        directory.mkdir(parents=True, exist_ok=True)
        result = run_process([sys.executable, str(HERE / 'pin_cert_selftest.py'),
                              '--output-dir', str(directory)], root, environment(root, item, gpu),
                             directory / ('selftest-%d.log' % time.time_ns()))
        atomic_json(directory / 'pinned_process.json', result)
        report = directory / 'pin_cert_selftest.json'
        passed = result['raw_exit'] == 0 and report.exists() and json.loads(report.read_text()).get('passed') is True
        print(('EVAL_DONE' if passed else 'EVAL_ABORT') + ' work_item=pin_cert_selftest exit=%d' % result['raw_exit'], flush=True)
        return passed
    base_item = item
    if item.get('smoke_require_cap'):
        selected = output_path(root, item) / 'smoke_item.final.json'
        if selected.exists():
            from pin_cert_validate import smoke_effective_item
            try:
                candidate = smoke_effective_item(root, item)
                evidence = checked(root, candidate)
                if evidence is not None and has_cap(evidence):
                    item = candidate
            except (ValueError, OSError, KeyError, TypeError):
                pass
    result = run_eval(root, item, chunk, gpu)
    if result is None:
        return False
    if base_item.get('smoke_require_cap') and not has_cap(result):
        for episodes in (4, 8, 16, 32, 50):
            if episodes <= item['n_episodes']:
                continue
            item = extension(base_item, episodes)
            print('SMOKE_EXTEND work_item=%s episodes=%d' % (base_item['id'], episodes), flush=True)
            result = run_eval(root, item, chunk, gpu)
            if result is None:
                return False
            if has_cap(result):
                break
        if not has_cap(result):
            print('EVAL_ABORT work_item=%s exit=0 reason=no_failure_at_280_in_50_states' % base_item['id'], flush=True)
            return False
    if base_item.get('smoke_require_cap'):
        atomic_json(output_path(root, base_item) / 'smoke_item.final.json', {'item': item})
    append_row(root, item, chunk, gpu, float(result['success']))
    directory = output_path(root, item)
    atomic_json(directory / 'pinned_status.json', dict(work_item_id=item['id'], campaign=item['campaign'],
        accepted=True, attempt_id=result['pointer']['attempt_id'], raw_exit=0, returncode=0,
        chunk=chunk, gpu=gpu, updated_at=time.time()))
    print('EVAL_DONE work_item=%s attempt=%s exit=0 success=%.3f gpu=%d' %
          (item['id'], result['pointer']['attempt_id'], result['success'], gpu), flush=True)
    return True


def describe_item(root, item, gpu):
    """One line per cell for --dry-run: the evaluator command and the shift it runs under."""
    item = clean_item(item)
    if item.get('kind') == 'selftest':
        return 'DRY_RUN selftest gpu=%d' % gpu
    done = checked(root, item) is not None
    env = environment(root, item, gpu)
    shift = ' '.join('%s=%s' % (key, env[key]) for key in ('RS_DX', 'RS_DY', 'RS_TASK', 'RS_IDX'))
    return 'DRY_RUN work_item=%s gpu=%d %s %s %s' % (
        item['id'], gpu, 'done' if done else 'pending', shift,
        ' '.join(shlex.quote(word) for word in eval_command(root, item) + ['--', *item['argv']]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'), help='evaluation working directory')
    parser.add_argument('--chunk', type=Path, required=True)
    parser.add_argument('--gpu', type=int, required=True, help='GPU index this worker uses')
    parser.add_argument('--validate-only', action='store_true')
    parser.add_argument('--dry-run', action='store_true', help='print each cell and its command, run nothing')
    args = parser.parse_args(argv)
    try:
        items = load_chunk(args.chunk)
        if args.validate_only:
            return 0
        if args.gpu < 0:
            raise ValueError('GPU index must be non-negative')
        failed = False
        for item in items:
            if item['_pc_gpu'] != args.gpu:
                continue
            if args.dry_run:
                print(describe_item(args.root.resolve(), item, args.gpu), flush=True)
                continue
            try:
                passed = execute_item(args.root.resolve(), item, args.chunk.stem, args.gpu)
            except Exception as exc:
                print('EVAL_ABORT work_item=%s exit=1 reason=%s' % (item['id'], str(exc)), flush=True)
                passed = False
            failed = failed or not passed
        print('WORKER_DONE gpu=%d status=%d' % (args.gpu, int(failed)), flush=True)
        return int(failed)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print('REFUSED: ' + str(exc), file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
