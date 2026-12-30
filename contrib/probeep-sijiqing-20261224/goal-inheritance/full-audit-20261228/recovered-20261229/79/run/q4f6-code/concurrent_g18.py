"""f6ade2cf subset of the sealed replay. Same prompts, checks, workers and timers."""
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
import urllib.request

BASE = Path(__file__).resolve().parent.parent / 'gain15b-code'
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(1, str(BASE))
import measure_client as m

if Path(m.__file__).resolve() != BASE / 'measure_client.py':
    raise RuntimeError('expected the sealed gain15b client')


def preflight(env):
    """Reject stale arm and output paths before the first HTTP call or file creation."""
    arm = env['Q4_ARM']
    if (arm not in ('A', 'D') or env['Q4_PROBEEP'] != str(int(arm == 'D'))
            or env['SGLANG_EPLB_MANUAL_ONCE'] != '1'):
        raise ValueError('expected q4f6 A:0 or D:1 with manual-once EPLB')
    run = 'q4f6' + arm.lower()
    data = BASE.parent / (run + '-data')
    log = BASE.parent / (run + '-prefill') / 'run.log'
    layout = BASE.parent / 'q4f6a-data/layout.npz'
    expected = dict(Q4CLOCK_ARM_FILE=data/'arm', Q4_CLIENT_DETAIL=data/'client.jsonl',
                    Q4_LAYOUT_FILE=layout)
    if arm == 'D':
        expected['Q4_PRICES'] = data/'prices.json'
        for path, var in ((layout, 'Q4_LAYOUT_SHA256'), (expected['Q4_PRICES'], 'Q4_PRICES_SHA256')):
            if path.resolve() != path or hashlib.sha256(path.read_bytes()).hexdigest() != env[var]:
                raise ValueError('wrong q4f6 pin: ' + var)
    elif (any(env.get(k) for k in ('Q4_PRICES', 'Q4_PRICES_SHA256', 'Q4_LAYOUT_SHA256'))
          or os.path.lexists(layout)):
        raise ValueError('fresh A requires no existing layout or D prices')
    for key, path in expected.items():
        if env[key] != str(path) or path.resolve() != path:
            raise ValueError('wrong q4f6 path: ' + key)
    if not data.is_dir() or log.resolve() != log:
        raise ValueError('wrong q4f6 data or server log')
    from gate import identity, runtime
    text = log.read_text()
    identity(text, arm)
    runtime(text)


def request(path, method='GET'):
    url = 'http://127.0.0.1:25586/' + path
    with urllib.request.urlopen(urllib.request.Request(url, method=method), timeout=120) as resp:
        raw = resp.read()
    print("EPLB", path, resp.status, raw.decode()[:1200], file=sys.stderr, flush=True)
    return json.loads(raw) if path in ('eplb_once_status', 'rebalance_experts_once') else None


def status(state, count):
    reply = request('eplb_once_status')
    assert reply['success'] and reply['results']
    for item in reply['results']:
        s = item['status']
        assert item['success'] and s['manual_once'] and s['state'] == state
        assert s['completed_rebalances'] == count and s['recording'] == (count == 0)


def prepare():
    status('collecting', 0)
    request('start_expert_distribution_record', 'POST')
    with Path(os.environ['Q4CLOCK_ARM_FILE']).open('x') as arm:
        arm.write('ffn_guard\n')


def window_tokens(text, *, closed=False):
    """Read every TP0 batch, including optional iteration IDs in f6ade2cf."""
    marker = 'POST /start_expert_distribution_record '
    if text.count(marker) != 1:
        raise ValueError('need one recorder reset in the current server log')
    window, rebalance, _ = text.partition(marker)[2].partition('[EPLBManager] rebalance start')
    if bool(rebalance) != closed:
        raise ValueError('unexpected rebalance state')
    batches = re.findall(r'TP0 EP0\] Prefill batch(?: \[\d+\])?, #new-seq: (\d+), '
                         r'#new-token: (\d+), #cached-token: (\d+),', window)
    if (len(batches) != window.count('TP0 EP0] Prefill batch')
            or any(seq != '1' or cached != '0' for seq, _, cached in batches)):
        raise ValueError('unexpected batch in EPLB recorder window')
    return [int(tokens) for _, tokens, _ in batches]


def freeze():
    # This hook runs only after both original checks reached SSE [DONE].
    from gate import guards
    arm = Path(os.environ['Q4CLOCK_ARM_FILE'])
    assert not arm.is_symlink() and arm.read_text() == 'ffn_guard\n'
    arm.unlink()
    guards(arm.parent, os.environ['Q4_ARM'])
    for _ in range(30):
        with urllib.request.urlopen('http://127.0.0.1:25586/v1/loads', timeout=6) as f:
            loads = json.load(f)['loads']
        if loads and all(not a[k] for a in loads for k in
                         ('num_running_reqs', 'num_waiting_reqs', 'num_active_tokens')):
            break
        time.sleep(1)
    else:
        raise RuntimeError('P did not drain')
    # Match the observed A recorder window: both checks plus two gateway
    # health forwards. Wait outside the measured pools.
    log = BASE.parent / ("q4f6"+os.environ["Q4_ARM"].lower()+"-prefill") / 'run.log'
    for _ in range(170):
        tokens = window_tokens(log.read_text())
        if tokens.count(1) >= 2:
            break
        time.sleep(1)
    assert tokens == [14373, 23536, 1, 1], tokens
    time.sleep(3)
    assert request('rebalance_experts_once', 'POST')['success']
    status('completed', 1)
    assert window_tokens(log.read_text(), closed=True) == tokens
    from gate import check
    proof = check(log.read_text(), os.environ["Q4_ARM"], Path(os.environ["Q4_LAYOUT_FILE"]),
                  os.environ.get("Q4_LAYOUT_SHA256", ""), os.environ.get("Q4_PRICES_SHA256", ""))
    if os.environ["Q4_ARM"] == "D":
        from q4calibrate import base_values, verify
        input_path = Path(os.environ["Q4_PRICES"])
        raw = input_path.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == proof["price_sha256"]
        base = base_values(json.loads(raw), proof["file_sha256"])
        verify(input_path.with_name("calibration.json"), proof["calibration_sha256"],
               proof["price_sha256"], base)
    print("G18_CHECKED", json.dumps(proof, sort_keys=True), file=sys.stderr, flush=True)


def subset(src, mode):
    # The sealed client's guard runs before the first checks and again after
    # 224 requests. Only the expected algorithm differs in this image.
    original = '(24,"dynamic","deepseek_temporal",330)'
    assert src.count(original) == 1 and mode in ('plan', 'full')
    src = src.replace(original, '(24,"dynamic","deepseek_vec",330)')
    serial = 'for start in range(31000, 31360, 60):\n    block(start, 60, 1)\n'
    assert src.count(serial) == src.count('print("COMPLETE",mode,875,flush=True)') == 1
    src = src.replace(serial, '_freeze()\n' if mode == 'full' else '')
    src = src.replace('print("COMPLETE",mode,875,flush=True)', 'print("COMPLETE",mode,515,flush=True)')
    if mode == 'full':
        marker = 'guard()\nassert one(make(1999))[1]'
        assert src.count(marker) == 2
        src = src.replace(marker, 'guard()\n_prepare()\nassert one(make(1999))[1]', 1)
    return src


def main():
    replay = BASE / 'replay.py'
    mode = sys.argv[1]
    assert __debug__ and mode in ('full', 'plan') and sys.argv[2:] == ['--replay', str(replay)]
    cfg = m.configuration(mode, os.environ)
    if mode == 'full':
        assert cfg['detail'] and cfg['clock'] and cfg['read_timeout_s'] == 1200
        preflight(os.environ)
    source = subset(m.instrument(replay, cfg), mode)
    print('G18_CLIENT', json.dumps(cfg), hashlib.sha256(source.encode()).hexdigest(), file=sys.stderr)
    with m.session(cfg, os.environ) as sink:
        exec(compile(source, str(replay), 'exec'),
             dict(__name__='__main__', __file__=str(replay), _sink=sink, _prepare=prepare,
                  _freeze=freeze, _read_timeout=cfg['read_timeout_s']))
        if mode == 'full':
            assert sink.count == 515
            status('completed', 1)


if __name__ == '__main__':
    main()
