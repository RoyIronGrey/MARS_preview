"""Independent native-MARS functional control. Not a speed denominator for M8."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

from runtime8 import ROOT,gpu,nvml_report,digest
from report8 import save


def verify(folder):
    report = json.loads((folder/'validation.json').read_text(encoding='utf8'))
    path, = (folder/'driver').glob('*/events.jsonl')
    events = [json.loads(s) for s in path.read_text(encoding='utf8').splitlines() if s.strip()]
    counts = Counter(e['event'] for e in events)
    if not (report['functional_ok'] and events[0]['scheduling_policy']=='mars'
            and counts['mars_admit']==counts['request_done']==4 and counts['tool_end']>=4):
        raise RuntimeError(f'Invalid native run: {counts}')
    return dict(native_only=True,folder=str(folder),counts=dict(counts),events_id=digest(events))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model',type=Path,default=Path(gpu.MODEL))
    args = p.parse_args()
    session = nvml_report()
    parent = ROOT/'outputs/a100-workflow-smoke'
    before = set(parent.glob('*-mars-n4'))
    subprocess.run([sys.executable,str(ROOT/'experiments/scripts/run_a100_workflow_smoke.py'),
                    '--model',str(args.model),'--policy','mars','--requests','4','--run'],check=True)
    folder, = set(parent.glob('*-mars-n4'))-before
    result = verify(folder)
    result['uuid'] = session['session']['uuid']
    save(folder/'m8-native.json',result)
    print(result)


if __name__=='__main__':
    main()
