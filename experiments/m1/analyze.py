"""Summarize completed M1 blocks with paired wall-time and CPU-cost differences."""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import median


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='', encoding='utf8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def latest_block_rows(history):
    newest = {r['block_id']: r['session'] for r in history}
    return [r for r in history if newest[r['block_id']] == r['session']]


def p95(values):
    # Nearest rank, conservative for small pilot samples.
    return sorted(values)[math.ceil(len(values)*0.95)-1] if values else None


def summarize(records):
    blocks = defaultdict(dict)
    noise = defaultdict(list)
    controls = defaultdict(list)
    by_level = defaultdict(list)
    for row in records:
        if row['phase'] != 'measure':
            continue
        name, k = row['scenario'], row['cores']
        by_level[name, k].append(row)
        if row['status'] == 'ok':
            blocks[name, row['block_id']][k] = row
            if name.startswith('noop_'):
                controls[name.split('_')[-1]].append(row['total_s'])
    for row in records:
        if row['phase'] == 'noise' and row['status'] == 'ok':
            base = blocks[row['scenario'], row['block_id']].get(row['cores'])
            if base and base['output_sha256'] == row['output_sha256']:
                noise[row['scenario']].append(abs(base['total_s']-row['total_s']))
    levels = []
    for (name, k), rows in sorted(by_level.items()):
        ok = [r for r in rows if r['status'] == 'ok']
        entry = dict(scenario=name, cores=k, n=len(rows), ok=len(ok),
                     failure_rate=1-len(ok)/len(rows))
        for field in ('wall_s', 'cpu_s', 'total_s', 'setup_s', 'affinity_s',
                      'peak_tree_rss_sample_bytes', 'cgroup_peak_bytes'):
            vals = [r[field] for r in ok if r.get(field) is not None]
            entry['median_'+field] = median(vals) if vals else None
        levels.append(entry)
    pairs = []
    for (name, block), levels_in_block in sorted(blocks.items()):
        if set(levels_in_block) != {1, 2, 4}:
            continue
        if len({v['output_sha256'] for v in levels_in_block.values()}) != 1:
            raise ValueError(f'{block}: outputs differ across CPU counts')
        for a, b in [(1, 2), (2, 4)]:
            x, y = levels_in_block[a], levels_in_block[b]
            pairs.append(dict(scenario=name, block_id=block, change=f'{a}->{b}',
                              wall_saved_s=x['wall_s']-y['wall_s'],
                              total_saved_s=x['total_s']-y['total_s'],
                              extra_cpu_s=y['cpu_s']-x['cpu_s']))
    effects = []
    for name, change in sorted({(r['scenario'], r['change']) for r in pairs}):
        group = [r for r in pairs if (r['scenario'], r['change']) == (name, change)]
        saved = median(r['total_saved_s'] for r in group)
        baseline = controls[name.split('_')[-1]]
        band, overhead = p95(noise[name]), p95(baseline)
        assessable = len(group) == 5 and len(noise[name]) == 5 and len(baseline) == 15
        effects.append(dict(scenario=name, change=change, n_pairs=len(group),
                            median_wall_saved_s=median(r['wall_saved_s'] for r in group),
                            median_total_saved_s=saved,
                            median_extra_cpu_s=median(r['extra_cpu_s'] for r in group),
                            positive_pairs=sum(r['total_saved_s'] > 0 for r in group),
                            noise_n=len(noise[name]), noise_p95_s=band,
                            noop_n=len(baseline), noop_p95_s=overhead,
                            above_noise_and_noop=(saved > max(band, overhead)
                                                  if assessable else None)))
    return levels, pairs, effects


def analyze(out):
    with (out/'schedule.csv').open(encoding='utf8') as stream:
        plan = list(csv.DictReader(stream))
    key = json.loads((out/'profile.json').read_text(encoding='utf8'))['profile_id']
    history = [json.loads(line) for line in (out/'runs.jsonl').read_text(encoding='utf8').splitlines()]
    if any(row['profile_id'] != key for row in history):
        raise ValueError('Mixed profiles')
    latest = {row['run_no']: row for row in latest_block_rows(history)}
    results = [latest.get(row['run_no'], dict(row, status='missing')) for row in plan]
    write_csv(out/'results.csv', results)
    levels, pairs, effects = summarize(list(latest.values()))
    write_csv(out/'levels.csv', levels)
    write_csv(out/'paired.csv', pairs)
    write_csv(out/'effects.csv', effects)
    passed = sum(r['status'] == 'ok' for r in results)
    failures = sum(r['status'] != 'ok' for r in history)
    print(f'{passed}/{len(plan)} scheduled trials passed in latest blocks. '
          f'Failed attempts across sessions: {failures}. Results: {out}')
    for row in effects:
        if row['change'] == '1->2' and row['scenario'].startswith(('test_', 'build_', 'syntax_')):
            print(f"{row['scenario']} 1->2 paired median {row['median_total_saved_s']:+.5f}s "
                  f"({row['n_pairs']} pairs), above noise and overhead: {row['above_noise_and_noop']}")
    if levels:
        plot(out, levels)
    return passed == len(plan)


def plot(out, levels):
    """Dependency-free SVG of observed medians. Each cell has its own y scale."""
    names = sorted({l['scenario'] for l in levels if l['scenario'].startswith(('test_', 'build_', 'syntax_'))})
    if not names:
        return
    height = 100 + 134*len(names)
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="920" height="{height}" viewBox="0 0 920 {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<g font-family="Arial,sans-serif" font-size="14" fill="#21344b">',
             '<text x="22" y="27" font-size="18">M1   /   Successful trials · medians by physical cores</text>',
             '<text x="22" y="51">Independent vertical scales from zero. See levels.csv for failures and sample counts.</text>',
             '<text x="245" y="80">Wall time (s)</text><text x="602" y="80">CPU time (core-s)</text>']
    for i, name in enumerate(names):
        y = 95 + i*134
        lines.append(f'<text x="22" y="{y+45}">{name}</text>')
        for col, metric in enumerate(('median_wall_s', 'median_cpu_s')):
            x = 230 + col*350
            data = {r['cores']: r[metric] for r in levels if r['scenario'] == name and r[metric] is not None}
            scale = max([1e-9, *data.values()])
            color = ('#126c83', '#aa5729')[col]
            lines.append(f'<path d="M{x-25} {y+88}h295" stroke="#bccad5"/>')
            for k, value in data.items():
                left, h = x + 78*(k-1), 65*value/scale
                lines.append(f'<rect x="{left-17}" y="{y+88-h}" width="34" height="{h}" fill="{color}"/>')
                lines.append(f'<text x="{left}" y="{y+82-h}" text-anchor="middle">{value:.4g}</text>')
                lines.append(f'<text x="{left}" y="{y+107}" text-anchor="middle">{k}</text>')
    (out/'response.svg').write_text('\n'.join(lines + ['</g></svg>']), encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    raise SystemExit(0 if analyze(parser.parse_args().output) else 1)
