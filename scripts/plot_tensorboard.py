"""Export scalar TensorBoard events from an HPC audit ZIP and plot full runs.

Supports the TFRecord/Protobuf simple_value encoding used by Lightning in
these runs, not tensor-valued summaries. Incomplete trailing records from
an active writer are ignored and reported. The archive CRC is checked first.
"""
import argparse
import csv
import math
import struct
import warnings
import zipfile
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def varint(data, pos):
    value = 0
    for shift in range(0, 70, 7):
        byte = data[pos]
        pos += 1
        value |= (byte & 127) << shift
        if byte < 128:
            return value, pos
    raise ValueError('Invalid varint')


def fields(data):
    pos = 0
    while pos < len(data):
        key, pos = varint(data, pos)
        number, wire = key >> 3, key & 7
        if wire == 0:
            value, pos = varint(data, pos)
        else:
            if wire == 2:
                length, pos = varint(data, pos)
            elif wire in (1, 5):
                length = 8 if wire == 1 else 4
            else:
                raise ValueError(f'Unsupported wire type: {wire}')
            value = data[pos:pos+length]
            if len(value) != length:
                raise ValueError('Truncated protobuf field')
            pos += length
        yield number, value


def scalars(data):
    pos = 0
    while pos + 16 <= len(data):
        size = struct.unpack_from('<Q', data, pos)[0]
        end = pos + 16 + size
        if end > len(data):
            break
        event = dict(fields(data[pos+12:end-4]))
        pos = end
        if 5 not in event:
            continue
        step = event.get(2, 0)
        wall_time = struct.unpack('<d', event[1])[0]
        for number, payload in fields(event[5]):
            if number != 1:
                continue
            summary = dict(fields(payload))
            if 1 in summary and 2 in summary:
                yield step, wall_time, summary[1].decode(), struct.unpack('<f', summary[2])[0]
    if pos != len(data):
        warnings.warn(f'Ignored {len(data)-pos} trailing bytes')


def plots(group, out, run):
    def line(ax, tag, label, factor=1, **kw):
        points = sorted(group.get(tag, []))
        points = [(s, v*factor) for s, v in points if math.isfinite(v)]
        if points:
            ax.plot(*zip(*points), label=label, linewidth=1.2, **kw)
        else:
            ax.text(.5, .5, f'{label}: unavailable', transform=ax.transAxes, ha='center')

    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.8), layout='constrained')
    a, b, c, d = axes.flat
    line(a, 'perf/accumulated_loss', 'Accumulated loss', color='#2563a6')
    line(a, 'train_loss', 'NeMo train_loss', color='#94a3b8', alpha=.55)
    a.set(yscale='log', title='Training loss (log scale)'); a.legend()
    line(b, 'dev_clean_val_wer', 'dev-clean', 100, color='#2563a6')
    line(b, 'dev_other_val_wer', 'dev-other', 100, color='#d97706')
    b.set(title='Validation WER', ylabel='WER (%)'); b.legend()
    line(c, 'perf/lr', 'Learning rate', color='#7560ae')
    c.set(title='Learning rate', ylabel='LR')
    line(d, 'perf/max_allocated_gib', 'Peak allocated', color='#16856a')
    d.set(title='Peak GPU allocated (max across ranks)', ylabel='GiB')
    for ax in axes.flat:
        ax.set_xlabel('TensorBoard global step'); ax.grid(alpha=.18)
    fig.suptitle(f'EXP-003 | {run} | training snapshot', fontsize=15, fontweight='bold')
    fig.savefig(out / 'training.png', dpi=160); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout='constrained')
    line(axes[0], 'perf/step_seconds', 'Step duration', color='#2563a6')
    line(axes[1], 'perf/samples_per_sec', 'Throughput', color='#16856a')
    axes[0].set(title='Logged step duration', ylabel='Seconds')
    axes[1].set(title='Logged throughput', ylabel='Samples / second')
    for ax in axes:
        ax.set_xlabel('TensorBoard global step'); ax.grid(alpha=.18)
    fig.suptitle(f'EXP-003 | {run} | performance snapshot', fontsize=15, fontweight='bold')
    fig.savefig(out / 'performance.png', dpi=160); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    runs = defaultdict(list)
    with zipfile.ZipFile(args.archive) as z:
        bad = z.testzip()
        if bad:
            raise ValueError(f'Corrupt archive member: {bad}')
        for name in sorted(z.namelist()):
            path = Path(name)
            if path.name.startswith('events.out.tfevents') and 'full' in path.parts:
                gpu, run = path.parts[-3:-1]
                runs[(gpu, run)].extend(scalars(z.read(name)))
    if not runs:
        raise ValueError('No full-run TensorBoard event files found')
    for (gpu, run), rows in runs.items():
        out = args.output / gpu / run
        out.mkdir(parents=True, exist_ok=True)
        # Keep distinct runs and raw steps; do not silently merge restarts.
        rows.sort(key=lambda r: (r[0], r[1], r[2]))
        with (out / 'scalars.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['step', 'wall_time', 'tag', 'value']); writer.writerows(rows)
        group = defaultdict(list)
        for step, _, tag, value in rows:
            group[tag].append((step, value))
        plots(group, out, f'{gpu.upper()} / {run}')
        print(f'{gpu}/{run}: {len(rows)} scalars, {len(group)} tags')


if __name__ == '__main__':
    main()
