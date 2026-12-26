"""Export scalar TensorBoard events from an HPC audit ZIP and plot full runs.

Supports the TFRecord/Protobuf simple_value encoding used by Lightning in
these runs, not tensor-valued summaries. Incomplete trailing records from
an active writer are ignored and reported. The archive CRC is checked first.
"""
import argparse
import csv
import json
import math
import struct
import warnings
import zipfile
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# Human-readable stage labels for the archived EXP-003 runs. Keep technical
# identifiers in directory names, scalar data, and training history.
RUN_STAGE_LABELS = {
    '4665073_r0': 'Before optimization (log every 5)',
    '4680012_r0': 'After optimization (log every 100)',
}


def stage_label(run):
    return RUN_STAGE_LABELS.get(run, run)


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


def window_performance(runs, out, title, target_steps=80000, global_batch_size=2048):
    """Use complete windows of 100 measured full-batch updates, not sampled logs.

    train_full.py records remaining_compute_hours as mean(recent) *
    (target_steps - step) / 3600. Invert this formula to recover the mean.
    Aggregate throughput is total samples / total measured step time.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout='constrained')
    for i, (run, rows) in enumerate(runs.items()):
        points = []
        for row in rows:
            if row['event'] != 'estimate' or row['measured'] != 100:
                continue
            step = row['step']
            if step >= target_steps:
                continue
            mean = row['remaining_compute_hours'] * 3600 / (target_steps - step)
            if math.isfinite(mean) and mean > 0:
                points.append((step, mean))
        if not points:
            continue
        x, y = zip(*points)
        throughput = [global_batch_size / value for value in y]
        style = '-' if i == 0 else '--'
        stage = stage_label(run)
        axes[0].plot(x, y, color='#2563a6', linestyle=style, linewidth=1.6,
                     label=f'{stage}: {y[-1]:.2f} s (last)')
        axes[1].plot(x, throughput, color='#16856a', linestyle=style, linewidth=1.6,
                     label=f'{stage}: {throughput[-1]:.2f} (last)')
        if i:
            resume = next((r['step'] for r in rows if r['event'] == 'restore'), None)
            logging = next((r.get('log_every_n_steps') for r in rows if r['event'] == 'runtime_config'), None)
            if resume is not None:
                transition = f'Resume at step {resume:,}'
                if logging is not None and run not in RUN_STAGE_LABELS:
                    transition += f'; log every {logging}'
                for ax in axes:
                    ax.axvline(resume, color='#64748b', alpha=.7, linestyle=':', linewidth=1,
                               label=transition)
    axes[0].set(title='Mean optimizer step duration', ylabel='Seconds')
    axes[1].set(title=f'Effective throughput ({global_batch_size} / mean duration)', ylabel='Samples / second')
    for ax, loc in zip(axes, ('upper right', 'lower right')):
        ax.set_xlabel('Optimizer step')
        ax.grid(alpha=.18)
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(fontsize=8, loc=loc)
        else:
            ax.text(.5, .5, 'Complete timing windows unavailable', transform=ax.transAxes, ha='center')
    fig.suptitle(f'{title} | rolling window: 100 full-batch updates', fontsize=14, fontweight='bold')
    fig.savefig(out / 'performance.png', dpi=160)
    plt.close(fig)


def plots(group, out, run, history=None, target_steps=80000, global_batch_size=2048):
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

    if history:
        window_performance(history, out, f'EXP-003 | {run} | performance', target_steps, global_batch_size)
        return

    # Older archives can lack the all-update timing estimates. Do not compare
    # these sampled TensorBoard values as overall training throughput.
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout='constrained')
    line(axes[0], 'perf/step_seconds', 'Step duration', color='#2563a6')
    line(axes[1], 'perf/samples_per_sec', 'Throughput', color='#16856a')
    axes[0].set(title='Logged step duration', ylabel='Seconds')
    axes[1].set(title='Logged throughput', ylabel='Samples / second')
    for ax in axes:
        ax.set_xlabel('TensorBoard global step'); ax.grid(alpha=.18)
    fig.suptitle(f'EXP-003 | {run} | sampled logs only (not overall throughput)', fontsize=14, fontweight='bold')
    fig.savefig(out / 'performance.png', dpi=160); plt.close(fig)


def export_history(archive, history_path, out, target_steps=80000, global_batch_size=2048):
    """Export JSON events, preserving run boundaries and stripping HPC paths."""
    events = []
    for name in sorted(archive.namelist()):
        path = Path(name)
        if path.parent.name != 'events' or path.suffix != '.jsonl':
            continue
        for line in archive.read(name).splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            for key in ('checkpoint', 'path'):
                value = row.get(key)
                if isinstance(value, str) and '/checkpoints/' in value:
                    row[key] = '$CODEC_WORKSPACE/checkpoints/' + value.split('/checkpoints/', 1)[1]
            events.append(row)
    if not events:
        raise ValueError('No JSONL training events found')
    events.sort(key=lambda e: e['time'])
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with history_path.open('w', encoding='utf-8') as f:
        for row in events:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')

    runs = defaultdict(list)
    for row in events:
        runs[row['run']].append(row)
    out.mkdir(parents=True, exist_ok=True)

    def series(rows, event, key, factor=1, full_batch=False):
        points = []
        for row in rows:
            if row['event'] != event or (full_batch and row.get('samples') != global_batch_size):
                continue
            value = (row['metrics'] if event == 'validation' else row).get(key)
            if isinstance(value, (int, float)) and math.isfinite(value):
                points.append((row['step'], value * factor))
        return points

    def plot_runs(ax, event, key, label, color, factor=1, full_batch=False):
        for i, (run, rows) in enumerate(runs.items()):
            points = series(rows, event, key, factor, full_batch)
            if not points:
                continue
            x, y = zip(*points)
            ax.plot(x, y, color=color, linewidth=1.4, linestyle='-' if i == 0 else '--',
                    label=f'{label} | {stage_label(run)}')

    def finish(ax):
        for i, rows in enumerate(runs.values()):
            if i:
                start = next((r['step'] for r in rows if r['event'] == 'restore'), None)
                if start is not None:
                    ax.axvline(start, color='#64748b', alpha=.6, linestyle=':', linewidth=1)
        ax.set_xlabel('Optimizer step')
        ax.grid(alpha=.18)
        ax.legend(fontsize=8, loc='best')

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), layout='constrained')
    a, b, c, d = axes.flat
    plot_runs(a, 'step', 'accumulated_loss', 'Accumulated loss', '#2563a6', full_batch=True)
    a.set(yscale='log', title='Full-batch training loss (log scale)')
    plot_runs(b, 'validation', 'dev_clean_val_wer', 'dev-clean', '#2563a6', 100)
    plot_runs(b, 'validation', 'dev_other_val_wer', 'dev-other', '#d97706', 100)
    b.set(yscale='log', title='Validation WER (log scale)', ylabel='WER (%)')
    b.set_yticks([2, 3, 5, 10, 20, 50, 100], labels=['2', '3', '5', '10', '20', '50', '100'])
    plot_runs(c, 'step', 'lr', 'Learning rate', '#7560ae')
    c.set(title='Learning rate', ylabel='LR')
    plot_runs(d, 'step', 'max_allocated_gib', 'Peak allocated', '#16856a')
    d.set(title='Peak GPU allocated (max across ranks)', ylabel='GiB')
    for ax in axes.flat:
        finish(ax)
    title = 'EXP-003 | V100 | training history'
    if set(RUN_STAGE_LABELS).issubset(runs):
        title += ' | logging optimized at step 9,534'
    fig.suptitle(title, fontsize=15, fontweight='bold')
    fig.savefig(out / 'training.png', dpi=160)
    plt.close(fig)

    window_performance(runs, out, 'EXP-003 | V100 | performance history', target_steps, global_batch_size)
    print(f'History: {len(events)} events, {len(runs)} runs')
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--history', type=Path, help='Export JSONL events and combined history figures')
    parser.add_argument('--target-steps', type=int, default=80000)
    parser.add_argument('--global-batch-size', type=int, default=2048)
    args = parser.parse_args()
    runs = defaultdict(list)
    history = {}
    with zipfile.ZipFile(args.archive) as z:
        bad = z.testzip()
        if bad:
            raise ValueError(f'Corrupt archive member: {bad}')
        if args.history:
            history = export_history(z, args.history, args.output / 'v100', args.target_steps,
                                     args.global_batch_size)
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
        plots(group, out, f'{gpu.upper()} | {stage_label(run)}', {run: history[run]} if run in history else None,
              args.target_steps, args.global_batch_size)
        print(f'{gpu}/{run}: {len(rows)} scalars, {len(group)} tags')


if __name__ == '__main__':
    main()
