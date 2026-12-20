"""Одна и та же временная проверка для каждой ветки, без чтения тестовых меток."""
import argparse
import json
from pathlib import Path
import subprocess
import time

import numpy as np
from rank import META, DISCOUNT, IDEAL, blocks, fit, load, metadata, predict, read_names, top10


def score_queries(data, scores, names):
    m = metadata(data)
    start, top = top10(m, scores)
    labels = m['label']
    hits = np.add.reduceat(labels * (m['rank'] < 100), start)
    found = np.add.reduceat(labels, start)
    dcg = np.where(top >= 0, labels[top], 0) * DISCOUNT
    seen = data[:, len(META) + names.index('seen')] > 0
    n = m['total'][start]
    known = m['known'][start]
    return np.column_stack([
        m['user'][start], m['day'][start], n, known, hits,
        dcg.sum(axis=1) / IDEAL[n.clip(max=10)],
        dcg.sum(axis=1) / IDEAL[known.clip(1, 10)],
        IDEAL[found.clip(max=10)] / IDEAL[n.clip(max=10)],
        (dcg * seen[top]).sum(axis=1) / IDEAL[n.clip(max=10)],
        found,
    ])


def summary(rows):
    _, _, total, known, hits, ndcg, known_ndcg, oracle, viewed, found = rows.T
    return dict(queries=len(rows), ndcg10=ndcg.mean(), recall100=(hits/total).mean(),
                known_ndcg10=known_ndcg[known > 0].mean(), seen_ndcg10=viewed.mean(),
                new_ndcg10=(ndcg-viewed).mean(), oracle_ndcg10=oracle.mean(),
                recall_pool=(found/total).mean())


def paired(rows, baseline):
    # Несколько запросов одного покупателя зависимы. Объединяем ошибки в пределах пользователя.
    users, inverse = np.unique(np.r_[rows[:, 0], baseline[:, 0]], return_inverse=True)
    assert len(rows) == len(baseline)
    delta = rows[:, 5].mean() - baseline[:, 5].mean()
    diff = np.bincount(inverse, weights=np.r_[rows[:, 5] - delta, -baseline[:, 5]])
    assert not np.bincount(inverse, weights=np.r_[rows[:, 2], -baseline[:, 2]]).any()
    se = np.linalg.norm(diff) / len(rows)
    return dict(delta=delta, ci95=[delta - 1.96 * se, delta + 1.96 * se], users=len(users))


def run(work, name, binary, threads, reuse):
    start_time = time.monotonic()
    path = work / (name + '.bin')
    cmd = [binary, work, str(threads)]
    if not reuse:
        with path.open('wb') as out:
            subprocess.run([*cmd, 'train', *map(str, range(4, 15))], stdout=out, check=True)
    names, train = load(path)
    print(name, 'обучение', train.shape, flush=True)
    model = fit(names, train, threads, listwise=True)
    del train
    parts = []
    with subprocess.Popen([*cmd, 'eval', '3', '2', '1'], stdout=subprocess.PIPE) as p:
        assert read_names(p.stdout) == names
        for data in blocks(p.stdout, names):
            scores = predict(model, data, threads)
            parts.append(score_queries(data, scores, names))
        if p.wait():
            raise RuntimeError('Ошибка проверки')
    report_metrics(name, work, start_time, np.concatenate(parts))


def report_metrics(name, work, start_time, rows):
    report = dict(train_days=[4, 14], all=summary(rows), days={
        str(d): summary(rows[rows[:, 1] == d]) for d in (3, 2, 1)
    })
    np.save(work / (name + '.npy'), rows)
    if name not in ('base', 'validation') and (work / 'base.npy').exists():
        report['comparison'] = paired(rows, np.load(work / 'base.npy'))
    print(name, report['all'], 'seconds', round(time.monotonic() - start_time), flush=True)
    (work / f'{name}.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('--binary', type=Path, default=Path('.work/recommend'))
    parser.add_argument('--work', type=Path, default=Path('.work'))
    parser.add_argument('--threads', type=int, default=5)
    parser.add_argument('--reuse', action='store_true')
    args = parser.parse_args()
    run(args.work, args.name, args.binary, args.threads, args.reuse)
