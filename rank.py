"""Обучение, офлайн-оценка и потоковый расчёт ответов."""
import argparse
import csv
from pathlib import Path
import struct
import subprocess
import time

import lightgbm as lgb
import numpy as np
import pyarrow.parquet as pq

META = 'row user item rank size total known label day weight'.split()
DISCOUNT = 1 / np.log2(np.arange(2, 12))
IDEAL = np.r_[0, DISCOUNT.cumsum()]


def read_names(stream):
    names = stream.readline().decode().strip().split()
    if names[:len(META)] != META:
        raise ValueError('Некорректный заголовок признаков')
    return names[len(META):]


def blocks(stream, names):
    width = len(META) + len(names)
    while prefix := stream.read(4):
        length, = struct.unpack('<I', prefix)
        buf = stream.read(length)
        if len(buf) != length:
            raise EOFError('Блок признаков прочитан не полностью')
        yield np.frombuffer(buf, '<f4').reshape(-1, width)


def load(path):
    with path.open('rb') as f:
        names = read_names(f)
        data = np.concatenate(list(blocks(f, names)))
    return names, data


def metadata(data):
    return dict(zip(META, data[:, :len(META)].view('<i4').T))


def top10(meta, scores):
    """Индексы в матрице для запросов переменной длины, с дополнением -1."""
    start = np.flatnonzero(meta['rank'] == 0)
    size = meta['size'][start]
    assert np.array_equal(np.diff(np.r_[start, len(scores)]), np.maximum(size, 1))
    mat = np.full((len(start), 100), -np.inf, dtype=np.float32)
    mat[np.repeat(np.arange(len(start)), np.maximum(size, 1)), meta['rank']] = scores
    order = np.argsort(-mat, axis=1, kind='stable')[:, :10]
    return start, np.where(order < size[:, None], order + start[:, None], -1)


def evaluate(data, scores):
    meta = metadata(data)
    start, top = top10(meta, scores)
    labels = meta['label']
    dcg = (np.where(top >= 0, labels[top], 0) * DISCOUNT).sum(axis=1)
    hits = np.add.reduceat(labels, start)
    result = {}
    for key in ['total', 'known']:
        n = meta[key][start]
        mask = n > 0
        result[key] = dict(
            queries=int(mask.sum()), targets=int(n.sum()), hits=int(hits.sum()),
            ndcg10=float(np.mean(dcg[mask] / IDEAL[n[mask].clip(max=10)])),
            recall100=float(np.mean(hits[mask] / n[mask])),
        )
    return result


def grouped_loss(sizes, sample_weights, labels, scale):
    """Кросс-энтропия внутри запроса с поправкой на выборку отрицательных пар."""
    starts = np.r_[0, sizes.cumsum()[:-1]]
    groups = np.repeat(np.arange(len(sizes), dtype=np.int32), sizes)
    mass = np.add.reduceat(labels, starts)[groups] * scale
    target = labels * scale

    def objective(raw, dataset):
        exp = np.exp(np.clip(raw, -30, 30)) * sample_weights
        probability = exp / np.add.reduceat(exp, starts)[groups]
        grad = mass * probability - target
        hess = mass * probability * (1.0 - probability)
        return grad, np.maximum(hess, 1e-6)
    return objective


def fit(names, data, threads, listwise=False):
    m = metadata(data)
    # Порядок прихода блоков из параллельного расчёта не влияет на обучение.
    start = np.flatnonzero(m['rank'] == 0)
    lengths = np.diff(np.r_[start, len(data)])
    order = np.lexsort((m['item'][start], m['user'][start], m['day'][start]))
    index = np.repeat(start[order] - np.r_[0, lengths[order].cumsum()[:-1]],
                      lengths[order]) + np.arange(len(data))
    weight = m['weight'] / IDEAL[m['total'].clip(1, 10)]
    params = dict(objective="binary", learning_rate=0.07, num_leaves=31,
                  min_data_in_leaf=150, lambda_l2=2, feature_fraction=0.85,
                  max_bin=127, seed=42, deterministic=True, force_col_wise=True,
                  num_threads=threads, verbosity=-1)
    label = m['label'][index]
    weights = weight[index]
    if listwise:
        scale = 1.0 / IDEAL[m['total'][index].clip(1, 10)]
        params.update(objective=grouped_loss(lengths[order], m['weight'][index], label, scale),
                      seed=17, learning_rate=0.04, lambda_l2=5, num_leaves=127)
        weights = None
    dataset = lgb.Dataset(data[index, len(META):], label=label,
                          feature_name=names, weight=weights)
    return lgb.train(params, dataset, num_boost_round=250 if listwise else 130)


def predict(model, data, threads):
    return model.predict(np.ascontiguousarray(data[:, len(META):]), num_threads=threads)


def train(work, threads):
    names, data = load(work / 'train.bin')
    print(f'Финальное обучение на {len(data):,} парах', flush=True)
    model = fit(names, data, threads, listwise=True)
    model.save_model('model.txt')


def request_ids(path):
    return pq.read_table(path, columns=['request_id'])['request_id'].to_pylist()


def save_csv(path, ids, predictions):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['request_id', 'item_ids'])
        for rid in ids:
            writer.writerow([rid, predictions[rid]])
    tmp.replace(path)


def inference(work, threads):
    model = lgb.Booster(model_file='model.txt')
    ids = request_ids('data/requests_extra.parquet')
    predictions = {}
    cmd = [work / 'recommend', work, str(threads), 'eval', '0']
    started = time.monotonic()
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        names = read_names(proc.stdout)
        if names != model.feature_name():
            raise ValueError('Признаки модели и выдачи различаются')
        for data in blocks(proc.stdout, names):
            meta = metadata(data)
            start, top = top10(meta, predict(model, data, threads))
            rows = meta['row'][start]
            items = meta['item'][top].tolist()
            sizes = meta['size'][start].tolist()
            for row, item_ids, n in zip(rows, items, sizes):
                predictions[ids[row]] = ' '.join(map(str, item_ids[:n]))
            if len(predictions) // 50000 != (len(predictions) - len(start)) // 50000:
                print(len(predictions), '/', len(ids), round(time.monotonic() - started), 'с', flush=True)
        if proc.wait():
            raise RuntimeError('Ошибка при расчёте кандидатов')
    if len(predictions) != len(ids):
        raise ValueError('Не все запросы обработаны')
    save_csv(Path('answer.csv'), request_ids('data/requests.parquet'), predictions)
    save_csv(Path('answer_extra.csv'), ids, predictions)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['train', 'predict'])
    parser.add_argument('--work', type=Path, default=Path('.work'))
    parser.add_argument('--threads', type=int, default=5)
    options = parser.parse_args()
    if options.stage == 'train':
        train(options.work, options.threads)
    else:
        inference(options.work, options.threads)
