"""Полная проверка двух CSV по исходным Parquet, независимо от индекса рекомендаций."""
import csv
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

DATA = Path('data')


def pack(first, second):
    return (first.astype(np.int64) << 32) | second.astype(np.uint32)


def read_answer(suffix):
    req = pq.read_table(DATA / f'requests{suffix}.parquet')
    path = Path(f'answer{suffix}.csv')
    ids = req['request_id'].to_pylist()
    assert len(set(ids)) == len(ids), 'Повтор request_id'
    if not suffix:
        assert path.stat().st_size <= 5_000_000
    anchors = req['anchor_item_id'].to_numpy()
    items = np.broadcast_to(anchors[:, None], (len(req), 10)).copy()
    count = np.empty(len(req), dtype=np.int32)
    with path.open(encoding='utf-8', newline='') as f:
        rows = csv.reader(f, strict=True)
        assert next(rows) == ['request_id', 'item_ids']
        for k, (rid, (actual, line)) in enumerate(zip(ids, rows, strict=True)):
            assert rid == actual, (rid, actual)
            values = list(map(int, line.split()))
            assert ' '.join(map(str, values)) == line, rid
            assert len(values) == len(set(values)) <= 10 and anchors[k] not in values, rid
            count[k] = len(values)
            items[k, :len(values)] = values
    lengths, counts = np.unique(count, return_counts=True)
    print(path, path.stat().st_size, 'байт, строк', len(req),
          'распределение длин', dict(zip(lengths.tolist(), counts.tolist())), flush=True)
    return ids, req['user_id'].to_numpy(), anchors, items, count


def check_catalog(anchors, items, short):
    # Для дополнения коротких строк использован anchor. Он тоже должен быть в каталоге.
    wanted, inverse = np.unique(np.column_stack([anchors, items]), return_inverse=True)
    groups = np.zeros(len(wanted), dtype=np.int64)
    found = np.zeros(len(wanted), dtype=bool)
    has_short = short.any()
    small_groups = {}
    catalog = pq.ParquetFile(DATA / 'catalog.parquet')
    for batch in catalog.iter_batches(400_000):
        batch = batch.filter(pc.is_valid(batch.column('region_id')))
        ids = batch.column('item_id').to_numpy()
        key = pack(batch.column('microcat_id').to_numpy(), batch.column('region_id').to_numpy())
        pos = np.searchsorted(wanted, ids).clip(max=len(wanted) - 1)
        inside = wanted[pos] == ids
        groups[pos[inside]] = key[inside]
        found[pos[inside]] = True
    assert found.all(), 'В выдаче есть отсутствующее в каталоге объявление'
    group_matrix = groups[inverse]
    assert (group_matrix == group_matrix[:, :1]).all(), 'Несовпадение микрокатегории или региона'
    if has_short:
        for i in np.flatnonzero(short):
            small_groups[group_matrix[i, 0]] = set()
        keys = np.array(list(small_groups), dtype=np.int64)
        for batch in catalog.iter_batches(400_000):
            batch = batch.filter(pc.is_valid(batch.column('region_id')))
            g = pack(batch.column('microcat_id').to_numpy(), batch.column('region_id').to_numpy())
            ids = batch.column('item_id').to_numpy()
            for j in np.flatnonzero(np.isin(g, keys)):
                small_groups[g[j]].add(int(ids[j]))
    return group_matrix[:, 0], small_groups


def check_contacts(users, anchors, items, count, groups, small_groups):
    pairs = []
    short = np.flatnonzero(count < 10)
    excluded = {int(users[i]): set() for i in short}
    hist = pq.ParquetFile(DATA / 'history.parquet')
    for b in hist.iter_batches(400_000, columns=['user_id', 'item_id', 'event_type']):
        msg = b.filter(pc.equal(b.column('event_type'), 'first_text_message'))
        u, i = (msg.column(k).to_numpy() for k in ('user_id', 'item_id'))
        pairs.append(pack(u, i))
        if excluded:
            for j in np.flatnonzero(np.isin(u, list(excluded))):
                excluded[u[j]].add(int(i[j]))
    messages = np.unique(np.concatenate(pairs))
    valid = np.arange(10)[None, :] < count[:, None]
    recommended = pack(users[:, None], items)[valid]
    assert not np.isin(recommended, messages).any(), 'Найден ранее состоявшийся контакт'
    for k in short:
        eligible = small_groups[groups[k]] - {int(anchors[k])} - excluded[users[k]]
        assert set(items[k, :count[k]]) == eligible, (k, len(eligible), count[k])
    print('Проверено рекомендаций', len(recommended), 'коротких списков', len(short))


def verify():
    ids, users, anchors, items, count = read_answer('_extra')
    main_ids, main_users, main_anchors, main_items, main_count = read_answer('')
    index = {rid: k for k, rid in enumerate(ids)}
    rows = [index[rid] for rid in main_ids]
    for full, main in zip((users, anchors, items, count),
                          (main_users, main_anchors, main_items, main_count)):
        assert np.array_equal(full[rows], main), 'Две выдачи не совпадают'
    del ids, index
    groups, small = check_catalog(anchors, items, count < 10)
    check_contacts(users, anchors, items, count, groups, small)
    print('Все проверки пройдены')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Для проверки запустите Python без флага -O')
    pa.set_memory_pool(pa.system_memory_pool())
    verify()
