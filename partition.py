"""Разбиение Parquet на группы (микрокатегория, регион) для пакетного расчёта."""
from pathlib import Path
import sys

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

EVENT_TYPES = pa.array(['view', 'favorite', 'first_text_message'], type=pa.large_string())
NO_REGION = 0  # в данных нет пары с microcat_id = 0


def groups(batch):
    cat = batch.column('microcat_id').to_numpy()
    region = batch.column('region_id')
    valid = region.is_valid().to_numpy(zero_copy_only=False)
    key = (cat.astype('int64') << 32) | region.fill_null(0).to_numpy().view('uint32')
    assert not (key[valid] == NO_REGION).any()
    key[~valid] = NO_REGION
    return key


def seconds(col):
    us = col.to_numpy()
    if (us % 1_000_000).any():
        raise ValueError('Ожидалось время с точностью до секунды')
    return (us // 1_000_000).astype('int32')


def write_groups(work, suffix, keys, data, created):
    unique, ix = np.unique(keys, return_inverse=True)
    order = np.argsort(ix.astype(np.int16), kind='stable')
    data = data[order].astype('<i4', copy=False)
    start = 0
    for key, size in zip(unique, np.bincount(ix)):
        path = work / f'{key}.{suffix}'
        with path.open('ab' if path in created else 'wb') as handle:
            handle.write(memoryview(data[start:start+size]))
        created.add(path)
        start += size


def partition(source, work):
    work.mkdir(parents=True, exist_ok=True)
    created = set()
    req = pq.read_table(source / 'requests_extra.parquet')
    anchors, inverse = np.unique(req['anchor_item_id'].to_numpy(), return_inverse=True)
    anchor_group = np.zeros(len(anchors), np.int64)
    for b in pq.ParquetFile(source / 'catalog.parquet').iter_batches(500_000):
        key = groups(b)
        items = b.column('item_id').to_numpy()
        match = np.isin(items, anchors)
        anchor_group[np.searchsorted(anchors, items[match])] = key[match]
        data = np.column_stack((items, b.column('location_id').to_numpy()))
        write_groups(work, 'cat', key, data, created)
    if (anchor_group == NO_REGION).any():
        raise ValueError('Для опорного объявления не найден регион')
    requests = np.column_stack((np.arange(len(req)), req['user_id'].to_numpy(),
                                req['anchor_item_id'].to_numpy(),
                                seconds(req['anchor_view_offset_us'])))
    write_groups(work, 'req', anchor_group[inverse], requests, created)

    hist = pq.ParquetFile(source / 'history.parquet')
    for i, b in enumerate(hist.iter_batches(500_000)):
        kind = pc.index_in(b.column('event_type'), value_set=EVENT_TYPES)
        if kind.null_count:
            raise ValueError('Неизвестный тип события')
        time = seconds(b.column('event_time_offset_us'))
        # Два младших бита хранят тип события.
        data = np.column_stack((b.column('user_id').to_numpy(), b.column('item_id').to_numpy(),
                                b.column('location_id').to_numpy(), time * 4 + kind.to_numpy()))
        write_groups(work, 'hist', groups(b), data, created)
        if i % 50 == 0:
            print(i * 500_000, '/', hist.metadata.num_rows, flush=True)
    keys = sorted({int(p.stem) for p in created})
    (work / 'groups.txt').write_text(''.join(f'{k}\n' for k in keys))


if __name__ == '__main__':
    pa.set_memory_pool(pa.system_memory_pool())
    partition(Path('data'), Path(sys.argv[1]))
