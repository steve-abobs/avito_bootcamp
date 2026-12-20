use std::collections::HashMap;
use std::fs;
use std::path::Path;

pub const DAY: i32 = 86400;
pub const VIEW: i32 = 0;
pub const FAVORITE: i32 = 1;
pub const MESSAGE: i32 = 2;

pub fn records<const N: usize>(path: &Path) -> Vec<[i32; N]> {
    if !path.exists() {
        return Vec::new();
    }
    let bytes = fs::read(path).unwrap();
    assert_eq!(bytes.len() % (4 * N), 0);
    bytes.chunks_exact(4 * N).map(|row| {
        std::array::from_fn(|i| i32::from_le_bytes(row[4*i..4*i+4].try_into().unwrap()))
    }).collect()
}

// У некоторых объявлений регион или категория в логе отличаются от текущих.
// Для финальной выдачи переносим в группу каталога и старые контакты с продавцом.
pub fn align(dir: &Path, groups: &[i64]) {
    let mut group_by_item = HashMap::with_capacity(19_000_000);
    for &g in groups {
        for [item, _] in records(&dir.join(format!("{g}.cat"))) {
            assert!(group_by_item.insert(item, g).is_none());
        }
    }
    let mut extra = HashMap::<i64, Vec<u8>>::new();
    let mut moved = 0;
    for &g in groups {
        for row in records::<4>(&dir.join(format!("{g}.hist"))) {
            if let Some(&to) = group_by_item.get(&row[1]) {
                if to != g && to != 0 {
                    moved += 1;
                    let buf = extra.entry(to).or_default();
                    for value in row { buf.extend(value.to_le_bytes()); }
                }
            }
        }
    }
    for &g in groups {
        fs::write(dir.join(format!("{g}.extra")), extra.remove(&g).unwrap_or_default()).unwrap();
    }
    eprintln!("Добавлено в текущие группы {moved} событий");
}

#[derive(Clone, Copy)]
pub struct Event {
    pub user: i32,
    pub item: usize,
    pub time: i32,
    pub kind: i32,
    pub location: i32,
}

pub struct Query {
    pub row: i32,
    pub user: i32,
    pub anchor: usize,
    pub time: i32,
    pub targets: Vec<usize>,
}

pub struct Group {
    pub ids: Vec<i32>,
    pub catalog: Vec<i32>,
    pub events: Vec<Event>,
    pub requests: Vec<Query>,
}

impl Group {
    pub fn load(base: &Path, test: bool) -> Self {
        let mut ids = Vec::new();
        let mut index = HashMap::new();
        let mut catalog = Vec::new();
        let mut requests = Vec::new();
        let mut raw = records::<4>(&base.with_extension("hist"));
        if test {
            for [id, location] in records(&base.with_extension("cat")) {
                index.insert(id, ids.len());
                ids.push(id);
                catalog.push(location);
            }
            raw.extend(records::<4>(&base.with_extension("extra")));
            for [row, user, anchor, time] in records(&base.with_extension("req")) {
                requests.push(Query { row, user, anchor: index[&anchor], time, targets: Vec::new() });
            }
        }
        let mut events: Vec<_> = raw.into_iter().map(|[user, id, location, packed]| {
            let item = *index.entry(id).or_insert_with(|| {
                ids.push(id);
                ids.len() - 1
            });
            Event { user, item, time: packed >> 2, kind: packed & 3, location }
        }).collect();
        events.sort_unstable_by_key(|e| (e.user, e.time, e.kind, ids[e.item]));
        Self { ids, catalog, events, requests }
    }
}

// Для оценки нужны запросы с непустым R. В признаки передаётся только past.
pub fn historical_query(past: &[Event], future: &[Event], cutoff: i32) -> Option<Query> {
    let anchor = past.iter().rev().take_while(|e| e.time >= cutoff - 21600)
        .find(|e| e.kind == VIEW)?;
    let mut targets = Vec::new();
    for e in future.iter().take_while(|e| e.time < cutoff + DAY) {
        if e.kind == MESSAGE && e.item != anchor.item && !targets.contains(&e.item)
            && !past.iter().any(|p| p.item == e.item && p.kind == MESSAGE) {
            targets.push(e.item);
        }
    }
    if targets.is_empty() { return None; }
    Some(Query { row: -1, user: anchor.user, anchor: anchor.item, time: anchor.time, targets })
}
