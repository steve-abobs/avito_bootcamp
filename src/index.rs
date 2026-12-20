use std::collections::HashMap;
use crate::data::*;

pub const LIMIT: usize = 100;
pub const MAX_USERS: usize = 400;
const WINDOWS: [i32; 6] = [3600, 21600, DAY, 3*DAY, 7*DAY, 28*DAY];

#[derive(Default)]
pub struct Item {
    pub active: bool,
    pub loc: i32,
    pub first: i32,
    pub last: i32,
    pub last_msg: i32,
    pub views: [u32; 6],
    pub fav: [u32; 6],
    pub msg: [u32; 6],
    pub users: u32,
    pub pop: f32,
    pub hot_rank: usize,
    pub local_rank: usize,
    pub postings: Vec<(u32, u32)>,
}

impl Item {
    fn observe(&mut self, e: &Event, age: i32, user: u32, pos: u32) {
        if self.first == 0 || age < self.last {
            self.last = age;
            self.loc = e.location;
        }
        self.first = self.first.max(age);
        let counts = match e.kind {
            VIEW => &mut self.views,
            FAVORITE => &mut self.fav,
            MESSAGE => {
                if self.last_msg == 0 || age < self.last_msg { self.last_msg = age; }
                &mut self.msg
            }
            _ => unreachable!(),
        };
        for (c, window) in counts.iter_mut().zip(WINDOWS) {
            *c += (age <= window) as u32;
        }
        // Одно вхождение на покупателя, с позицией его последнего действия.
        if let Some((u, p)) = self.postings.last_mut() {
            if *u == user {
                *p = pos;
                return;
            }
        }
        self.postings.push((user, pos));
    }

    fn finish(&mut self, histories: &[&[Event]]) {
        self.users = self.postings.len() as u32;
        if self.postings.len() > MAX_USERS {
            self.postings.select_nth_unstable_by_key(MAX_USERS, |&(u, pos)| {
                (-histories[u as usize][pos as usize].time, u)
            });
            self.postings.truncate(MAX_USERS);
        }
        let v = |j: usize| (self.views[j] + 3*self.fav[j] + 8*self.msg[j]) as f32;
        self.pop = 2.0*v(0) + v(1) + 0.6*v(2) + 0.18*v(3) + 0.06*v(4) + 0.01*v(5);
    }
}

pub struct Index<'a> {
    pub cutoff: i32,
    pub items: Vec<Item>,
    pub histories: Vec<&'a [Event]>,
    pub hot: Vec<usize>,
    pub local: HashMap<i32, Vec<usize>>,
    pub ids: &'a [i32],
    pub n_active: usize,
}

impl<'a> Index<'a> {
    pub fn build(group: &'a Group, cutoff: i32) -> (Self, Vec<Query>) {
        let mut items: Vec<_> = (0..group.ids.len()).map(|_| Item::default()).collect();
        let mut histories = Vec::new();
        let mut queries = Vec::new();
        for events in group.events.chunk_by(|a, b| a.user == b.user) {
            let (past, future) = events.split_at(events.partition_point(|e| e.time < cutoff));
            if past.is_empty() { continue; }
            if cutoff < 0 {
                if let Some(q) = historical_query(past, future, cutoff) {
                    queries.push(q);
                }
            }
            let user = histories.len() as u32;
            for (p, e) in past.iter().enumerate() {
                items[e.item].observe(e, cutoff - e.time, user, p as u32);
            }
            histories.push(past);
        }

        let mut hot = Vec::new();
        for (i, item) in items.iter_mut().enumerate() {
            item.finish(&histories);
            // Исторических снимков каталога нет. Для обучения доступны только
            // объявления, встречавшиеся в префиксе лога данного среза.
            if cutoff == 0 {
                if let Some(&loc) = group.catalog.get(i) {
                    item.active = true;
                    item.loc = loc;
                }
            } else {
                item.active = item.users > 0;
            }
            if item.active { hot.push(i); }
        }
        hot.sort_unstable_by(|&i, &j| items[j].pop.total_cmp(&items[i].pop)
            .then(group.ids[i].cmp(&group.ids[j])));
        let mut local = HashMap::<_, Vec<usize>>::new();
        for (rank, &i) in hot.iter().enumerate() {
            items[i].hot_rank = rank + 1;
            let nearby = local.entry(items[i].loc).or_default();
            nearby.push(i);
            items[i].local_rank = nearby.len();
        }
        let n_active = hot.len();
        (Self { cutoff, items, histories, hot, local, ids: &group.ids, n_active }, queries)
    }

    pub fn history(&self, user: i32) -> &[Event] {
        self.histories.binary_search_by_key(&user, |h| h[0].user)
            .map_or(&[], |i| self.histories[i])
    }
}
