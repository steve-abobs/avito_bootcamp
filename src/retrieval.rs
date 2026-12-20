use std::collections::HashMap;
use crate::data::*;
use crate::item2vec::{dot, normalize, Space, Vector};
use crate::index::{Index, LIMIT};

#[derive(Default, Clone, Copy)]
pub struct Personal {
    pub views: u32,
    pub recent: u32,
    pub fav: u32,
    pub msg: u32,
    pub last: i32,
    pub first: i32,
    pub fav_age: i32,
    pub days: u32,
    pub dwell: i32,
    pub max_dwell: i32,
    pub pos: usize,
    pub fav_rank: u32,
    pub sessions: u32,
    pub last_gap: i32,
}

#[derive(Default, Clone, Copy)]
pub struct Candidate {
    pub touched: bool,
    pub own: Personal,
    pub sources: u32,
    pub anchor_users: u32,
    pub matches: u32,
    pub best: f32,
    pub sim: f32,
    pub anchor_sim: f32,
    pub adjacent: f32,
    pub next: f32,
    pub to_msg: f32,
    pub to_fav: f32,
    pub fresh: f32,
    pub score: f32,
    pub vec_anchor: f32,
    pub vec_profile: f32,
    pub vec_fav: f32,
    pub vec_rank: usize,
    pub pool_rank: usize,
    pub from_intent: f32,
    pub near_time: f32,
    pub directed: f32,
    pub directed_anchor: f32,
    pub directed_fav: f32,
    pub ordered: f32,
    pub immediate: f32,
    pub knn: f32,
    pub knn_best: f32,
    pub knn_msg: f32,
    pub knn_fav: f32,
    pub shared: u32,
    pub tight: f32,
    last_source: usize,
    last_neighbor: u32,
}

pub struct Profile {
    pub views: u32,
    pub recent: u32,
    pub fav: u32,
    pub msg: u32,
    pub distinct: usize,
    pub locations: HashMap<i32, f32>,
    pub loc_sum: f32,
}

pub struct Retrieval {
    pub info: Vec<Candidate>,
    touched: Vec<usize>,
    pub top: Vec<usize>,
    // Для второго прохода запоминаем, сколько интересов совпало с каждым покупателем.
    overlap: Vec<(f32, u32)>,
    peers: Vec<usize>,
}

impl Retrieval {
    pub fn new(size: usize) -> Self {
        Self { info: vec![Candidate::default(); size], touched: vec![], top: vec![], overlap: vec![], peers: vec![] }
    }

    #[inline]
    fn touch(&mut self, i: usize) -> &mut Candidate {
        let c = &mut self.info[i];
        if !c.touched {
            self.touched.push(i);
            c.touched = true;
        }
        c
    }

    fn profile(&mut self, ix: &Index, q: &Query) -> Profile {
        let history = ix.history(q.user);
        self.touch(q.anchor);
        let mut p = Profile { views: 0, recent: 0, fav: 0, msg: 0, distinct: 0,
            locations: HashMap::new(), loc_sum: 0.0 };
        for (pos, e) in history.iter().enumerate().rev() {
            let age = ix.cutoff - e.time;
            let own = &mut self.touch(e.item).own;
            if own.last == 0 {
                own.pos = p.distinct + 1;
                p.distinct += 1;
                own.last = age;
                let weight = 1.0 / (1.0 + age as f32 / DAY as f32);
                p.loc_sum += weight;
                *p.locations.entry(ix.items[e.item].loc).or_default() += weight;
            }
            if own.first == 0 || own.first / DAY != age / DAY { own.days += 1; }
            if own.first == 0 || age - own.first > 1800 { own.sessions += 1; }
            if own.first > 0 && own.last_gap == 0 { own.last_gap = age - own.first; }
            own.first = age;
            match e.kind {
                VIEW => {
                    own.views += 1;
                    p.views += 1;
                    if age <= 21600 { own.recent += 1; p.recent += 1; }
                    if let Some(next) = history.get(pos + 1) {
                        let dwell = (next.time - e.time).min(1800);
                        if own.views == 1 { own.dwell = dwell; }
                        own.max_dwell = own.max_dwell.max(dwell);
                    }
                }
                FAVORITE => {
                    if own.fav == 0 {
                        own.fav_age = age;
                        own.fav_rank = p.fav + 1;
                    }
                    own.fav += 1;
                    p.fav += 1;
                }
                MESSAGE => { own.msg += 1; p.msg += 1; }
                _ => unreachable!(),
            }
        }
        p
    }

    // Два шага по графу item -> user -> item. Собственные события покупателя
    // используются в профиле, но не усиливают связь между объявлениями.
    fn neighbors(&mut self, ix: &Index, q: &Query, src: usize, source_no: usize) {
        let item = &ix.items[src];
        let own = self.info[src].own;
        let is_anchor = src == q.anchor;
        let affinity = if is_anchor { 1.6 } else {
            let intent = if own.fav + own.msg > 0 { 1.5 } else { 1.0 };
            intent / (1.0 + 0.13 * own.pos as f32 + own.last as f32 / (3*DAY) as f32)
        };
        let norm = affinity / (15.0 + item.postings.len() as f32).sqrt();
        for (neighbor, &(u, pos)) in item.postings.iter().enumerate() {
            let h = ix.histories[u as usize];
            if h[0].user == q.user { continue; }
            let pos = pos as usize;
            let base = h[pos].time;
            let age = (ix.cutoff - base) as f32;
            let weight = norm / ((1.0 + age / 604800.0) * (1.0 + h.len() as f32 / 50.0).sqrt());
            let peer = &mut self.overlap[u as usize];
            if peer.1 == 0 { self.peers.push(u as usize); }
            peer.0 += weight;
            peer.1 += 1;
            let stamp = (source_no * crate::index::MAX_USERS + neighbor + 1) as u32;
            for k in pos.saturating_sub(20)..(pos + 21).min(h.len()) {
                let other = &h[k];
                if other.item == src || other.item == q.anchor { continue; }
                let gap = (other.time - base).abs();
                if gap > 3*DAY || !ix.items[other.item].active { continue; }
                let c = self.touch(other.item);
                let proximity = 1.0 / (1.0 + gap as f32 / 3600.0 + k.abs_diff(pos) as f32 * 0.14);
                let w = weight * (0.18 + proximity);
                if other.kind == MESSAGE { c.to_msg += w; }
                // Переход от интереса к источнику до контакта по другому объявлению.
                if other.time > base && gap <= DAY {
                    let directed = weight / (1.0 + gap as f32 / 14400.0);
                    if other.kind == MESSAGE {
                        c.directed += directed;
                        if is_anchor { c.directed_anchor += directed; }
                    }
                    if other.kind == FAVORITE { c.directed_fav += directed; }
                    if k == pos + 1 { c.immediate += weight; }
                    c.ordered += w;
                }
                if other.kind == FAVORITE { c.to_fav += w; }
                if c.last_neighbor == stamp { continue; }
                c.last_neighbor = stamp;
                if c.last_source != source_no {
                    c.last_source = source_no;
                    c.sources += 1;
                }
                c.matches += 1;
                c.sim += w;
                if own.fav + own.msg > 0 { c.from_intent += w; }
                if gap < 300 { c.near_time += w; }
                c.best = c.best.max(w);
                if is_anchor {
                    c.anchor_users += 1;
                    c.anchor_sim += w;
                }
                if k.abs_diff(pos) <= 2 { c.adjacent += w; }
                if k > pos { c.next += w; }
                if age < DAY as f32 { c.fresh += w; }
            }
        }
    }

    // UserKNN. Вклад активного соседа ограничен его недавними действиями.
    fn similar_buyers(&mut self, ix: &Index, q: &Query) {
        let overlaps = &self.overlap;
        let compare = |&a: &usize, &b: &usize| overlaps[b].0.total_cmp(&overlaps[a].0)
            .then(a.cmp(&b));
        if self.peers.len() > 60 {
            self.peers.select_nth_unstable_by(60, compare);
        }
        for j in 0..self.peers.len().min(60) {
            let uid = self.peers[j];
            let h = ix.histories[uid];
            let (sim, shared) = self.overlap[uid];
            let weight = sim * sim;
            for e in h.iter().rev().take(70) {
                if e.item == q.anchor || !ix.items[e.item].active { continue; }
                let age = ix.cutoff - e.time;
                let w = weight / (1.0 + age as f32 / (2 * DAY) as f32);
                let c = self.touch(e.item);
                c.knn += w;
                c.knn_best = c.knn_best.max(w);
                c.shared = c.shared.max(shared);
                if shared >= 2 { c.tight += w; }
                if e.kind == MESSAGE { c.knn_msg += w; }
                if e.kind == FAVORITE { c.knn_fav += w; }
            }
        }
        for &u in &self.peers { self.overlap[u] = (0.0, 0); }
        self.peers.clear();
    }

    fn vector_search(&mut self, space: &Space, q: &Query, n_seen: usize) {
        let anchor = &space.vectors[q.anchor];
        let mut profile = Vector::default();
        let mut favorites = Vector::default();
        for &i in self.touched.iter().take(n_seen).take(40) {
            let ref_vec = &space.vectors[i];
            let o = self.info[i].own;
            let intent = o.fav + o.msg > 0;
            let w = if i == q.anchor { 2.0 } else {
                (if intent { 1.7 } else { 1.0 }) / (1.0 + o.pos as f32 * 0.1 + o.last as f32/172800.0)
            };
            for j in 0..profile.len() {
                profile[j] += w * ref_vec[j];
                if intent { favorites[j] += w * ref_vec[j]; }
            }
        }
        normalize(&mut profile);
        normalize(&mut favorites);
        let mut near = Vec::new();
        if dot(&profile, &profile) > 0.0 {
            for &(i, ref v) in &space.candidates {
                if i == q.anchor || self.info[i].own.last != 0 { continue; }
                let sim = dot(&profile,v) + 0.35*dot(anchor,v);
                if sim > 0.0 { near.push((i,sim)); }
            }
            let cmp = |a: &(usize,f32), b: &(usize,f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
            if near.len() > LIMIT {
                near.select_nth_unstable_by(LIMIT, cmp);
                near.truncate(LIMIT);
            }
            near.sort_unstable_by(cmp);
            for (n,(i,_)) in near.into_iter().enumerate() { self.touch(i).vec_rank = n+1; }
        }
        for &i in &self.touched {
            let v = &space.vectors[i];
            let c = &mut self.info[i];
            c.vec_anchor = dot(anchor,v);
            c.vec_profile = dot(&profile,v);
            c.vec_fav = dot(&favorites,v);
        }
    }

    pub fn generate(&mut self, ix: &Index, q: &Query, space: &Space) -> Profile {
        for &i in &self.touched { self.info[i] = Candidate::default(); }
        self.touched.clear();
        self.top.clear();
        let p = self.profile(ix, q);
        let n_seen = self.touched.len();
        self.overlap.resize(ix.histories.len(), (0.0, 0));
        let mut sources = 0;
        for j in 0..n_seen {
            let src = self.touched[j];
            let own = self.info[src].own;
            if j >= 10 && own.fav + own.msg == 0 { continue; }
            sources += 1;
            self.neighbors(ix, q, src, sources);
            if sources >= 15 { break; }
        }

        self.similar_buyers(ix, q);
        let loc = ix.items[q.anchor].loc;
        for &i in ix.hot.iter().take(LIMIT + n_seen) { self.touch(i); }
        for &near in p.locations.keys().chain(std::iter::once(&loc)) {
            if near != loc && p.locations[&near] < 0.8 { continue; }
            if let Some(local) = ix.local.get(&near) {
                for &i in local.iter().take(50) { self.touch(i); }
            }
        }
        self.vector_search(space, q, n_seen);
        // Два списка ранжируются отдельно, чтобы длинная история не вытеснила
        // из сотни все новые объявления.
        let mut seen = Vec::new();
        let mut discovery = Vec::new();
        for &i in &self.touched {
            let item = &ix.items[i];
            let c = &mut self.info[i];
            if !item.active || i == q.anchor || c.own.msg > 0 { continue; }
            let own = c.own;
            let freshness = 1.0 / (1.0 + item.last as f32 / 86400.0).sqrt();
            let trend = (3.0 + item.views[2] as f32) / (20.0 + item.views[4] as f32);
            let neighbor = (c.sim + c.to_msg * 1.5 + c.to_fav * 0.5 + c.adjacent * 0.4
                + 2.5 * c.directed + c.directed_fav * 0.5 + c.ordered * 0.3
                + (c.knn + c.knn_msg * 3.0 + c.knn_fav + c.tight).sqrt() * 0.5
                + c.fresh + c.from_intent * 0.4) / (10.0 + item.users as f32).sqrt();
            let popular = 0.09 / (3.0 + item.hot_rank as f32).sqrt()
                + if loc == item.loc { 0.05 / (3.0 + item.local_rank as f32).sqrt() } else { 0.0 };
            let geo = if loc == item.loc { 1.3 } else { 1.0 };
            if own.last > 0 {
                let intent = 1.0 + 2.8 * own.fav.min(1) as f32 + 0.55 * own.views.min(6) as f32
                    + own.max_dwell.min(120) as f32 / 240.0;
                c.score = intent * (0.65 + 0.35 * freshness) / (1.0 + own.last as f32 / 86400.0).sqrt()
                    + neighbor.min(0.5);
                seen.push(i);
            } else {
                let bonus = if c.vec_rank == 0 { 0.0 } else {
                    0.073 / (2.0 + c.vec_rank as f32).sqrt()
                };
                c.score = (popular + neighbor * geo + bonus) * (0.35 + freshness)
                    * (0.4 + trend.sqrt()) * (1.0 + 0.4 * c.vec_profile);
                discovery.push(i);
            }
        }
        for pool in [&mut seen, &mut discovery] {
            let info = &self.info;
            let compare = |&a: &usize, &b: &usize| info[b].score.total_cmp(&info[a].score)
                .then(ix.ids[a].cmp(&ix.ids[b]));
            if pool.len() > LIMIT {
                pool.select_nth_unstable_by(LIMIT, compare);
                pool.truncate(LIMIT);
            }
            pool.sort_unstable_by(compare);
            for (j, &i) in pool.iter().enumerate() {
                self.info[i].pool_rank = j + 1;
                self.top.push(i);
            }
        }
        let info = &self.info;
        self.top.sort_by_key(|&i| {
            let c = info[i];
            if c.own.last > 0 { (c.pool_rank - 1) * 145 } else { (c.pool_rank - 1) * 100 + 350 }
        });
        self.top.truncate(LIMIT);
        p
    }
}
