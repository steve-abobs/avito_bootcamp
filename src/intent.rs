// Сравнение кандидата с другими объявлениями в истории того же пользователя.
// Все интервалы относятся только к действиям до общей границы.
use std::collections::HashMap;
use crate::data::*;
use crate::index::Index;
use crate::retrieval::Retrieval;

#[derive(Default, Clone, Copy)]
pub struct Visit {
    pub recent_views: usize,
    pub returns: usize,
    pub before: i32,
    pub after: i32,
    pub last_kind: i32,
    pub since_msg: i32,
    pub to_msg: i32,
    pub msg_after: usize,
    pub fav_after: usize,
    pub viewed_after_fav: usize,
    pub pause: i32,
    pub total_time: i32,
    pub max_time: i32,
    pub final_session: i32,
    pub prev_session: i32,
    pub last_seen: i32,
    pub contacted: bool,
    pub starred: bool,
}

#[derive(Default)]
pub struct Intent {
    pub visits: HashMap<usize, Visit>,
    pub recent_messages: usize,
    pub last_contact: i32,
    pub last_star: i32,
    pub delayed: usize,
    pub fast: usize,
    pub star_contact: usize,
    pub mean_time: f32,
    pub max_time: i32,
    pub max_views: u32,
    pub repeat_count: usize,
    pub fav_location: HashMap<i32, usize>,
    pub msg_location: HashMap<i32, usize>,
    pub length: usize,
    pub total_time: i32,
}

impl Intent {
    pub fn from_past(ix: &Index, q: &Query, r: &Retrieval) -> Self {
        let h = ix.history(q.user);
        let mut p = Self::default();
        let mut n = 0;
        for (j, e) in h.iter().enumerate() {
            let age = ix.cutoff - e.time;
            let v = p.visits.entry(e.item).or_default();
            let gap = if j > 0 { e.time - h[j - 1].time } else { 0 };
            let next = h.get(j + 1).map(|a| a.time - e.time);
            v.before = gap;
            v.after = next.unwrap_or(-1);
            v.last_kind = e.kind;
            v.since_msg = if p.last_contact == 0 { -1 } else { p.last_contact - age };
            let loc = ix.items[e.item].loc;
            if e.kind == VIEW {
                if v.starred { v.viewed_after_fav += 1; }
                if age <= DAY { v.recent_views += 1; }
                if v.last_seen != 0 && v.last_seen - age >= 120 { v.returns += 1; }
                if let Some(dt) = next {
                    // Долгий перерыв между действиями не равен времени на карточке.
                    v.pause += (dt > 600) as i32;
                    if dt <= 600 {
                        let time = dt.min(180);
                        v.total_time += time;
                        v.max_time = v.max_time.max(time);
                        p.total_time += time;
                        n += 1;
                    }
                }
            } else if e.kind == MESSAGE {
                if age <= DAY { p.recent_messages += 1; }
                if v.starred { p.star_contact += 1; }
                if v.last_seen > 0 && v.last_seen - age <= 60 { p.fast += 1; }
                if r.info[e.item].own.first - age > 3600 { p.delayed += 1; }
                p.last_contact = age;
                v.contacted = true;
                *p.msg_location.entry(loc).or_default() += 1;
            } else if e.kind == FAVORITE {
                v.starred = true;
                p.last_star = age;
                *p.fav_location.entry(loc).or_default() += 1;
            }
            v.last_seen = age;
        }
        let (mut since, mut messages, mut favorites, mut session) = (0, 0, 0, 0);
        for (j, e) in h.iter().enumerate().rev() {
            if j + 1 < h.len() && h[j+1].time - e.time > 1800 { session += 1; }
            if session == 0 { p.length += 1; }
            let v = p.visits.get_mut(&e.item).unwrap();
            if v.final_session == 0 {
                v.final_session = session + 1;
                v.msg_after = messages;
                v.fav_after = favorites;
                v.to_msg = if since == 0 { -1 } else { since - e.time };
            }
            if session == 0 { v.prev_session += 1; }
            if e.kind == MESSAGE { since = e.time; messages += 1; }
            if e.kind == FAVORITE { favorites += 1; }
        }
        p.mean_time = p.total_time as f32 / (n as f32 + 1.0);
        for (&i, v) in &p.visits {
            if i == q.anchor || v.contacted || !ix.items[i].active { continue; }
            p.max_time = p.max_time.max(v.total_time);
            p.max_views = p.max_views.max(r.info[i].own.views);
            if v.returns > 0 { p.repeat_count += 1; }
        }
        p
    }
}
