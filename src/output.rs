use std::io::{self, Write};
use std::sync::Once;
use crate::data::*;
use crate::index::Index;
use crate::retrieval::{Profile, Retrieval};

// Формат потока: строка имён, затем блоки [длина в байтах, массив строк].
// Запрос не разбивается между блоками. Первые поля храним как int32.
static HEADER: Once = Once::new();

pub struct Output {
    data: Vec<u8>,
}

impl Output {
    pub fn new() -> Self { Self { data: Vec::new() } }

    pub fn flush(&mut self) {
        if self.data.is_empty() { return; }
        let mut out = io::stdout().lock();
        out.write_all(&(self.data.len() as u32).to_le_bytes()).unwrap();
        out.write_all(&self.data).unwrap();
        self.data.clear();
    }

    pub fn add(&mut self, ix: &Index, q: &Query, r: &Retrieval, p: &Profile, train: bool) {
        if self.data.len() > (1 << 22) { self.flush(); }
        let known = q.targets.iter().filter(|&&i| ix.items[i].active).count();
        let hits = r.top.iter().filter(|i| q.targets.contains(i)).count();
        if train && hits == 0 { return; }
        let profile = crate::intent::Intent::from_past(ix, q, r);
        let a = &ix.items[q.anchor];
        let ao = r.info[q.anchor].own;
        let anchor_age = ix.cutoff - q.time;
        let max_pop = ix.hot.first().map_or(0.0, |&i| ix.items[i].pop);
        for rank in 0..r.top.len().max(1) {
            // Пустая выдача кодируется единственной служебной строкой.
            let i = r.top.get(rank).copied().unwrap_or(q.anchor);
            let label = q.targets.contains(&i);
            let sample = train && rank >= 10 && !label;
            if sample && (rank as i64 + q.user as i64).rem_euclid(8) != 0 { continue; }
            let meta = [q.row, q.user, ix.ids[i], rank as i32, r.top.len() as i32,
                q.targets.len() as i32, known as i32, label as i32, -ix.cutoff / DAY,
                if sample { 8 } else { 1 }];
            let item = &ix.items[i];
            let c = r.info[i];
            let o = c.own;
            let visit = profile.visits.get(&i).copied().unwrap_or_default();
            let v = item.views;
            let f = item.fav;
            let m = item.msg;
            let loc = p.locations.get(&item.loc).copied().unwrap_or_default();
            let norm = (10.0 + item.users as f32).sqrt();
            macro_rules! fields {
                ($($name:ident: $value:expr),+ $(,)?) => {{
                    HEADER.call_once(|| {
                        let names = [$(stringify!($name)),+].join(" ");
                        println!("row user item rank size total known label day weight {names}");
                    });
                    [$($value as f32),+]
                }};
            }
            let x = fields! {
                retrieval: c.score,
                vec_anchor: c.vec_anchor,
                vec_profile: c.vec_profile,
                vec_fav: c.vec_fav,
                vec_rank: c.vec_rank,
                position: rank,
                pool_rank: c.pool_rank,
                fav_rank: o.fav_rank,
                my_sessions: o.sessions,
                session_size: profile.length,
                session_pos: visit.final_session,
                session_actions: visit.prev_session,
                views_today: visit.recent_views,
                repeat_visits: visit.returns,
                repeat_share: visit.returns as f32 / (profile.repeat_count as f32 + 1.0),
                time_before: visit.before,
                time_after: visit.after,
                last_action: visit.last_kind,
                since_contact: visit.since_msg,
                until_contact: visit.to_msg,
                contacts_after: visit.msg_after,
                favorites_after: visit.fav_after,
                revisited_fav: visit.viewed_after_fav,
                long_break: visit.pause,
                focused_time: visit.total_time,
                time_ratio: visit.total_time as f32 / (profile.max_time as f32 + 1.0),
                attention_share: visit.total_time as f32 / (profile.total_time as f32 + 1.0),
                peak_time_ratio: visit.max_time as f32 / (profile.mean_time + 1.0),
                relative_views: o.views as f32 / (profile.max_views as f32 + 1.0),
                recent_contacts: profile.recent_messages,
                latest_message: profile.last_contact,
                latest_star: profile.last_star,
                late_contact_rate: profile.delayed as f32 / (p.msg as f32 + 1.0),
                fast_contact_rate: profile.fast as f32 / (p.msg as f32 + 1.0),
                after_star_rate: profile.star_contact as f32 / (p.msg as f32 + 1.0),
                stars_here: profile.fav_location.get(&item.loc).copied().unwrap_or(0),
                contacts_here: profile.msg_location.get(&item.loc).copied().unwrap_or(0),
                last_gap: o.last_gap,
                my_repeat: (o.first - o.last),
                view_share: o.views as f32 / (1.0 + p.views as f32),
                my_msg_rate: p.msg as f32 / (1.0 + p.distinct as f32),
                my_fav_rate: p.fav as f32 / (1.0 + p.distinct as f32),
                from_intent: c.from_intent,
                near_time: c.near_time,
                time_share: c.near_time / (0.01 + c.sim),
                avg_sim: c.sim / (1.0 + c.matches as f32),
                contact_share: c.to_msg / (0.01 + c.sim),
                inactive: item.last as f32 * item.users as f32 / (3600.0 + item.first as f32),
                new_views: (v[1] as f32 + 1.0) / (6.0 + v[3] as f32),
                same_loc: (a.loc == item.loc) as u8,
                loc_weight: loc,
                loc_share: loc / (p.loc_sum + 0.01),
                group_size: ix.n_active,
                loc_size: ix.local.get(&item.loc).map_or(0, Vec::len),
                profile_size: p.distinct,
                profile_views: p.views,
                profile_recent: p.recent,
                profile_msg: p.msg,
                profile_fav: p.fav,
                anchor_age: anchor_age,
                anchor_views: ao.views,
                anchor_fav: ao.fav,
                anchor_msg: ao.msg,
                anchor_users: a.users,
                anchor_pop: a.pop,
                seen: o.pos,
                my_views: o.views,
                my_recent: o.recent,
                my_days: o.days,
                my_fav: o.fav,
                my_fav_age: o.fav_age,
                my_last: o.last,
                my_first: o.first,
                before_anchor: (o.last - anchor_age),
                dwell: o.dwell,
                max_dwell: o.max_dwell,
                sources: c.sources,
                matches: c.matches,
                common: c.anchor_users,
                common_share: c.anchor_users as f32 / (1.0 + item.users as f32),
                cosine: c.anchor_users as f32 / (norm * (10.0 + a.users as f32).sqrt()),
                anchor_sim: c.anchor_sim,
                sim: c.sim,
                sim_norm: c.sim / norm,
                best: c.best,
                adjacent: c.adjacent,
                after: c.next,
                to_msg: c.to_msg,
                to_fav: c.to_fav,
                fresh: c.fresh,
                directed: c.directed,
                directed_anchor: c.directed_anchor,
                directed_fav: c.directed_fav,
                directed_rate: c.directed / (0.04 + c.ordered),
                ordered: c.ordered,
                ordered_share: c.ordered / (0.01 + c.sim),
                immediate: c.immediate,
                knn: c.knn,
                knn_msg: c.knn_msg,
                knn_fav: c.knn_fav,
                knn_norm: c.knn / norm,
                knn_best: c.knn_best,
                knn_shared: c.shared,
                knn_tight: c.tight,
                knn_fraction: c.knn_best / (0.001 + c.knn),
                recent_share: c.fresh / (0.01 + c.sim),
                popularity: item.pop,
                relative_pop: item.pop / (1.0 + max_pop),
                pop_rank: item.hot_rank,
                local_rank: item.local_rank,
                users: item.users,
                first: item.first,
                last: item.last,
                last_msg: item.last_msg,
                views_1h: v[0],
                views_6h: v[1],
                views_1d: v[2],
                views_3d: v[3],
                views_7d: v[4],
                views: v[5],
                fav_6h: f[1],
                fav_1d: f[2],
                fav_7d: f[4],
                fav: f[5],
                msg_6h: m[1],
                msg_1d: m[2],
                msg_7d: m[4],
                msg: m[5],
                conversion: (m[5] as f32 + 0.5) / (20.0 + v[5] as f32),
                conversion_1d: (m[2] as f32 + 0.5) / (20.0 + v[2] as f32),
                fav_rate: (f[5] as f32 + 1.0) / (15.0 + v[5] as f32),
                trend: (v[2] as f32 + 1.0) / (12.0 + v[4] as f32),
                views_per_user: v[5] as f32 / (1.0 + item.users as f32),
            };
            for v in meta { self.data.extend(v.to_le_bytes()); }
            for v in x { self.data.extend(v.to_le_bytes()); }
        }
    }
}
