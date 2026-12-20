mod item2vec;
mod intent;
mod data;
mod index;
mod retrieval;
mod output;

use std::path::Path;
use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};
use data::{Group, DAY};
use index::Index;
use retrieval::Retrieval;
use output::Output;

fn process(path: &Path, days: &[i32], train: bool, out: &mut Output) {
    let test = days == [0];
    let group = Group::load(path, test);
    let mut embeddings = item2vec::Embeddings::new(&group);
    let mut schedule = days.to_vec();
    schedule.sort_unstable_by(|a,b| b.cmp(a));
    for d in schedule {
        let (ix, queries) = Index::build(&group, -d * DAY);
        let queries = if test { &group.requests } else { &queries };
        if queries.is_empty() { continue; }
        embeddings.advance(&group, ix.cutoff);
        let space = embeddings.snapshot(&ix);
        let mut r = Retrieval::new(ix.items.len());
        for q in queries {
            let profile = r.generate(&ix, q, &space);
            out.add(&ix, q, &r, &profile, train);
        }
    }
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let dir = Path::new(&args[1]);
    let mut groups: Vec<i64> = fs::read_to_string(dir.join("groups.txt")).unwrap()
        .lines().map(|s| s.parse().unwrap()).collect();
    if args[2] == "align" {
        data::align(dir, &groups);
        return;
    }
    let workers: usize = args[2].parse().unwrap();
    let train = args[3] == "train";
    let days: Vec<i32> = args[4..].iter().map(|s| s.parse().unwrap()).collect();
    assert!(workers > 0 && !days.is_empty());
    assert!(days == [0] || days.iter().all(|&d| d > 0));
    groups.retain(|&g| g != 0 && (days != [0] || dir.join(format!("{g}.req")).exists()));
    groups.sort_by_cached_key(|g| std::cmp::Reverse(
        dir.join(format!("{g}.hist")).metadata().map_or(0, |m| m.len())));
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| {
                let mut out = Output::new();
                while let Some(&g) = groups.get(next.fetch_add(1, Ordering::Relaxed)) {
                    process(&dir.join(g.to_string()), &days, train, &mut out);
                }
                out.flush();
            });
        }
    });
}
