// Skip-gram с отрицательными примерами. Векторы обновляются по дням
// внутри микрокатегории и региона, без повторного обучения на всём префиксе.
use crate::data::{Group, DAY, VIEW};
use crate::index::Index;

const D: usize = 16;
pub type Vector = [f32; D];

struct Random(u64);
impl Random {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }
    fn pick(&mut self, n: usize) -> usize {
        (self.next() as u64 * n as u64 >> 32) as usize
    }
}

#[inline]
pub fn dot(a: &Vector, b: &Vector) -> f32 {
    let mut z = [0.0; 4];
    for j in 0..D { z[j % 4] += a[j] * b[j]; }
    (z[0] + z[1]) + (z[2] + z[3])
}

pub fn normalize(v: &mut Vector) {
    let scale = 1.0 / dot(v, v).sqrt().max(1e-8);
    for a in v { *a *= scale; }
}

pub struct Embeddings {
    input: Vec<Vector>,
    output: Vec<Vector>,
    count: Vec<u32>,
    // Для отрицательных примеров используем эмпирическое распределение частот.
    sample: Vec<u32>,
    by_day: Vec<Vec<u32>>,
    next_day: usize,
    random: Random,
    sigmoid: [f32; 1025],
}

impl Embeddings {
    pub fn new(group: &Group) -> Self {
        let n = group.ids.len();
        let mut by_day = vec![vec![]; 28];
        for (i, event) in group.events.iter().enumerate() {
            if (-28*DAY..0).contains(&event.time) {
                by_day[((event.time + 28*DAY) / DAY) as usize].push(i as u32);
            }
        }
        let input: Vec<Vector> = group.ids.iter().map(|&id| {
            let mut rng = Random(id as u32 as u64 + 0x23456789abcdef);
            std::array::from_fn(|_| (rng.next() as f32 / u32::MAX as f32 - 0.5) * 0.5)
        }).collect();
        Self { output: input.clone(), input, count: vec![0; n], sample: Vec::new(), by_day,
               next_day: 0, random: Random(987654321),
               sigmoid: std::array::from_fn(|j| 1.0/(1.0 + ((512.0-j as f32)/64.0).exp())) }
    }

    #[inline]
    fn step(&mut self, source: usize, target: usize, rate: f32) {
        let x = &mut self.input[source];
        let mut change = [0.0; D];
        for k in 0..4 {
            let i = if k == 0 { target } else {
                let neg = self.sample[self.random.pick(self.sample.len())] as usize;
                if neg == source || neg == target { continue; }
                neg
            };
            let y = &mut self.output[i];
            let j = ((512.0 + 64.0*dot(x, y)) as usize).min(1024);
            let grad = rate * ((k == 0) as u8 as f32 - self.sigmoid[j]);
            for l in 0..D {
                change[l] += grad * y[l];
                y[l] += grad * x[l];
            }
        }
        for j in 0..D { x[j] += change[j]; }
        self.count[source] += 1;
    }

    pub fn advance(&mut self, group: &Group, cutoff: i32) {
        let end = (28 + cutoff / DAY) as usize;
        assert!(self.next_day <= end && end <= 28);
        for day in self.next_day..end {
            let mut positions = std::mem::take(&mut self.by_day[day]);
            self.sample.extend(positions.iter().map(|&p| group.events[p as usize].item as u32));
            for epoch in 0..2 {
                for j in (1..positions.len()).rev() {
                    let k = self.random.pick(j+1);
                    positions.swap(j,k);
                }
                for &pos in &positions {
                    let pos = pos as usize;
                    let a = group.events[pos];
                    let mut used = [usize::MAX; 3];
                    let mut n = 0;
                    for b in group.events[pos.saturating_sub(6)..pos].iter().rev() {
                        if b.user != a.user || a.time - b.time > DAY { break; }
                        if a.item == b.item || used.contains(&b.item) { continue; }
                        used[n] = b.item;
                        let mut rate = if epoch == 0 { 0.085 } else { 0.065 };
                        if a.kind != VIEW || b.kind != VIEW { rate *= 1.4; }
                        if a.time - b.time > 3600 { rate *= 0.6; }
                        self.step(a.item, b.item, rate);
                        self.step(b.item, a.item, rate);
                        n += 1;
                        if n == 3 { break; }
                    }
                }
            }
        }
        self.next_day = end;
    }

    pub fn snapshot(&self, ix: &Index) -> Space {
        let mut vectors = vec![[0.0; D]; self.count.len()];
        for (i, v) in vectors.iter_mut().enumerate() {
            if self.count[i] < 4 { continue; }
            for j in 0..D { v[j] = self.input[i][j] + self.output[i][j]; }
            normalize(v);
        }
        let candidates = ix.hot.iter().copied().filter(|&i| self.count[i] >= 8)
            .take(4000).map(|i| (i, vectors[i])).collect();
        Space { vectors, candidates }
    }
}

pub struct Space {
    pub vectors: Vec<Vector>,
    pub candidates: Vec<(usize, Vector)>,
}
