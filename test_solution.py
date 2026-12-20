"""Проверки на искусственной истории. Большой архив не требуется."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from rank import DISCOUNT, META, evaluate, grouped_loss, load, metadata, top10


def events(path, rows):
    np.array([(u, item, 1, t * 4 + kind) for u, item, t, kind in rows],
             dtype='<i4').tofile(path)


class RecommendationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        cls.base = Path(cls.temp.name)
        cls.binary = cls.base / 'recommend'
        subprocess.run(['rustc', '--edition', '2021', 'src/main.rs', '-o', cls.binary],
                       check=True)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def calculate(self, work, day):
        out = work / 'rows.bin'
        with out.open('wb') as f:
            subprocess.run([self.binary, work, '1', 'eval', str(day)], stdout=f, check=True)
        return load(out)

    def test_eligibility(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / 'groups.txt').write_text('1\n2\n')
            np.array([[10, 1], [-20, 1], [30, 2], [40, 1], [50, 1]], '<i4').tofile(work/'1.cat')
            np.array([[0, 7, 10, -5]], '<i4').tofile(work/'1.req')
            events(work/'1.hist', [(7, -20, -50, 0), (7, 30, -30, 2),
                                   (7, 60, -8, 1), (7, 10, -5, 0)])
            events(work/'2.hist', [(7, 40, -20, 2)])
            subprocess.run([self.binary, work, 'align'], check=True)
            _, data = self.calculate(work, 0)
            self.assertEqual(set(metadata(data)['item']), {-20, 50})

    def test_temporal_split(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / 'groups.txt').write_text('1\n')
            t = -86400
            past = [(1, 11, t-21600, 0), (1, 13, t-1, 1), (2, 12, t-40, 0)]
            future = [(1, 12, t, 2), (1, 14, t+3, 2), (1, 11, t+2, 2),
                      (1, 13, t+86400, 2)]
            events(work/'1.hist', past + future)
            names, rows = self.calculate(work, 1)
            meta = metadata(rows)
            self.assertEqual(set(meta['item']), {12, 13})
            self.assertEqual(meta['total'][0], 2)
            self.assertEqual(meta['known'][0], 1)
            self.assertEqual(meta['label'].sum(), 1)
            self.assertEqual(meta['item'][meta['label'].argmax()], 12)
            self.assertTrue((rows[:, len(META)+names.index('msg')] == 0).all())
            # Меняем и цели, и популярность после среза. Порядок и признаки неизменны.
            events(work/'1.hist', [(1, 13, t+1, 2), (2, 13, t, 0)] + past)
            _, other = self.calculate(work, 1)
            np.testing.assert_array_equal(meta['item'], metadata(other)['item'])
            np.testing.assert_array_equal(rows[:, len(META):], other[:, len(META):])

    def test_direction_and_shared_history(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / 'groups.txt').write_text('1\n')
            np.array([[i, 1] for i in [10, 20, 30, 40, 50]], '<i4').tofile(work/'1.cat')
            np.array([[0, 7, 10, -5], [1, 99, 50, -3]], '<i4').tofile(work/'1.req')
            events(work/'1.hist', [
                (7, 20, -80, 1), (7, 20, -70, 0), (7, 10, -5, 0),
                (8, 20, -90, 0), (8, 30, -85, 2), (8, 10, -60, 0),
                (8, 40, -30, 2), (99, 50, -3, 0),
            ])
            names, rows = self.calculate(work, 0)
            meta = metadata(rows)
            def feature(row, item, name):
                mask = (meta['row'] == row) & (meta['item'] == item)
                return rows[mask, len(META) + names.index(name)].item()
            self.assertEqual(feature(0, 30, 'directed_anchor'), 0)
            self.assertGreater(feature(0, 40, 'directed_anchor'), 0)
            self.assertEqual(feature(0, 40, 'knn_shared'), 2)
            self.assertEqual(feature(0, 20, 'revisited_fav'), 1)
            self.assertEqual(feature(1, 40, 'knn_shared'), 0)

    def test_vectors_only_see_the_past(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / 'groups.txt').write_text('1\n')
            t = -86400
            past = [(1, 10, t-7, 0)]
            for u in range(2, 60):
                for i in [10, 11, 12, 13]:
                    past.append((u, i, t-800+i, 0))
            events(work/'1.hist', past + [(1, 11, t+10, 2)])
            names, rows = self.calculate(work, 1)
            cols = [len(META)+names.index(n) for n in ('vec_anchor', 'vec_profile', 'vec_rank')]
            self.assertGreater(np.max(np.abs(rows[:,cols[0]])), 0.001)
            self.assertTrue(np.isfinite(rows[:,cols]).all())
            # У нового покупателя все события находятся уже за границей.
            future = [(0, 10 + k%3, t+k, 0) for k in range(1000)]
            events(work/'1.hist', future + past + [(1, 12, t+10, 2)])
            _, changed = self.calculate(work, 1)
            np.testing.assert_array_equal(rows[:,cols], changed[:,cols])

    def test_vectors_match_when_days_are_processed_together(self):
        # Совместное обучение всех срезов и отдельный запуск на одном дне
        # должны дать одинаковые признаки, включая состояние Skip-gram.
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / 'groups.txt').write_text('1\n')
            log = []
            for day in (2, 1):
                t = -86400 * day
                log += [(day, 10, t-20, 0), (day, 11, t+10, 2)]
                for u in range(10, 35):
                    log.extend((u, i, t-400+i, 0) for i in [10, 11, 12, 13+day])
            events(work/'1.hist', log)
            path = work / 'both.bin'
            with path.open('wb') as out:
                subprocess.run([self.binary, work, '1', 'eval', '1', '2'],
                               stdout=out, check=True)
            names, both = load(path)
            days = metadata(both)['day']
            self.assertEqual(set(days), {1, 2})
            for day in (1, 2):
                single_names, single = self.calculate(work, day)
                self.assertEqual(names, single_names)
                np.testing.assert_array_equal(both[days == day].view('i4'), single.view('i4'))

    def test_grouped_loss(self):
        # Градиент каждого запроса инвариантен к общему сдвигу оценок в нём.
        fn = grouped_loss(np.array([2, 3]), np.array([1, 8, 1, 1, 1]),
                          np.array([1, 0, 0, 1, 1]), np.ones(5))
        grad, hess = fn(np.zeros(5), None)
        np.testing.assert_allclose(grad, [-8/9, 8/9, 2/3, -1/3, -1/3])
        shifted, _ = fn(np.array([3, 3, -2, -2, -2]), None)
        np.testing.assert_allclose(grad, shifted)
        self.assertTrue((hess > 0).all())

    def test_short_and_empty(self):
        # У первого запроса одно попадание из двух на втором месте. У второго нет выдачи.
        data = np.zeros((3, len(META)), dtype='<f4')
        meta = metadata(data)
        meta['rank'][:] = [0, 1, 0]
        meta['size'][:] = [2, 2, 0]
        meta['total'][:] = [2, 2, 1]
        meta['known'][:] = [1, 1, 0]
        meta['label'][:] = [1, 0, 0]
        scores = np.array([0.1, 0.9, 0.5])
        _, top = top10(meta, scores)
        self.assertEqual(top[0, :3].tolist(), [1, 0, -1])
        self.assertTrue((top[1] == -1).all())
        metric = evaluate(data, scores)
        self.assertAlmostEqual(metric['total']['ndcg10'], DISCOUNT[1]/(1+DISCOUNT[1])/2)
        self.assertAlmostEqual(metric['total']['recall100'], 0.25)
        self.assertAlmostEqual(metric['known']['ndcg10'], DISCOUNT[1])
        self.assertAlmostEqual(metric['known']['recall100'], 1.0)


if __name__ == '__main__':
    unittest.main()
