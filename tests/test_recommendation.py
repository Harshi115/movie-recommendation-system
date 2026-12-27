"""Run with python -m unittest discover -s tests -v."""

import unittest

from recommendation import rank_similar_indices


class RankSimilarIndicesTests(unittest.TestCase):
    def test_orders_by_similarity(self):
        self.assertEqual(rank_similar_indices([0.2, 1.0, 0.7, 0.4], 1, 2), [2, 3])

    def test_excludes_selected_even_when_scores_tie(self):
        self.assertEqual(rank_similar_indices([1.0, 1.0, 0.5], 1, 2), [0, 2])

    def test_zero_vector_does_not_recommend_itself(self):
        self.assertEqual(rank_similar_indices([0.0, 0.0, 0.0], 2, 5), [0, 1])

    def test_single_movie_returns_no_results(self):
        self.assertEqual(rank_similar_indices([1.0], 0, 5), [])

    def test_nonpositive_count_returns_no_results(self):
        self.assertEqual(rank_similar_indices([1.0, 0.2], 0, 0), [])
        self.assertEqual(rank_similar_indices([1.0, 0.2], 0, -1), [])
