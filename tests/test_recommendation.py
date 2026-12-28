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


from recommendation import fit_content_index, recommend_matches, theme_matches


class ContentMatchingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tags = ["space alien planet adventure",
                    "space alien planet rescue",
                    "romance wedding love",
                    "space future robot",
                    "alien robot planet"]
        cls.matrix, cls.features = fit_content_index(cls.tags)

    def test_related_movie_ranks_first_and_explanation_is_grounded(self):
        matches = recommend_matches(self.matrix,self.features,[0],4)
        self.assertEqual(matches[0].index,1)
        self.assertIn("alien", " ".join(matches[0].shared_terms))
        self.assertTrue(all(0 < m.score <= 1 for m in matches))
        self.assertNotIn(0,[m.index for m in matches])

    def test_multiple_seeds_are_excluded(self):
        matches = recommend_matches(self.matrix,self.features,[0,3],5)
        self.assertTrue(matches)
        self.assertTrue({0,3}.isdisjoint(m.index for m in matches))

    def test_duplicate_seeds_do_not_bias_results(self):
        self.assertEqual(recommend_matches(self.matrix,self.features,[0,0],3),
                         recommend_matches(self.matrix,self.features,[0],3))

    def test_eligibility_and_zero_match(self):
        matches = recommend_matches(self.matrix,self.features,[0],4,[False,False,True,True,False])
        self.assertEqual([m.index for m in matches],[3])
        self.assertEqual(recommend_matches(self.matrix,self.features,[0],4,[False]*5),[])

    def test_empty_and_invalid_inputs(self):
        self.assertEqual(recommend_matches(self.matrix,self.features,[],4),[])
        self.assertEqual(recommend_matches(self.matrix,self.features,[0],0),[])
        with self.assertRaises(IndexError):
            recommend_matches(self.matrix,self.features,[99],3)
        with self.assertRaises(ValueError):
            recommend_matches(self.matrix,self.features,[0],3,[True])

    def test_theme_keywords_are_exact_tokens(self):
        self.assertTrue(theme_matches("action adventur space", "Action & adventure"))
        self.assertFalse(theme_matches("inaction pie", "Action & adventure"))
        self.assertTrue(theme_matches("any text", "Any theme"))
