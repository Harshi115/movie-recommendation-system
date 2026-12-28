"""Network-free checks using representative provider responses."""
import unittest
from unittest.mock import Mock, patch

import requests
from movie_metadata import fetch_details, fetch_wikipedia, normalize_title, wiki_image

ART = "https://upload.wikimedia.org/wikipedia/en/a/ab/Example_poster.jpg"


def response(payload):
    result = Mock()
    result.json.return_value = payload
    return result


class MovieMetadataTests(unittest.TestCase):
    def test_compound_film_qualifiers(self):
        self.assertEqual(normalize_title("Contact (1997 American film)"),normalize_title("Contact"))
        self.assertEqual(normalize_title("Solaris (2002 film)"),normalize_title("Solaris"))
        self.assertNotEqual(normalize_title("Contact (novel)"),normalize_title("Contact"))

    def test_validates_wikimedia_image_urls(self):
        self.assertEqual(wiki_image(ART),ART)
        self.assertIsNone(wiki_image("http://upload.wikimedia.org/test.jpg"))
        self.assertIsNone(wiki_image("https://untrusted.example/test.jpg"))
        self.assertIsNone(wiki_image("https://[invalid"))

    @patch("movie_metadata.requests.get")
    def test_license_parameter_and_qualified_title(self,get):
        get.return_value=response({"query":{"pages":[
            {"title":"Contact (novel)","extract":"A novel about a film","thumbnail":{"source":ART}},
            {"title":"Contact (1997 American film)","extract":"Contact is a 1997 science fiction film.","thumbnail":{"source":ART}}
        ]}})
        result=fetch_wikipedia("Contact")
        self.assertEqual(result["poster"],ART)
        self.assertEqual(get.call_args.kwargs["params"]["pilicense"],"any")

    @patch("movie_metadata.requests.get")
    def test_summary_fallback_when_page_images_are_missing(self,get):
        get.side_effect=[
            response({"query":{"pages":[{"title":"Example (film)","extract":"Example is a film."}]}}),
            response({"title":"Example (film)","extract":"Example is a film.","originalimage":{"source":ART}})
        ]
        self.assertEqual(fetch_wikipedia("Example")["poster"],ART)

    @patch("movie_metadata.requests.get")
    def test_tmdb_art_is_preferred(self,get):
        get.return_value=response({"poster_path":"/poster.jpg","title":"Example","vote_average":7.1})
        result=fetch_details(1,"Example","test-key")
        self.assertEqual(result["poster"],"https://image.tmdb.org/t/p/w500/poster.jpg")
        self.assertEqual(get.call_count,1)

    @patch("movie_metadata.requests.get")
    def test_provider_failures_do_not_break_the_app(self,get):
        get.side_effect=requests.exceptions.Timeout()
        self.assertEqual(fetch_details(1,"Example","test-key"),{})

    @patch("movie_metadata.requests.get")
    def test_disambiguation_is_not_used_as_film_metadata(self,get):
        get.side_effect=[
            response({"query":{"pages":[]}}),
            response({"title":"Example","type":"disambiguation","extract":"Example may refer to a film."})
        ]
        self.assertEqual(fetch_wikipedia("Example"),{})


if __name__ == "__main__":
    unittest.main()
