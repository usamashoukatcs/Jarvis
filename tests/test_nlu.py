import pytest

from jarvis.nlu import NaiveBayesClassifier, cross_validate, extract, train_default
from jarvis.nlu.classifier import DATA_PATH


@pytest.fixture(scope="module")
def clf():
    return train_default()


@pytest.mark.parametrize(
    ("text", "intent"),
    [
        ("what's the weather like in Karachi", "get_weather"),
        ("remind me in 20 minutes to call Ali", "set_reminder"),
        ("what is 12 times 12", "calculate"),
        ("convert 5 kg to lb", "convert_units"),
        ("who was Nikola Tesla", "wikipedia_summary"),
        ("thank you jarvis", "thanks"),
        ("how much ram is my laptop using", "system_status"),
        ("wheather in paris", "get_weather"),
    ],
)
def test_predicts_unseen_phrasings(clf, text, intent):
    assert clf.predict(text).intent == intent


def test_gibberish_has_low_confidence(clf):
    assert clf.predict("zzqx vvbn").confidence == 0.0


def test_probabilities_sum_to_one(clf):
    pred = clf.predict("open youtube")
    assert sum(p for _, p in pred.ranking) == pytest.approx(1.0)


def test_cross_validation_quality_floor():
    texts, labels = NaiveBayesClassifier.load_dataset(DATA_PATH)
    report = cross_validate(texts, labels, k=5)
    assert report.accuracy > 0.75
    assert "accuracy" in report.render()


@pytest.mark.parametrize(
    ("intent", "text", "expected"),
    [
        ("calculate", "what is 25 times 4", {"expression": "25 * 4"}),
        ("calculate", "multiply 6 by 7", {"expression": "6*7"}),
        ("convert_units", "convert 10 miles to km",
         {"value": 10.0, "from_unit": "mi", "to_unit": "km"}),
        ("convert_units", "how many feet in 3 m",
         {"value": 3.0, "from_unit": "m", "to_unit": "ft"}),
        ("get_weather", "weather in New York today", {"city": "new york"}),
        ("remember", "remember that my visa interview is on May 2",
         {"fact": "my visa interview is on May 2"}),
        ("set_reminder", "remind me to call mom in 10 minutes",
         {"message": "call mom", "when": "in 10 minutes"}),
        ("set_reminder", "remind me tomorrow at 9am to email the professor",
         {"message": "email the professor", "when": "tomorrow at 9am"}),
        ("open_website", "open youtube", {"url": "youtube.com"}),
        ("open_application", "launch vs code", {"name": "code"}),
    ],
)  # fmt: skip
def test_slot_extraction(intent, text, expected):
    assert extract(intent, text) == expected
