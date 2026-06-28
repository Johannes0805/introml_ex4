"""Pytest configuration.

The test suite shares module-level state in Eigenfaces.py: process_and_train()
and train_both_classifiers() populate TRAINED_CLASSIFIERS / TRAINED_STANDARDIZATION,
and classify_image() reads from them. The tests are written so that a training
test runs before the classification test (definition order in test_Ex4.py).

Pytest (like unittest) sorts TestCase methods alphabetically by default, which
would run test_classify_image before any training test and break that contract.
This hook restores source/definition order so the shared state is set up first.
"""


def pytest_collection_modifyitems(items):
    items.sort(key=lambda item: getattr(item, "location", ("", 0, ""))[1] or 0)
