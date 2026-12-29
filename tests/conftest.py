import pytest

from btagent import data


@pytest.fixture(scope="session")
def dataset():
    return data.synthetic()
