import pytest

from src.basic_agent import BasicAgent


@pytest.mark.integration
def test_agent_answers_with_a_number():
    question = "How many days are there in a leap year?"
    assert BasicAgent(cloud_model=False)(question) == "366"
