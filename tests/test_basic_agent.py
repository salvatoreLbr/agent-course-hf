from src.app import BasicAgent


def test_BasicAgent():
    question = "In the video https://www.youtube.com/watch?v=L1vXCYZAYYM, what is the highest number of bird species to be on camera simultaneously?"
    agent = BasicAgent(inference_model=True)
    submitted_answer = agent(question=question)
    print(submitted_answer)


if __name__ == "__main__":
    test_BasicAgent()
