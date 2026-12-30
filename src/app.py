import logging
import os

import gradio as gr
import pandas as pd
import requests

from src.answer_cache import load_answers, save_answers
from src.attachments import fetch_attachment
from src.basic_agent import BasicAgent

# Not __name__, which is "__main__" when run with `python -m src.app`
logger = logging.getLogger("src.app")

DEFAULT_API_URL = "https://agents-course-unit4-scoring.hf.space"


def run_and_submit_all(reuse_cache: bool, profile: gr.OAuthProfile | None):
    """
    Fetches all questions, runs the BasicAgent on them, submits all answers,
    and displays the results. With reuse_cache, questions already answered in a
    previous run are not sent to the agent again.
    """
    space_id = os.getenv("SPACE_ID")  # for the link to the code

    if profile:
        username = f"{profile.username}"
        logger.info("User logged in")
    else:
        logger.warning("User not logged in")
        return "Please Login to Hugging Face with the button.", None

    api_url = DEFAULT_API_URL
    questions_url = f"{api_url}/questions"
    submit_url = f"{api_url}/submit"

    # 1. Create the agent
    try:
        agent = BasicAgent()
    except Exception as e:
        logger.exception("Could not create the agent")
        return f"Error initializing agent: {e}", None
    agent_code = f"https://huggingface.co/spaces/{space_id}/tree/main"

    # 2. Fetch Questions
    logger.info("Fetching questions from %s", questions_url)
    try:
        response = requests.get(questions_url, timeout=15)
        response.raise_for_status()
        questions_data = response.json()
        if not questions_data:
            logger.error("The list of questions is empty")
            return "Fetched questions list is empty or invalid format.", None
        logger.info("Fetched %d questions", len(questions_data))
    except requests.exceptions.RequestException as e:
        logger.error("Error fetching questions: %s", e)
        return f"Error fetching questions: {e}", None
    except requests.exceptions.JSONDecodeError as e:
        logger.error("Invalid JSON from the questions endpoint: %s", e)
        logger.error("Response text: %s", response.text[:500])
        return f"Error decoding server response for questions: {e}", None
    except Exception as e:
        logger.exception("Unexpected error fetching questions")
        return f"An unexpected error occurred fetching questions: {e}", None

    # 3. Run the agent
    results_log = []
    answers_payload = []
    cached_answers = load_answers() if reuse_cache else {}
    logger.info("Running the agent on %d questions", len(questions_data))
    for item in questions_data:
        task_id = item.get("task_id")
        question_text = item.get("question")
        if not task_id or question_text is None:
            logger.warning("Skipping item without task_id or question: %s", item)
            continue
        try:
            if task_id in cached_answers:
                submitted_answer = cached_answers[task_id]
                logger.info("Using cached answer for task %s", task_id)
            else:
                file_name = item.get("file_name")
                # Without its file the question fails at once, without using the model
                file_path = fetch_attachment(task_id, file_name) if file_name else None
                submitted_answer = agent(question_text, file_path)
                cached_answers[task_id] = submitted_answer
                try:
                    save_answers(cached_answers)
                except OSError as e:
                    logger.error("Could not save the answer cache: %s", e)
            answers_payload.append(
                {"task_id": task_id, "submitted_answer": submitted_answer}
            )
            results_log.append(
                {
                    "Task ID": task_id,
                    "Question": question_text,
                    "Submitted Answer": submitted_answer,
                }
            )
        except Exception as e:
            logger.error("Error running the agent on task %s: %s", task_id, e)
            results_log.append(
                {
                    "Task ID": task_id,
                    "Question": question_text,
                    "Submitted Answer": f"AGENT ERROR: {e}",
                }
            )

    if not answers_payload:
        logger.error("No answers to submit")
        return "Agent did not produce any answers to submit.", pd.DataFrame(results_log)

    # 4. Prepare Submission
    submission_data = {
        "username": username.strip(),
        "agent_code": agent_code,
        "answers": answers_payload,
    }

    # 5. Submit
    logger.info("Submitting %d answers to %s", len(answers_payload), submit_url)
    try:
        response = requests.post(submit_url, json=submission_data, timeout=60)
        response.raise_for_status()
        result_data = response.json()
        final_status = (
            f"Submission Successful!\n"
            f"User: {result_data.get('username')}\n"
            f"Overall Score: {result_data.get('score', 'N/A')}% "
            f"({result_data.get('correct_count', '?')}/{result_data.get('total_attempted', '?')} correct)\n"
            f"Message: {result_data.get('message', 'No message received.')}"
        )
        logger.info(final_status)
        results_df = pd.DataFrame(results_log)
        return final_status, results_df
    except requests.exceptions.HTTPError as e:
        error_detail = f"Server responded with status {e.response.status_code}."
        try:
            error_json = e.response.json()
            error_detail += f" Detail: {error_json.get('detail', e.response.text)}"
        except requests.exceptions.JSONDecodeError:
            error_detail += f" Response: {e.response.text[:500]}"
        status_message = f"Submission Failed: {error_detail}"
        logger.error(status_message)
        results_df = pd.DataFrame(results_log)
        return status_message, results_df
    except requests.exceptions.Timeout:
        status_message = "Submission Failed: The request timed out."
        logger.error(status_message)
        results_df = pd.DataFrame(results_log)
        return status_message, results_df
    except requests.exceptions.RequestException as e:
        status_message = f"Submission Failed: Network error - {e}"
        logger.error(status_message)
        results_df = pd.DataFrame(results_log)
        return status_message, results_df
    except Exception as e:
        status_message = f"An unexpected error occurred during submission: {e}"
        logger.error(status_message)
        results_df = pd.DataFrame(results_log)
        return status_message, results_df


with gr.Blocks(title="GAIA Benchmark Agent") as demo:
    gr.Markdown(
        """
        # GAIA Benchmark Agent

        A smolagents `CodeAgent` that answers 20 questions from the GAIA benchmark, for
        the final project of the Hugging Face Agents Course.

        1. Log in to Hugging Face: your username is used for the submission.
        2. Press **Run Evaluation & Submit All Answers**. A full run can take hours.
        3. At the end, the answers are submitted automatically and the score is shown.
        """
    )

    gr.LoginButton()

    reuse_cache = gr.Checkbox(
        label="Reuse cached answers (untick after changing the agent)", value=True
    )
    run_button = gr.Button("Run Evaluation & Submit All Answers")

    status_output = gr.Textbox(
        label="Run Status / Submission Result", lines=5, interactive=False
    )
    results_table = gr.DataFrame(label="Questions and Agent Answers", wrap=True)

    run_button.click(
        fn=run_and_submit_all,
        inputs=[reuse_cache],
        outputs=[status_output, results_table],
    )


def main() -> None:
    # Only this project logs at INFO level: the libraries would be too verbose
    logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("src").setLevel(logging.INFO)
    demo.launch(debug=True, share=False)


if __name__ == "__main__":
    main()
