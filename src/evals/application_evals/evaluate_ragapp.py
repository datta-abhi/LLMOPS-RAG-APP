from deepeval.metrics import (
    GEval, AnswerRelevancyMetric,FaithfulnessMetric,
    ContextualRelevancyMetric,ContextualRecallMetric, ContextualPrecisionMetric)
from deepeval.test_case import LLMTestCase
from deepeval.metrics.g_eval import Rubric
from deepeval.test_case.llm_test_case import SingleTurnParams
from deepeval.dataset.dataset import EvaluationDataset
from deepeval.evaluate import evaluate
from deepeval.evaluate.configs import AsyncConfig,DisplayConfig
from dotenv import load_dotenv
from pathlib import Path

# import api keys
load_dotenv()

## define LLM version
MODEL = "gpt-5.4-mini"

# define metrics
## built-in metrics
recall = ContextualRecallMetric(model=MODEL)
precision = ContextualPrecisionMetric(model=MODEL)
context_relevancy = ContextualRelevancyMetric(model=MODEL)
answer_relevancy = AnswerRelevancyMetric(model=MODEL)
faithfulness = FaithfulnessMetric(model=MODEL)

## custom metrics
correctness = GEval(name="correctness",
                    evaluation_params=[SingleTurnParams.EXPECTED_OUTPUT,SingleTurnParams.ACTUAL_OUTPUT],
                    criteria="""Evaluate the LLM Response based on correctness of answer. Compare the
                    expected output with actual output. Penalize wrong facts strictly.
                    """,
                    rubric=[Rubric(score_range=(0,5),expected_outcome="Answer has several incorrect facts"),
                            Rubric(score_range=(6,8),expected_outcome="Answer has mostly correct facts with few inconsistencies"),
                            Rubric(score_range=(9,10),expected_outcome="All facts in answer are correct")],
                    model=MODEL
                    )

simplicity = GEval(name="simplicity",
                    evaluation_params=[SingleTurnParams.INPUT,SingleTurnParams.ACTUAL_OUTPUT],
                    criteria="""Evaluate the LLM Response based on simplicity of answer.
                    Read the input and actual output. Check whether the actual output is simple and easy to understand or not.
                    Make sure actual output is student friendly and not loaded with technical jargon.
                    """,
                    rubric=[Rubric(score_range=(0,3),expected_outcome="Too difficult"),
                            Rubric(score_range=(4,7),expected_outcome=" Slightly difficult"),
                            Rubric(score_range=(8,9),expected_outcome="moderately simple"),
                            Rubric(score_range=(10,10),expected_outcome="Very simple")],
                    model=MODEL        
                    )

# define dataset path
ROOT_DIR = Path(__file__).parent
EVAL_DATA_PATH = ROOT_DIR/"datasets"/"eval_dataset"/"evaluation_dataset.json"

if EVAL_DATA_PATH.exists():
    # initialize datasets placeholder
    datasets = EvaluationDataset()

    # load test cases
    datasets.add_test_cases_from_json_file(file_path=EVAL_DATA_PATH.as_posix(),
                                           input_key_name="input",
                                           actual_output_key_name="actual_output",
                                           expected_output_key_name="expected_output",
                                           retrieval_context_key_name="retrieval_context")

    # store test cases as list
    test_cases = datasets.test_cases
    print(test_cases[-1])

    # # path for report   
    # results_folder = ROOT_DIR / "evaluation_results"
    # file_output_dir = ROOT_DIR / "evaluation_report"

    # #evaluate the dataset
    # evaluate(test_cases=test_cases,
    #          metrics=[recall,precision,context_relevancy,
    #                   answer_relevancy,faithfulness,
    #                   correctness,simplicity],
    #         async_config = AsyncConfig(throttle_value=3,max_concurrent=3),
    #         display_config=DisplayConfig(results_folder=results_folder.as_posix(),
    #                                      file_type='html',
    #                                      file_output_dir=file_output_dir.as_posix())
    #         )
