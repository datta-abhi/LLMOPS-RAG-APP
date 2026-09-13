from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase
from deepeval.metrics.g_eval import Rubric
from deepeval.test_case.llm_test_case import SingleTurnParams
from dotenv import load_dotenv

# import api keys
load_dotenv()

# define custom metric
answer_correctness = GEval(name="AnswerCorrectness",
                           evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT,SingleTurnParams.EXPECTED_OUTPUT],
                           criteria="""Evaluate the LLM Response based on correctness of answer. Compare the
                           expected output with actual output. Penalize wrong facts strictly.
                            """,
                        rubric=[Rubric(score_range=(0,5),expected_outcome="Answer has mostly incorrect facts"),
                                Rubric(score_range=(6,8),expected_outcome="Answer has mostly correct facts with few inconsistencies"),
                                Rubric(score_range=(9,10),expected_outcome="Answer has all correct facts")],
                        verbose_mode=True
                        )


# create 3 test cases
user_query = "What is Darwin's theory of evolution by natural selection?"
expected_response = """ Darwin's theory proposes that populations evolve over generations
                        because individuals vary in heritable traits, and those with traits
                        that improve survival or reproduction tend to leave more offspring.
                        Over time, natural selection can make advantageous traits more common,
                        leading to adaptation and the diversification of species.
                        """

response_1 = """Darwin believed organisms evolve because they consciously adapt to their environment.
                Humans evolved directly from modern chimpanzees.
                Individuals develop useful traits during their lifetime and pass them to their children. 
                Natural selection means the strongest animals always survive, 
                while evolution happens within a single generation.
                """
response_2 = """Darwin proposed that individuals vary in their traits and that some variations
                can be inherited. Individuals with advantageous traits tend to survive and reproduce
                more successfully, causing those traits to become more common. 
                He believed evolution always happens gradually and that acquired traits cannot be inherited.
                """
response_3 = """Darwin proposed that individuals within populations vary, and some variations are heritable.
                Those with traits that improve survival or reproductive success tend to leave more offspring.
                Over generations, natural selection changes the frequency of traits in populations, 
                producing adaptations and contributing to the diversification of species.
            """

test_case_1 = LLMTestCase(input = "",
                          actual_output=response_1,
                          expected_output=expected_response)

test_case_2 = LLMTestCase(input = "",
                          actual_output=response_2,
                          expected_output=expected_response)

test_case_3 = LLMTestCase(input = "",
                          actual_output=response_3,
                          expected_output=expected_response)

# answer_correctness.measure(test_case_1)
correctness_1 = answer_correctness.measure(test_case_1)
print(correctness_1)

correctness_2 = answer_correctness.measure(test_case_2)
print(correctness_2)

correctness_3 = answer_correctness.measure(test_case_3)
print(correctness_3)