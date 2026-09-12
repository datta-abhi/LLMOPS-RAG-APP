from deepeval.metrics import AnswerRelevancyMetric
from deepeval.test_case.llm_test_case import LLMTestCase
from dotenv import load_dotenv

# import api keys
load_dotenv()

# sample input
user_query = "What is boosting in machine learning and how does it work?"

## don't need expected response or retrieval context

# sample actual output
actual_output = """Boosting is an ensemble technique that combines multiple weak learners to form a strong learner. 
It trains models sequentially, where each new model focuses on correcting the errors made by the previous ones. 
AdaBoost was one of the first popular boosting algorithms. Random Forests, on the other hand, build trees independently and 
average their results. Gradient Boosting uses gradient descent to minimize a loss function when adding new learners."""



# test case
test_case = LLMTestCase(input=user_query,
                        actual_output= actual_output)

# answer_relevancy metric
answer_relevancy_metric = AnswerRelevancyMetric(verbose_mode=True)
answer_relevancy_metric.measure(test_case=test_case)