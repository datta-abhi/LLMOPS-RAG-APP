from deepeval.metrics import ContextualPrecisionMetric
from deepeval.test_case.llm_test_case import LLMTestCase
from dotenv import load_dotenv

# import api keys
load_dotenv()

# sample input
user_query = "What is linear regression?"

# sample expected output
expected_output = """Linear regression is a supervised learning algorithm that models the relationship 
between a dependent variable and one or more independent variables by fitting a straight line to 
the data, typically using least squares to minimize the error."""

# sample retrieval context
## toggle the order of chunks to view changes
retrieval_context = [
    "Logistic regression is used for classification tasks, not regression, despite the name.",
    "Linear regression assumes a linear relationship between input features and the target variable, and fits a line by minimizing sum of squared residuals.",
    "In linear regression, the model estimates coefficients (slope and intercept) that best fit the training data using the least squares method.",
    "Decision trees split data based on feature thresholds to minimize impurity at each node.",
    "Linear regression is a foundational supervised learning technique used to predict a continuous dependent variable from one or more independent variables.",        
    ]

# test case
test_case = LLMTestCase(input=user_query,
                        retrieval_context=retrieval_context,
                        expected_output=expected_output,
                        actual_output="")

# precision metric
precision_metric = ContextualPrecisionMetric(verbose_mode=True)
precision_metric.measure(test_case=test_case)