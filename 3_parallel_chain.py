from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.schema.runnable import RunnableParallel
from dotenv import load_dotenv

load_dotenv()

model_openai = ChatOpenAI(model="gpt-4o-mini")
model_gemini = ChatGoogleGenerativeAI(model="gemini-2.0-flash")

template_prompt1 = PromptTemplate(
    template="Generate a short and simple notes from the provided notes \n {text}",
    input_variables=["text"],
)

template_prompt2 = PromptTemplate(
    template="Generate 5 short questions ans answers from the notes \n {text}",
    input_variables=["text"],
)

template_prompt3 = PromptTemplate(
    template = "Mergae the provided notes and quiz from: \n notes: {notes} \n quiz: {quiz}",
)

parser = StrOutputParser()

chain1 = template_prompt1 | model_openai | parser
chain2 = template_prompt2 | model_gemini | parser

parallel_chain = RunnableParallel(
    {
        "notes": chain1,
        "quiz": chain2
    }
)

merge_chain = template_prompt3 | model_openai | parser

chain = parallel_chain | merge_chain

text = """
Support vector machines (SVMs) are a set of supervised learning methods used for classification, regression and outliers detection.

The advantages of support vector machines are:

Effective in high dimensional spaces.

Still effective in cases where number of dimensions is greater than the number of samples.

Uses a subset of training points in the decision function (called support vectors), so it is also memory efficient.

Versatile: different Kernel functions can be specified for the decision function. Common kernels are provided, but it is also possible to specify custom kernels.

The disadvantages of support vector machines include:

If the number of features is much greater than the number of samples, avoid over-fitting in choosing Kernel functions and regularization term is crucial.

SVMs do not directly provide probability estimates, these are calculated using an expensive five-fold cross-validation (see Scores and probabilities, below).

The support vector machines in scikit-learn support both dense (numpy.ndarray and convertible to that by numpy.asarray) and sparse (any scipy.sparse) sample vectors as input. However, to use an SVM to make predictions for sparse data, it must have been fit on such data. For optimal performance, use C-ordered numpy.ndarray (dense) or scipy.sparse.csr_matrix (sparse) with dtype=float64
"""

result = chain.invoke({"text": text})

print(result)