from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from pydantic import BaseModel, Field
from typing import Literal
from langchain.schema.runnable import RunnableBranch, RunnableLambda
from dotenv import load_dotenv

load_dotenv()

model_openai = ChatOpenAI(model="gpt-4o-mini")

class Sentiment(BaseModel):
    sentiment: Literal["positive", "negative"] = Field(description="Give sentiment of the feedback")

parser = StrOutputParser()
pydantic_parser = PydanticOutputParser(pydantic_object=Sentiment)

template_prompt1 = PromptTemplate(
    template="Classify the following feedback into positive or negative sentiment \n {feedback} \n {format_instructions}",
    input_variables=["feedback"],
    partial_variables={"format_instructions": pydantic_parser.get_format_instructions()},
)

# as we can get any kind of response, we need to use a custom output parser - PydanticOutputParser
classifier_chain = template_prompt1 | model_openai | pydantic_parser

# result = classifier_chain.invoke({"feedback": "The food was delicious"}).sentiment
# print(result)

positive_prompt = PromptTemplate(
    template="Write an appropriate response to the following positive feedback \n {feedback}",
    input_variables=["feedback"],
)

negative_prompt = PromptTemplate(
    template="Write an appropriate response to the following negative feedback \n {feedback}",
    input_variables=["feedback"],
)

branch_chain = RunnableBranch(
    (lambda x: x.sentiment == "positive", positive_prompt | model_openai | parser),
    (lambda x: x.sentiment == "negative", negative_prompt | model_openai | parser),
    RunnableLambda(lambda x: "Could not classify sentiment"),
)

chain = classifier_chain | branch_chain

result = chain.invoke({"feedback": "The food was terrible"})
print(result)