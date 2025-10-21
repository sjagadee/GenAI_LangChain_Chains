from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

model = ChatOpenAI(model="gpt-4o-mini")

template_prompt1 = PromptTemplate(
    template="Generate a detailed report about {topic}?",
    input_variables=["topic"],
)

template_prompt2 = PromptTemplate(
    template="Summarize 5 interesting facts from the the provided report /n {text}",
    input_variables=["text"],
)

parser = StrOutputParser()

chain = template_prompt1 | model | parser | template_prompt2 | model | parser

result = chain.invoke({'topic': 'football'})

print(result)

# vizualize chains
# chain.get_graph().print_ascii()