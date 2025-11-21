from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.runnables import RunnableParallel,RunnableBranch,RunnableLambda
from pydantic import BaseModel,Field
from typing import Literal


load_dotenv()

parser1=StrOutputParser()

llm=HuggingFaceEndpoint(
    repo_id="mistralai/Mistral-7B-Instruct-v0.2",
    task='text-generation'
)
model=ChatHuggingFace(llm=llm)

class Feedback(BaseModel):
    sentiment:Literal['positive','negative']=Field(description="give sentiment of the feedback")
parser=PydanticOutputParser(pydantic_object=Feedback)

prompt1=PromptTemplate(
    template="Analyze the sentiment of this feedback and respond with only one word —'positive' or 'negative'.\n {Feedback} {format_instructions}" ,
    input_variables=['Feedback'],
    partial_variables={'format_instructions':parser.get_format_instructions()}
)
prompt2=PromptTemplate(
    template=" give appropriate response for the positive sentiment {sentiment} " ,
    input_variables=['sentiment']
    )
prompt3=PromptTemplate(
    template=" give appropriate response for the negative sentiment {sentiment} " ,
    input_variables=['sentiment']
    )
branch_chain=RunnableBranch(
    (lambda x:x.sentiment=='positive',prompt2|model|parser1),
    (lambda x:x.sentiment=='negative',prompt3|model|parser1),
    RunnableLambda(lambda x:"could not find the sentiment")
)


clasiifier_chain=prompt1|model|parser
chain=clasiifier_chain|branch_chain
result=chain.invoke({'Feedback':'this is worst phone'})
print(result)