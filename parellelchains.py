from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel

load_dotenv()

llm=HuggingFaceEndpoint(
    repo_id="mistralai/Mistral-7B-Instruct-v0.2",
    task="text-generation"
)
model1=ChatHuggingFace(llm=llm)

llm2=HuggingFaceEndpoint(
    repo_id="mistralai/Mistral-7B-Instruct-v0.2",
    task="text-generation"
)
model2=ChatHuggingFace(llm=llm2)

prompt1=PromptTemplate(
    template='write notes on the topic ->{topic}',
    input_variables=['topic']
)
prompt2=PromptTemplate(
    template='write question and answers on this topic ->{topic}',
    input_variables=['topic']
)
prompt3=PromptTemplate(
    template='merge this notes -> {notes} and quiz ->{quiz}',
    input_variables=['notes','quiz']
)
parser=StrOutputParser()

parellel_chains=RunnableParallel({
    'notes': prompt1 | model1| parser ,
    'quiz': prompt2 | model2 | parser
})
merge_chain= prompt3 | model1 | parser
chain=parellel_chains | merge_chain 
result= chain.invoke({'topic':'operating systems'})

chain.get_graph().print_ascii()