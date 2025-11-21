from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from dotenv import load_dotenv
from typing import TypedDict

load_dotenv()
llm=HuggingFaceEndpoint(
    repo_id='katanemo/Arch-Router-1.5B'
)
model=ChatHuggingFace(llm=llm)
class Review(TypedDict):
    summary:str
    sentiment:str
structured_model=model.with_structured_output(Review)    

result=structured_model.invoke("""not ok""")
print(result['summary'])