from langchain_openai import OpenAI
from dotenv import load_dotenv
load_dotenv()
model=OpenAI(model='gpt-3.5')
result =model.invoke("what is capital of karnataka?")
print(result)