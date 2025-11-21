from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
load_dotenv()
# Create the underlying Hugging Face endpoint for the chat model
llm = HuggingFaceEndpoint(
    repo_id="HuggingFaceH4/zephyr-7b-beta",   # ✅ chat-supported model
    task="conversational"                     # ✅ correct task type
)

# Wrap it as a LangChain Chat model
model = ChatHuggingFace(llm=llm)

# Run a simple query
result = model.invoke("What is the capital city of India?")
print(result.content)
