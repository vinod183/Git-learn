from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from dotenv import load_dotenv
import streamlit as st

load_dotenv()

st.header('Summarizer')
user_input =st.text_input('enter')
llm=HuggingFaceEndpoint(
    repo_id="katanemo/Arch-Router-1.5B"
)

if st.button('summarize'):
    model=ChatHuggingFace(llm=llm)
    result=model.invoke(user_input)
    st.write(result.content)
