from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from dotenv import load_dotenv
import streamlit as st
from langchain_core.prompts import PromptTemplate

load_dotenv()

st.header('Summarizer')
company_input =st.selectbox("Slect topic",["TCS","Infosys"])
length_input=st.selectbox("select length",["short","long"])
llm=HuggingFaceEndpoint(
    repo_id="katanemo/Arch-Router-1.5B"
)


if st.button('summarize'):
    model=ChatHuggingFace(llm=llm)
    result=model.invoke("hi")
    st.write(result.content)
