from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from prompt.promp import prompt
from langchain_community.vectorstores import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
import os
from dotenv import load_dotenv
load_dotenv()

hf_token=os.environ.get("HF_token")
model="gpt-5-mini-2025-08-07"
DB_Chroma_path=r"vectordb\chromaDB"


def hugging_face_llm(llm):
    llm=ChatOpenAI(
        model="gpt-5-mini-2025-08-07",
        api_key=os.getenv("openai_api_key"),
        openai_api_base=os.getenv("endpoint")
    )
    return llm 

llm= hugging_face_llm(model)

Prompt = PromptTemplate(
    template=prompt(),
    input_variables=["context", "question"]
)

embedding_model=HuggingFaceEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2")
db = Chroma(
    persist_directory=DB_Chroma_path,
    embedding_function=embedding_model
)

retriever=db.as_retriever(
    search_type="similarity",
    search_kwargs={"k":4}
)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {
        "context": retriever | RunnableLambda(format_docs),
        "question": RunnablePassthrough()
    }
    | Prompt
    | llm
    | StrOutputParser()
)


answer=rag_chain.invoke("who is the best football player in the world?")
print(answer)

