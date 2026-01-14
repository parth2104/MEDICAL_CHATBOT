from langchain_huggingface import HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from prompt.promp import prompt
from langchain_community.vectorstores import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
import os

hf_token=os.environ.get("HF_token")
model="mistralai/Mistral-7B-Instruct-v0.3"
DB_Chroma_path=r"vectordb\chromaDB"


def hugging_face_llm(model):
    llm=HuggingFaceEndpoint(
        repo_id=model,
        temperature=0.5,
        max_new_tokens=512,
        huggingfacehub_api_token=hf_token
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


answer=rag_chain.invoke("what is this project about it? tell me!")
print(answer)

