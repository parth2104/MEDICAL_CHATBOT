from langchain_community.document_loaders import PyPDFLoader,DirectoryLoader
from langchain_community.vectorstores import Chroma
from langchain_huggingface.embeddings  import HuggingFaceEmbeddings
from langchain_classic.text_splitter import RecursiveCharacterTextSplitter


Data="Data/"

def get_data(data):
    load_data=DirectoryLoader(data,
                              glob="*.pdf",
                              loader_cls=PyPDFLoader)
    document=load_data.load()
    return document

loded_document=get_data(Data)
print(f"Total PDF pages are:{len(loded_document)}")


def chunk_creater(expected_data):

    splitter=RecursiveCharacterTextSplitter(chunk_size=1000,
                                            chunk_overlap=100)
    chunk=splitter.split_documents(expected_data)
    return chunk

total_chunks=chunk_creater(loded_document)

print(f"Total chunks: {len(total_chunks)}")

def get_embeding_model():
    model=HuggingFaceEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2")

    return model

embedding_model=get_embeding_model()

vectorstore_data_path="vectordb/chromaDB"

db=Chroma.from_documents(total_chunks,embedding_model,persist_directory=vectorstore_data_path)
