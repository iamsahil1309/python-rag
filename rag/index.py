from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore

pdf_path = Path(__file__).parent/ "nodejs.pdf"

# load this in python program 
loader = PyPDFLoader(file_path = pdf_path)

docs = loader.load()

# split doc in smaller chunks 

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 400
)

chunks = text_splitter.split_documents(documents=docs)

# vector embeddings  
embedding_model = OpenAIEmbeddings(
    model="gemini-embedding-2-preview",
    api_key="AIzaSyDcFUrWXdY2GRiRWTL11t80CqzmCaIye5M",
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    check_embedding_ctx_length=False,
)

vector_store = QdrantVectorStore.from_documents(
    documents= chunks,
    embedding= embedding_model,
    url = "http://localhost:6333",
    collection_name = "learning_Rag"
)

print("indexing of document done...")