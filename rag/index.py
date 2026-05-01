from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader

pdf_path = Path(__file__).parent/ "nodejs.pdf"

# load this in python program 
loader = PyPDFLoader(file_path = pdf_path)

docs = loader.load()

