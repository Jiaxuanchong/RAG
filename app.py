import os
from dotenv import load_dotenv
import chromadb
from openai import OpenAI
from chromadb.utils import embedding_functions

load_dotenv()

openai_key = os.getenv("OPENAI_API_KEY")

openai_ef = embedding_functions.OpenAIEmbeddingFunction(
    api_key=openai_key, model_name="text-embedding-3-small"
)

# Initialize the ChromaDB client with persistence

chroma_client = chromadb.PersistentClient(path="chroma_persistent_storage")
collection_name = "document_qa_collection"
collection = chroma_client.get_or_create_collection(
    name=collection_name, embedding_function=openai_ef
)

client = OpenAI(api_key=openai_key)

resp = client.chat.completions.create(
    model="gpt-4o",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is human life expectancy in the United States?"},
    ],
)

# Load documents from the directory
def load_document_from_directory(directory_path):
    print (f"=== Loading documents from directory ===: {directory_path}")
    documents = []
    for filename in os.listdir(directory_path):
        if filename.endswith(".txt"):
            with open(
                os.path.join(directory_path, filename)) as file:
                documents.append({"id": filename, "text": file.read()})
    return documents

# Function to split text into chunks
def split_text(text, chunk_size=1000, chunk_overlap=200):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - chunk_overlap
    return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]


directory_path = "./news_articles"
documents = load_document_from_directory(directory_path)

print(f"=== Total documents loaded: {len(documents)} ===")

# Split documemnts into chunks 
chunked_documents = []
for doc in documents:
    chunks = split_text(doc["text"])
    print(f"=== Splitting docs into chunks ===")
    for i, chunk in enumerate (chunks):
        chunked_documents.append({"id": f"{doc['id']}_chunk_{i}", "text": chunk})
        
# 