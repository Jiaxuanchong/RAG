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
        
# Function to generate embeddings using openai OpenAI API
def get_openai_emnbedding(text):
    response = client.embeddings.create(input=text,model="text-embedding-3-small")
    embedding = response.data[0].embedding
    print("=== Generated embeddings... ===")
    return embedding

for doc in chunked_documents:
    print(f"=== Generating embeddings... ===")
    doc["embedding"] = get_openai_emnbedding(doc["text"])
    
# print (doc["embedding"])

# Upsert documents into ChromaDB collection
for doc in chunked_documents:
    print(f"=== Upserting documents into ChromaDB collection ===")
    collection.upsert(
        ids=[doc["id"]],
        documents=[doc["text"]],
        embeddings=[doc["embedding"]],
        
    )
    
# Function to query documents
def query_documents(question, n_results=2):
    query_embedding = get_openai_emnbedding(question)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results
    )
    # Extract the relevant chunks
    relevant_chunks = [doc for sublist in results["documents"] for doc in sublist]
    print  (f"=== Returning relevant chunks ===")
    return relevant_chunks
    
    
# Function to generate a response from openAI
def generate_response(question, relevant_chunks):
    context = "\n\n".join(relevant_chunks)
    prompt = (f"You are an assistant for question-answering tasks. UUse the following pieces of retrieved context "
              "to answer the question. If you don't know the answer, just say that you don't know. Use three sentences maximum and keep the answer concise.\n\nQuestion: {question}\n\nContext: {context}\n\nAnswer:")
    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": question},
        ],
    )
    answer = response.choices[0].message
    return answer


# Example query
# query_documents("tell me about AI replacing TV writes strike.")
# Example query and response generation
question = "Tell me about databricks."
relevant_chunks = query_documents(question)
answer = generate_response(question, relevant_chunks)


print(answer)

