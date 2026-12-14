from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate

# 1. Load the PDF
print("Loading PDF...")
loader = PyPDFLoader("astrology.pdf")
document = loader.load()

# 2. Split the text
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = text_splitter.split_documents(document)

# 3. Initialize Embedding Model
print("Initializing Hugging Face embedding model...")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# 4. Create Vector Store
# ... (Steps 1-3 remain the same) ...

# 4. Create or Load Vector Store with Persistence
print("Setting up ChromaDB vector store...")
vector_store = Chroma.from_documents(
    documents=chunks, 
    embedding=embeddings,
    persist_directory="./chroma_db" # Saves to disk so you don't re-embed next run
)

# 5. Semantic Search (Retrieval)
query = "What does Surya (Sun) represent? Karakas, soul, and significations."
retrieved_docs = vector_store.similarity_search(query, k=5)
context_text = "\n\n".join([doc.page_content for doc in retrieved_docs])

# 6. Generation using LCEL
print("\nConnecting to local Qwen model via Ollama...")
llm = OllamaLLM(model="qwen2.5-coder:7b")

prompt = PromptTemplate.from_template("""
You are an expert in Vedic astrology. Answer the user's question using ONLY the provided context below.
If the answer is not in the context, just say "I don't know based on the provided text." Do not make up information.

Context:
{context}

Question: {question}

Answer:
""")

# Create an LCEL chain
chain = prompt | llm 

print("Generating answer (this might take a few seconds on your M1 Max)...")
# Invoke the chain directly with the variables
answer = chain.invoke({
    "context": context_text, 
    "question": query
})

print("\n=== 🤖 FINAL RAG ANSWER ===")
print(answer)
