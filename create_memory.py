import os
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Configuration
DATAPATH = "data/"
FAISS_DB_PATH = "vector_db/faiss_db"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Step 1: Load raw data from PDF(s) file
def load_pdf_data(file_path):
    """Load PDF documents from the specified directory."""
    try:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Data directory '{file_path}' does not exist.")
        
        loader = DirectoryLoader(file_path,
                                 glob="*.pdf",
                                loader_cls=PyPDFLoader)
        documents = loader.load()
        
        if not documents:
            raise ValueError(f"No PDF files found in '{file_path}'")
        
        print(f"✓ Loaded {len(documents)} documents from {file_path}")
        return documents
    except Exception as e:
        print(f"✗ Error loading PDF data: {e}")
        raise

# Step 2: Create chunks from text
def create_chunks(extracted_data):
    """Split documents into text chunks for embedding."""
    try:
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE,
                                                       chunk_overlap=CHUNK_OVERLAP)
        chunks = text_splitter.split_documents(extracted_data)
        print(f"✓ Created {len(chunks)} text chunks")
        return chunks
    except Exception as e:
        print(f"✗ Error creating chunks: {e}")
        raise

# Step 3: Create vector embeddings for each chunk
def get_embedding_model():
    """Initialize the embedding model."""
    try:
        embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        print(f"✓ Loaded embedding model: {EMBEDDING_MODEL}")
        return embeddings
    except Exception as e:
        print(f"✗ Error loading embedding model: {e}")
        raise

# Step 4: Store embeddings in a vector database (FAISS)
def create_vector_database(chunks, embeddings):
    """Create and save FAISS vector database."""
    try:
        # Create output directory if it doesn't exist
        os.makedirs(os.path.dirname(FAISS_DB_PATH), exist_ok=True)
        
        db = FAISS.from_documents(chunks, embeddings)
        db.save_local(FAISS_DB_PATH)
        print(f"✓ Vector database created and saved to {FAISS_DB_PATH}")
        return True
    except Exception as e:
        print(f"✗ Error creating vector database: {e}")
        raise

if __name__ == "__main__":
    try:
        print("=" * 50)
        print("Building Vector Database")
        print("=" * 50)
        
        # Step 1: Load PDF data
        documents = load_pdf_data(DATAPATH)
        
        # Step 2: Create chunks
        chunks = create_chunks(documents)
        
        # Step 3: Load embedding model
        embeddings = get_embedding_model()
        
        # Step 4: Create and save vector database
        create_vector_database(chunks, embeddings)
        
        print("=" * 50)
        print("✓ Vector database created successfully!")
        print("=" * 50)
        
    except Exception as e:
        print("=" * 50)
        print(f"✗ Failed to create vector database: {e}")
        print("=" * 50)
        exit(1)