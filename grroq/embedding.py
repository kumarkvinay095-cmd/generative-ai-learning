from pdf_tool import load_pdf
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings


# Load PDF
text = load_pdf("practice questions basic.pdf")


# Split PDF text into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = splitter.create_documents([text])


# Create Hugging Face Embedding Model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# Convert first chunk into embedding vector
vector = embeddings.embed_query(
    chunks[0].page_content
)


print("Embedding Created Successfully")
print("Vector Length:", len(vector))
print("First 10 Values:", vector[:10])