import streamlit as st
import fitz  # PyMuPDF
import docx as docx_lib
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.llms import Ollama
from langchain.chains import RetrievalQA
from transformers import pipeline, AutoTokenizer
from typing import Tuple
import logging

# -----------------------------
# Configuration
# -----------------------------
MAX_TOKENS = 1024  # Conservative limit for BART models
SUMMARY_MAX_LENGTH = 300
SUMMARY_MIN_LENGTH = 30

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# -----------------------------
# Utils: Read Document Content
# -----------------------------
def read_pdf(file) -> str:
    """Extract text from PDF file with error handling."""
    try:
        doc = fitz.open(stream=file.read(), filetype="pdf")
        text = "\n".join(page.get_text() for page in doc)
        if not text.strip():
            raise ValueError("PDF appears to be empty or contains no extractable text")
        return text
    except Exception as e:
        logger.error(f"PDF reading failed: {str(e)}")
        st.error("Failed to read PDF file. Please ensure it's a valid PDF.")
        raise

def read_docx(file) -> str:
    """Extract text from DOCX file with error handling."""
    try:
        document = docx_lib.Document(file)
        text = "\n".join([para.text for para in document.paragraphs])
        if not text.strip():
            raise ValueError("DOCX appears to be empty")
        return text
    except Exception as e:
        logger.error(f"DOCX reading failed: {str(e)}")
        st.error("Failed to read DOCX file. Please ensure it's a valid document.")
        raise

# -----------------------------
# Summarization (Token-aware)
# -----------------------------
@st.cache_resource
def load_summarizer() -> Tuple[pipeline, AutoTokenizer]:
    """Load and cache the summarization pipeline and tokenizer."""
    model_name = "facebook/bart-large-cnn"
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        summarizer = pipeline(
            "summarization",
            model=model_name,
            tokenizer=tokenizer,
            device="cuda" if torch.cuda.is_available() else "cpu"
        )
        return summarizer, tokenizer
    except Exception as e:
        logger.error(f"Failed to load summarizer: {str(e)}")
        st.error("Failed to initialize summarization model. Please check your internet connection or model availability.")
        raise

def chunk_text(text: str, tokenizer: AutoTokenizer, max_tokens: int = MAX_TOKENS) -> list:
    """Split text into chunks respecting token boundaries."""
    try:
        # First split by paragraphs to maintain context
        paragraphs = [p for p in text.split('\n') if p.strip()]
        current_chunk = []
        current_length = 0
        chunks = []

        for para in paragraphs:
            para_tokens = tokenizer(para, return_tensors="pt")["input_ids"]
            para_length = para_tokens.shape[1]
            
            if para_length > max_tokens:
                # Handle very long paragraphs with recursive splitting
                words = para.split()
                sub_para = []
                sub_length = 0
                
                for word in words:
                    word_tokens = tokenizer(word, return_tensors="pt")["input_ids"]
                    word_length = word_tokens.shape[1]
                    
                    if sub_length + word_length > max_tokens:
                        chunks.append(" ".join(sub_para))
                        sub_para = [word]
                        sub_length = word_length
                    else:
                        sub_para.append(word)
                        sub_length += word_length
                
                if sub_para:
                    chunks.append(" ".join(sub_para))
            else:
                if current_length + para_length > max_tokens:
                    chunks.append("\n".join(current_chunk))
                    current_chunk = [para]
                    current_length = para_length
                else:
                    current_chunk.append(para)
                    current_length += para_length
        
        if current_chunk:
            chunks.append("\n".join(current_chunk))

        return chunks
    except Exception as e:
        logger.error(f"Text chunking failed: {str(e)}")
        raise

def summarize_text(text: str, summarizer_tuple: Tuple[pipeline, AutoTokenizer]) -> str:
    """Generate summary with progress tracking and error handling."""
    summarizer, tokenizer = summarizer_tuple
    try:
        text_chunks = chunk_text(text, tokenizer)
        if not text_chunks:
            return "No meaningful content to summarize."
        
        summary_parts = []
        progress_bar = st.progress(0)
        
        for i, chunk in enumerate(text_chunks):
            progress = (i + 1) / len(text_chunks)
            progress_bar.progress(min(progress, 1.0))
            
            try:
                res = summarizer(
                    chunk,
                    max_length=SUMMARY_MAX_LENGTH,
                    min_length=SUMMARY_MIN_LENGTH,
                    do_sample=False,
                    truncation=True
                )
                summary_parts.append(res[0]['summary_text'].strip())
            except Exception as chunk_error:
                logger.warning(f"Failed to summarize chunk {i}: {str(chunk_error)}")
                # Fallback: use first 300 characters if summarization fails
                summary_parts.append(chunk[:300] + "... [truncated]")
        
        progress_bar.empty()
        return " ".join(summary_parts)
    except Exception as e:
        logger.error(f"Summarization failed: {str(e)}")
        st.error("Failed to generate summary. The document might be too complex or contain unsupported content.")
        return "Summary unavailable."

# -----------------------------
# Embedding & Vector Store
# -----------------------------
@st.cache_resource
def get_embedder():
    """Get cached embedding model."""
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cuda' if torch.cuda.is_available() else 'cpu'}
    )

def create_vector_store(text: str, embedder) -> FAISS:
    """Create vector store with proper text splitting."""
    try:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=100,
            length_function=len,
            is_separator_regex=False
        )
        docs = splitter.create_documents([text])
        if not docs:
            raise ValueError("No documents created after text splitting")
        return FAISS.from_documents(docs, embedder)
    except Exception as e:
        logger.error(f"Vector store creation failed: {str(e)}")
        st.error("Failed to process document for Q&A. The text might be too short or malformed.")
        raise

# -----------------------------
# RAG QA Chain
# -----------------------------
def build_qa_chain(vectordb: FAISS) -> RetrievalQA:
    """Build QA chain with fallback options."""
    try:
        retriever = vectordb.as_retriever(
            search_type="mmr",  # Maximal Marginal Relevance for better diversity
            search_kwargs={"k": 5}
        )
        llm = Ollama(
            model="gemma3:1b",
            temperature=0.3,  # More deterministic answers
            top_p=0.9
        )
        return RetrievalQA.from_chain_type(
            llm=llm,
            retriever=retriever,
            chain_type="stuff",
            return_source_documents=True
        )
    except Exception as e:
        logger.error(f"QA chain setup failed: {str(e)}")
        st.error("Failed to initialize Q&A system. Please ensure Ollama is running with the correct model.")
        raise

# -----------------------------
# Streamlit UI
# -----------------------------
def initialize_session_state():
    """Initialize all session state variables."""
    defaults = {
        "chat_history": [],
        "summary": None,
        "qa_chain": None,
        "document_text": None,
        "processing_done": False
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

def render_chat_message(role: str, content: str):
    """Render chat message with appropriate styling."""
    with st.chat_message(role):
        st.markdown(content)
        if role == "assistant":
            st.caption("Generated by AI")

def main():
    st.set_page_config(
        page_title="📚 AI Document Assistant",
        page_icon="📚",
        layout="wide"
    )
    
    st.markdown("""
        <style>
            .stChatInput {position: fixed; bottom: 2rem;}
            .stChatMessage {padding: 1rem;}
        </style>
    """, unsafe_allow_html=True)
    
    st.title("📚 AI Document Assistant")
    st.caption("Upload a document to get a summary and chat with its content")
    
    initialize_session_state()
    
    with st.sidebar:
        st.header("📤 Document Upload")
        uploaded_file = st.file_uploader(
            "Choose a PDF or DOCX file",
            type=["pdf", "docx"],
            accept_multiple_files=False,
            key="file_uploader"
        )
        
        if st.button("Clear Chat History"):
            st.session_state.chat_history = []
            st.rerun()
    
    # Document processing pipeline
    if uploaded_file and not st.session_state.processing_done:
        try:
            with st.status("Processing document...", expanded=True) as status:
                # Read document
                st.write("📖 Reading document...")
                file_type = uploaded_file.name.split(".")[-1].lower()
                text = read_pdf(uploaded_file) if file_type == "pdf" else read_docx(uploaded_file)
                st.session_state.document_text = text
                
                # Summarize
                st.write("📝 Generating summary...")
                summarizer_tuple = load_summarizer()
                st.session_state.summary = summarize_text(text, summarizer_tuple)
                
                # Setup QA
                st.write("🔍 Preparing Q&A system...")
                embedder = get_embedder()
                vectordb = create_vector_store(text, embedder)
                st.session_state.qa_chain = build_qa_chain(vectordb)
                
                status.update(label="Processing complete!", state="complete", expanded=False)
                st.session_state.processing_done = True
                st.rerun()
        except Exception as e:
            st.error(f"Document processing failed: {str(e)}")
            st.session_state.processing_done = False
    
    # Display summary if available
    if st.session_state.summary:
        with st.expander("📄 Document Summary", expanded=True):
            st.write(st.session_state.summary)
        
        st.divider()
        st.subheader("💬 Chat with Document")
        
        # Display chat history
        for role, message in st.session_state.chat_history:
            render_chat_message(role, message)
        
        # Chat input
        if prompt := st.chat_input("Ask something about the document..."):
            if st.session_state.qa_chain:
                st.session_state.chat_history.append(("user", prompt))
                render_chat_message("user", prompt)
                
                with st.spinner("🤖 Thinking..."):
                    try:
                        result = st.session_state.qa_chain({"query": prompt})
                        answer = result["result"]
                        sources = result.get("source_documents", [])
                        
                        if sources:
                            answer += "\n\n**Sources:**\n"
                            for i, doc in enumerate(sources[:3]):  # Show top 3 sources
                                answer += f"{i+1}. Page {doc.metadata.get('page', '?')}: {doc.page_content[:150]}...\n"
                        
                        st.session_state.chat_history.append(("assistant", answer))
                        render_chat_message("assistant", answer)
                    except Exception as e:
                        error_msg = "Sorry, I encountered an error processing your question."
                        logger.error(f"QA failed: {str(e)}")
                        st.session_state.chat_history.append(("assistant", error_msg))
                        render_chat_message("assistant", error_msg)
            else:
                st.warning("Q&A system not ready. Please wait for document processing to complete.")

if __name__ == "__main__":
    import torch  # Moved here to avoid circular imports
    main()