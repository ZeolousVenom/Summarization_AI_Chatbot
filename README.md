# 📘 Summarization AI Chatbot

A **Streamlit-based AI Chatbot** that can **summarize and answer questions** about uploaded PDF, Word, and text documents.  
It integrates **Ollama LLM, LangChain, NLTK, and OpenCV** to provide intelligent document insights.

---

## 🚀 Features
- 📄 Upload **PDF/Word/Text** files
- 🧠 **Summarize** long documents into concise insights
- ❓ **Ask questions** and get context-aware answers
- 🔍 NLP-powered **text analysis** (tokenization, frequency, etc.)
- 🎨 Simple and interactive **Streamlit UI**

---

## 🛠️ Tech Stack
- **[Streamlit](https://streamlit.io/)** → Interactive UI
- **[Ollama](https://ollama.ai/)** → Large Language Model (Gemma/others)
- **[LangChain](https://www.langchain.com/)** → Orchestration & RAG
- **[NLTK](https://www.nltk.org/)** → Text processing & NLP
- **[OpenCV](https://opencv.org/)** → (Optional) Document image handling

---

## 📂 Project Structure
│── app.py # Main Streamlit app
│── requirements.txt # Dependencies
│── utils/
│ ├── text_utils.py # NLP helper functions
│ ├── doc_parser.py # Document parsing (PDF/Word)
│── README.md

##
---

## ⚡ Installation & Setup

1️⃣ Clone the repository
bash
git clone https://github.com/<your-username>/Summarization_AI_Chatbot.git
cd Summarization_AI_Chatbot

python -m venv venv
source venv/bin/activate   # (Linux/Mac)
venv\Scripts\activate      # (Windows)

## pip install -r requirements.txt

## streamlit run app.py

## Screenshots
<img width="1366" height="722" alt="Screenshot 1" src="https://github.com/user-attachments/assets/9a1167ad-4520-4ef5-be45-15936088b022" />
<img width="1366" height="768" alt="Screenshot 2" src="https://github.com/user-attachments/assets/c1cd28a0-047c-4f92-997c-3688b72595c8" />
<img width="1366" height="768" alt="Screenshot 3" src="https://github.com/user-attachments/assets/fc3a1fce-e517-4b17-b03a-1f3a9cbd37b0" />
<img width="913" height="390" alt="Screenshot 4" src="https://github.com/user-attachments/assets/68b3c10b-b18c-43ce-bb92-b977e7b0bad7" />

