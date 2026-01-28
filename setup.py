from setuptools import setup, find_packages

setup(
    name="PrivacyAuditor",
    version="0.1.0",
    description="Privacy-First Document Auditor using Streamlit, LangChain, ChromaDB, and Ollama (DeepSeek R1 + nomic-embed-text)",
    packages=find_packages(exclude=("tests", "docs")),
    install_requires=[
        "streamlit>=1.32.0",
        "langchain>=0.2.11",
        "langchain-community>=0.2.10",
        "langchain-text-splitters>=0.2.0",
        "langchain-chroma>=0.1.0",
        "langchain-ollama>=0.1.0",
        "pypdf>=4.2.0",
        "chromadb>=0.5.0",
        "requests>=2.31.0",
        "python-dotenv>=1.0.1",
    ],
    python_requires=">=3.9",
)