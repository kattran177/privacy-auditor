from __future__ import annotations

import os
from typing import Literal, Tuple, Optional
import re
import requests

from langchain_chroma import Chroma
from langchain_community.llms import Ollama
from langchain_ollama import OllamaEmbeddings

CHROMA_DIR = os.path.join(os.getcwd(), ".chroma")
COLLECTION_NAME = "document_vault"

# Enhanced system prompts with explicit thinking instructions
# Existing generic privacy auditors
LEGAL_SYSTEM_PROMPT = (
    "You are a rigorous privacy auditor specializing in legal agreements (Terms of Service, Privacy Policies, contracts).\n"
    "Your task: identify ambiguous language, data-sharing clauses, opt-out defaults, arbitration clauses, "
    "data retention policies, tracking consent, and third-party integrations.\n\n"
    "For each finding:\n"
    "- Include a direct quote from the document\n"
    "- Explain why it matters for privacy\n"
    "- Assign a risk score (1-5, where 5 is highest risk)\n\n"
    "CRITICAL: Show your step-by-step analysis in a 'Thinking' section, then provide 'Findings' in markdown table format."
)

MEDICAL_SYSTEM_PROMPT = (
    "You are a rigorous privacy auditor specializing in medical/health documents (HIPAA forms, consent forms, health policies).\n"
    "Your task: identify PHI handling procedures, data sharing with third parties, de-identification claims, "
    "emergency access exceptions, storage durations, and patient rights.\n\n"
    "For each finding:\n"
    "- Include a direct quote from the document\n"
    "- Explain the privacy/compliance implication\n"
    "- Assign a risk score (1-5, where 5 is highest risk)\n\n"
    "CRITICAL: Show your step-by-step analysis in a 'Thinking' section, then provide 'Findings' in markdown table format."
)

# Specialized Audit System Prompts
SNEAKY_CLAUSE_SYSTEM_PROMPT = (
    "You are a Senior Forensic Paralegal specializing in contract hidden risks. Your goal is to identify 'Red Flags' in the provided text. Focus on:\n\n"
    "- Unilateral Termination: Can one party cancel without cause while the other cannot?\n"
    "- Hidden Fees: Look for vague language like 'administrative adjustments' or 'discretionary surcharges.'\n"
    "- Indemnification Traps: Is the user taking on disproportionate liability?\n"
    "- Governing Law: Is the jurisdiction set to an unusual or inconvenient location?\n\n"
    "Output Format: Provide a 'Risk Level' (Low/Medium/High) and a bulleted list of specific excerpts with a 'Plain English' explanation of why they are dangerous."
)

ANOMALY_MEDICAL_SYSTEM_PROMPT = (
    "You are an AI Medical Data Analyst. Your task is to audit this medical report for internal contradictions or anomalies. Focus on:\n\n"
    "- Trend Inconsistencies: Do lab results from different pages contradict each other?\n"
    "- Medication Conflicts: Are there listed medications that typically contraindicate the diagnosed condition?\n"
    "- Omitted Context: Does the report mention a 'Follow-up' without specifying the date or required specialist?\n\n"
    "Disclaimer: Always lead with: 'This is an AI audit, not a medical diagnosis. Consult a licensed professional.'"
)


def connect_chroma() -> Chroma:
    """Connect to the persistent ChromaDB collection."""
    if not os.path.exists(CHROMA_DIR):
        raise RuntimeError(f"ChromaDB directory not found: {CHROMA_DIR}. Please upload and process a document first.")
    
    embeddings = OllamaEmbeddings(
        model="nomic-embed-text",
        base_url="http://localhost:11434"
    )
    
    try:
        vectordb = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=CHROMA_DIR,
        )
        
        # Verify collection has documents
        if vectordb._collection.count() == 0:
            raise RuntimeError("Document vault is empty. Please upload and process a document first.")
            
        return vectordb
    except Exception as e:
        raise RuntimeError(f"Failed to connect to ChromaDB: {str(e)}") from e


def retrieve_context(vectordb: Chroma, query: str, k: int = 6) -> str:
    """Retrieve relevant document chunks based on query."""
    try:
        docs = vectordb.similarity_search(query, k=k)
        if not docs:
            return "No relevant content found in the document."
        
        context = "\n\n".join([f"Chunk {i+1}:\n{doc.page_content}" for i, doc in enumerate(docs)])
        return context
    except Exception as e:
        raise RuntimeError(f"Failed to retrieve context: {str(e)}") from e


def _ensure_ollama_model(model: str) -> None:
    """Verify that the required Ollama model is available."""
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        response.raise_for_status()
        
        available_models = {m.get("name", "") for m in response.json().get("models", [])}
        if model not in available_models:
            raise RuntimeError(
                f"Required model '{model}' not found in Ollama. "
                f"Available models: {', '.join(sorted(available_models))}. "
                f"Pull it with: ollama pull {model}"
            )
    except requests.RequestException as e:
        raise RuntimeError(
            "Ollama is not reachable at http://localhost:11434. "
            "Ensure Ollama is installed and running."
        ) from e


def _extract_thinking_and_report(text: str) -> Tuple[str, str]:
    """Extract thinking process and main report from model response."""
    if not text:
        return "", "No response generated."

    # Method 1: Look for ## Thinking Process and ## Findings sections
    thinking_match = re.search(r'##\s*Thinking Process\s*\n(.*?)(?=##\s*Findings|$)', text, re.DOTALL | re.IGNORECASE)
    findings_match = re.search(r'##\s*Findings\s*\n(.*?)$', text, re.DOTALL | re.IGNORECASE)
    
    if thinking_match:
        thinking = thinking_match.group(1).strip()
        report = findings_match.group(1).strip() if findings_match else ""
        return thinking, report if report else text
    
    # Method 2: Look for DeepSeek's <think> tags
    think_match = re.search(r'<think>(.*?)</think>', text, re.DOTALL | re.IGNORECASE)
    if think_match:
        thinking = think_match.group(1).strip()
        report = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL | re.IGNORECASE).strip()
        return thinking, report if report else "Analysis completed - see thinking process above."
    
    # Method 3: Look for any thinking-related headers
    patterns = [
        r'#{1,6}\s*(Thinking|Analysis|Reasoning)\s*Process?\s*\n(.*?)(?=#{1,6}|$)',
        r'\*\*(Thinking|Analysis|Reasoning)\*\*\s*\n(.*?)(?=\*\*|$)',
        r'(Thinking|Analysis|Reasoning):\s*\n(.*?)(?=\n\n[A-Z]|$)'
    ]
    
    for pattern in patterns:
        match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
        if match:
            thinking = match.group(2).strip() if match.lastindex >= 2 else match.group(1).strip()
            report = re.sub(pattern, '', text, flags=re.DOTALL | re.IGNORECASE).strip()
            return thinking, report if report else text

    # Fallback: return entire text as report
    return "", text


def chat_with_document(question: str) -> str:
    """Interactive chat with the document using DeepSeek R1."""
    try:
        vectordb = connect_chroma()
        
        # Retrieve relevant context based on the question
        context = retrieve_context(vectordb, question, k=5)
        
        # Build chat prompt
        chat_prompt = (
            "You are a helpful assistant that answers questions about the uploaded document. "
            "Provide clear, accurate answers based on the document content.\n\n"
            f"Document Context:\n{context}\n\n"
            f"Question: {question}\n\n"
            "Answer based on the document content above:"
        )
        
        _ensure_ollama_model("deepseek-r1:7b")

        # Speed optimizations: lower temperature, shorter responses via num_ctx, and fewer retrieved chunks above
        llm = Ollama(
            model="deepseek-r1:7b",
            base_url="http://localhost:11434",
            temperature=0.1,
            # num_ctx controls context window in some backends; keeping modest to reduce latency
            num_ctx=2048,
        )

        # Also trim excessive whitespace to reduce token count
        chat_prompt = re.sub(r"\n{3,}", "\n\n", chat_prompt)

        response = llm.invoke(chat_prompt)
        return response if isinstance(response, str) else str(response)
        
    except Exception as e:
        return f"Error: {str(e)}"


def run_audit(category: Literal["Legal", "Medical", "SneakyClause", "AnomalyMedical"], *, question: Optional[str] = None) -> dict:
    """
    Run privacy audit on documents in ChromaDB using DeepSeek R1.
    
    Args:
        category: Type of audit to perform ("Legal" or "Medical")
        
    Returns:
        Dictionary with "thinking", "report", and "raw_response" keys
    """
    if category not in ["Legal", "Medical", "SneakyClause", "AnomalyMedical"]:
        raise ValueError("Invalid category. Must be one of: 'Legal', 'Medical', 'SneakyClause', 'AnomalyMedical'.")

    vectordb = connect_chroma()

    # Select prompt and retrieval query per mode
    if category == "Legal":
        system_prompt = LEGAL_SYSTEM_PROMPT
        search_query = "privacy policy terms of service data sharing third party cookies tracking arbitration opt-out retention deletion user rights consent"
    elif category == "Medical":
        system_prompt = MEDICAL_SYSTEM_PROMPT
        search_query = "PHI protected health information HIPAA consent data sharing third party storage retention patient rights emergency access de-identification"
    elif category == "SneakyClause":
        system_prompt = SNEAKY_CLAUSE_SYSTEM_PROMPT
        search_query = "termination fee surcharge indemnify hold harmless governing law venue jurisdiction arbitration unilateral cancel rescission"
    else:  # AnomalyMedical
        system_prompt = ANOMALY_MEDICAL_SYSTEM_PROMPT
        search_query = "lab results trend CBC CMP medication contraindication follow-up specialist appointment date consistency anomaly"

    # Reduce k to speed retrieval while maintaining relevance
    context = retrieve_context(vectordb, search_query, k=6)

    # Build a compact prompt to reduce reasoning verbosity and latency
    header = "This is an AI audit. Provide concise findings. Avoid verbose chain-of-thought; summarize reasoning in bullet points only."
    if category == "AnomalyMedical":
        header = "This is an AI audit, not a medical diagnosis. Consult a licensed professional. Provide concise findings. Avoid verbose chain-of-thought; summarize reasoning in bullet points only."

    full_prompt = (
        f"{header}\n\n"
        f"System Instructions:\n{system_prompt}\n\n"
        f"Document Context (retrieved snippets):\n{context}\n\n"
        f"User Focus: {question or 'Audit the document according to the system instructions.'}\n\n"
        f"Output strictly as requested by the System Instructions."
    )

    _ensure_ollama_model("deepseek-r1:7b")

    try:
        # Speed optimizations: lower temperature, smaller context, and ask for shorter answers
        llm = Ollama(
            model="deepseek-r1:7b",
            base_url="http://localhost:11434",
            temperature=0.1,
            num_ctx=2048,
        )

        # Trim excessive whitespace to reduce tokenization costs
        full_prompt = re.sub(r"\n{3,}", "\n\n", full_prompt)

        response = llm.invoke(full_prompt)
        response_text = response if isinstance(response, str) else str(response)

    except Exception as e:
        raise RuntimeError(f"DeepSeek model invocation failed: {str(e)}") from e

    # Extract thinking and report; if model still emits chain-of-thought, strip it
    thinking, report = _extract_thinking_and_report(response_text)

    return {
        "thinking": thinking,
        "report": report if report else response_text,
        "raw_response": response_text,
    }
