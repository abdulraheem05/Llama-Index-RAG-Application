# 📚 Local LlamaIndex RAG Chatbot: Document Q&A (No Cloud API)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![LlamaIndex](https://img.shields.io/badge/LlamaIndex-RAG-purple)
![LLM](https://img.shields.io/badge/LLM-Mistral%207B%20(Local)-orange)
![Status](https://img.shields.io/badge/Status-Active-success)

## 📄 Overview
This project implements a **Retrieval-Augmented Generation (RAG)** system designed for private document querying (like a company handbook or personal notes).

The application is built entirely on the **LlamaIndex** framework and runs using a local LLM server (LM Studio). It serves as a proof-of-concept for deploying RAG pipelines on private, non-cloud infrastructure.

## ⚡ Features
- **Local RAG Pipeline:** All processing (indexing, retrieval, and generation) occurs entirely on the local machine.
- **Privacy:** Uses a local LLM (Mistral 7B) running via LM Studio, ensuring zero data transmission to external APIs.
- **Efficient Indexing:** Implements persistent vector storage to avoid re-embedding documents on every script run.
- **Open-Source Embeddings:** Utilizes the high-quality, local HuggingFace BGE model for vector creation.

## 🛠️ Tech Stack
- **Retrieval & Framework:** LlamaIndex Core
- **LLM Engine:** OpenAILike wrapper (connecting to LM Studio)
- **Embeddings:** HuggingFace (`BAAI/bge-small-en-v1.5`)
- **LLM:** Mistral-7B (GGUF)
