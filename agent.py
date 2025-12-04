import argparse
from llama_index.core import Settings, load_index_from_storage, VectorStoreIndex
from llama_index.core.chat_engine import ContextChatEngine
from llama_index.embeddings.huggingface import HuggingFaceEmbedding 
from llama_index.llms.openai_like import OpenAILike
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.readers import SimpleDirectoryReader
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.storage import StorageContext
import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs_dir", type=str, default="./handbook", help="Directory with document")
    parser.add_argument("--persist_dir", type=str, default="./handbook_index", help="Serialized vector stor")
    args = parser.parse_args()

    print("Using data directory {args.docs_dir}")
    print("Using vector store {args.persist_dir}")

    embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")

    llm = OpenAILike(
        model= "local",
        api_base = "http://192.168.1.6:1234/v1",
        is_chat_model = True,
        temperature = 0.6
        )

    Settings.llm = llm
    Settings.embed_model = embed_model
    Settings.chunk_size = 512
    Settings.chunk_overlap = 64

    vector_store = None

    if os.path.exists(args.persist_dir):
        print("Reading vectir store")

        storage_context = StorageContext.from_defaults(
            persist_dir = args.persist_dir
        )

        vector_store = load_index_from_storage(
            storage_context = storage_context
        )
        print("Done!")

    else:
        print("Reading doc")
        documents = SimpleDirectoryReader(args.docs_dir).load_data()
        vector_store = VectorStoreIndex.from_documents(documents)

        os.mkdir(args.persist_dir)
        vector_store.storage_context.persist(persist_dir = args.persist_dir)
        vector_store
        print("Done!")

    retriever = VectorIndexRetriever(vector_store)
    query_engine = RetrieverQueryEngine.from_args(
        retriever = retriever
    )

    chat_engine = ContextChatEngine.from_defaults(
        retriever = retriever,
        query_engine = query_engine,
        verbose = False
    )

    chat_engine.chat_repl()

if __name__ == "__main__":
    main()























        
