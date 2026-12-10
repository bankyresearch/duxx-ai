# RAG

`duxx_ai.rag` contains document loaders, text splitters, embedders,
vector stores, retrievers and the contextual-retrieval pipeline.

!!! warning "Experimental"
    `rag` is **Experimental** and has no automated tests in the
    repository. Many classes are thin adapters that need a third-party
    package or API key. Some are placeholders: embedders created by
    `_embedder_stub` fall back to the hash-based `LocalEmbedder`, vector
    stores created by `_vector_store_stub` keep data in memory, and
    retrievers created by `_retriever_stub` always return an empty list.
    The [RAG guide](../guides/rag.md#what-is-real-and-what-is-a-placeholder)
    lists which is which.

The placeholder classes are module-level assignments
(`XyzRetriever = _retriever_stub(...)`), so they appear below as
attributes rather than classes.

Guide: [RAG](../guides/rag.md).

::: duxx_ai.rag.loaders
    options:
      show_root_full_path: true

::: duxx_ai.rag.splitters
    options:
      show_root_full_path: true

::: duxx_ai.rag.embeddings
    options:
      show_root_full_path: true

::: duxx_ai.rag.vectorstore
    options:
      show_root_full_path: true

::: duxx_ai.rag.retriever
    options:
      show_root_full_path: true

::: duxx_ai.rag.contextual
    options:
      show_root_full_path: true
