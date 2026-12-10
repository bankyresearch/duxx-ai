# RAG

`duxx_ai.rag` gives you the pieces of a retrieval-augmented generation
pipeline:

```mermaid
flowchart LR
    L[Loader] --> S[Splitter] --> E[Embedder] --> V[Vector store]
    Q[Query] --> R[Retriever]
    V --> R
    S --> K[Keyword / BM25 index] --> R
    R --> A[Agent prompt]
```

Every stage has a small base class (`DocumentLoader`, `TextSplitter`,
`Embedder`, `VectorStore`, `Retriever`) and many implementations.

!!! warning "Experimental"
    `rag` is **Experimental** and has no automated tests in the
    repository. The dependency-free core (text loaders, splitters,
    `LocalEmbedder`, `InMemoryVectorStore`, keyword, BM25 and hybrid
    retrieval) is small and easy to check. The third-party adapters are
    thin wrappers that have not been tested against those services, and
    a large number of classes are **placeholders** (see
    [What is real and what is a placeholder](#what-is-real-and-what-is-a-placeholder)).
    Check the class you plan to use before relying on it.

## Install

The core needs nothing beyond `pip install duxx-ai`. Adapters import
their client library when they are used; install it yourself. The
`[tools]` extra adds `pdfplumber` (used by `PDFLoader`); there is no
`[rag]` extra.

## A complete pipeline

This runs without network access or API keys:

```python
from duxx_ai.rag import (
    HybridRetriever,
    InMemoryVectorStore,
    KeywordRetriever,
    LocalEmbedder,
    RecursiveSplitter,
    TextLoader,
    VectorRetriever,
)
from duxx_ai.rag.retriever import BM25Retriever

docs = TextLoader("handbook.txt").load()
for i, d in enumerate(docs):
    d.doc_id = f"handbook-{i}"          # see "Document ids" below

chunks = RecursiveSplitter(chunk_size=500, chunk_overlap=50).split_many(docs)

embedder = LocalEmbedder(dimension=384)  # test-only; see Embedders
store = InMemoryVectorStore(embedder)
store.add(chunks)

hybrid = HybridRetriever(VectorRetriever(store), KeywordRetriever(chunks))
for doc in hybrid.retrieve("how long do refunds take", top_k=3):
    print(doc.doc_id, doc.content[:80])

bm25 = BM25Retriever(chunks)
top = bm25.retrieve("international shipping", top_k=3)
```

To use the results, put the chunk text into your agent's prompt, or wrap
the retriever in a tool (see [Tools](tools.md)).

### Document ids

`Document` has `content`, `metadata`, `doc_id` and `source`. The file
loaders leave `doc_id` empty, and splitters build chunk ids from the
parent id (`f"{doc_id}_chunk_{n}"`). If you load several files without
setting `doc_id`, chunks from different files get the same ids
(`_chunk_0`, `_chunk_1`, ...). `HybridRetriever` and the contextual
pipeline use the id to merge results, so duplicate ids make different
chunks collapse into one. Set `doc_id` on each loaded document before
splitting, as in the example.

`RecursiveSplitter` gives a chunk that fits without further splitting
the id `f"{doc_id}_chunk"` (no number), so a short document produces a
single chunk with that id.

## Loaders

All loaders return `list[Document]` from `load()`; `lazy_load()` yields
the same documents one by one.

**No extra packages needed:**

| Class | Constructor | Notes |
|---|---|---|
| `TextLoader` | `path, encoding="utf-8"` | One document per file. |
| `CSVLoader` | `path, content_columns=None, encoding="utf-8"` | One document per row. |
| `JSONLLoader` | `path, content_key="text"` | One document per line. |
| `JSONLoader` | `path, content_key="", jq_schema=""` | |
| `MarkdownLoader` | `path, split_by_headers=True` | Splits into sections at headers. |
| `HTMLLoader` | `path` | Extracts text. |
| `XMLLoader` | `path, text_tags=None` | |
| `EmailLoader` | `path` | `.eml` files. |
| `DirectoryLoader` | `directory, glob="**/*", extensions=None` | Uses the loaders above for `.txt`, `.csv`, `.jsonl`, `.md`, `.html`, `.htm`; other files are skipped. |
| `TelegramLoader`, `WhatsAppLoader`, `FacebookChatLoader`, `RoamLoader` | `path` | Chat or note exports. |

**HTTP APIs (use `httpx`, already a dependency; most need a token):**

| Class | Constructor | Credential |
|---|---|---|
| `WebLoader` | `url` | |
| `RecursiveURLLoader` | `url, max_depth=2, max_pages=50` | |
| `SitemapLoader` | `url, max_pages=50, extensions=None` | |
| `RSSLoader` | `url, max_items=20` | |
| `WikipediaLoader` | `query, max_results=3, lang="en"` | |
| `ArxivLoader` | `query, max_results=5` | |
| `HackerNewsLoader` | `story_type="top", limit=10` | |
| `RedditLoader` | `subreddit="", url="", limit=10` | |
| `GitHubLoader` | `repo, path="", branch="main", token="", extensions=None` | `GITHUB_TOKEN` (optional for public repos) |
| `GitLabLoader` | `project_id, path="", branch="main", token="", extensions=None` | `GITLAB_TOKEN` |
| `NotionLoader` | `page_ids=None, database_id="", token=""` | `NOTION_TOKEN` |
| `ConfluenceLoader` | `space_key="", page_ids=None, url="", token=""` | `CONFLUENCE_URL`, `CONFLUENCE_TOKEN` |
| `JiraLoader` | `jql="", url="", token="", email=""` | `JIRA_URL`, `JIRA_TOKEN` |
| `SlackLoader` | `channel_id, limit=100, token=""` | `SLACK_BOT_TOKEN` |
| `DiscordLoader` | `channel_id, limit=100, token=""` | `DISCORD_BOT_TOKEN` |
| `TwitterLoader` | `query="", user_id="", max_results=10, token=""` | `TWITTER_BEARER_TOKEN` |
| `MastodonLoader` | `instance_url, account_id="", access_token="", limit=40` | `MASTODON_ACCESS_TOKEN` |
| `TrelloLoader` | `board_id, api_key="", token=""` | `TRELLO_API_KEY`, `TRELLO_TOKEN` |
| `LinearLoader` | `team_key="", api_key=""` | `LINEAR_API_KEY` |
| `AirtableLoader` | `base_id, table_name, api_key=""` | `AIRTABLE_API_KEY` |
| `AsanaLoader` | `project_gid, token=""` | `ASANA_ACCESS_TOKEN` |
| `MondayLoader` | `board_id, api_key=""` | `MONDAY_API_KEY` |
| `ClickUpLoader` | `list_id, api_key=""` | `CLICKUP_API_KEY` |
| `QuipLoader` | `document_ids, token=""` | `QUIP_ACCESS_TOKEN` |
| `FigmaLoader` | `file_key, token=""` | `FIGMA_ACCESS_TOKEN` |
| `OneDriveLoader` | `file_ids, token=""` | `ONEDRIVE_ACCESS_TOKEN` |
| `SharePointLoader` | `site_id, drive_id="", folder_path="", token=""` | `SHAREPOINT_ACCESS_TOKEN` |
| `FirecrawlLoader` | `url, mode="scrape", api_key=""` | `FIRECRAWL_API_KEY` |
| `ApifyLoader` | `dataset_id, token=""` | `APIFY_API_TOKEN` |
| `HyperBrowserLoader` | `url, api_key=""` | `HYPERBROWSER_API_KEY` |
| `AgentQLLoader` | `url, query="", api_key=""` | `AGENTQL_API_KEY` |
| `SpiderLoader` | `url, api_key="", limit=10` | `SPIDER_API_KEY` |
| `MathPixLoader` | `path` | `MATHPIX_APP_ID`, `MATHPIX_APP_KEY` |

**Need an extra package:**

| Class | Constructor | Install |
|---|---|---|
| `PDFLoader` | `path, pages=None` | `pdfplumber` (or `duxx-ai[tools]`) |
| `DocxLoader` | `path` | `python-docx` |
| `ExcelLoader` | `path, sheet_name=None` | `openpyxl` |
| `PPTXLoader` | `path` | `python-pptx` |
| `EPUBLoader` | `path` | `ebooklib` |
| `RTFLoader` | `path` | `striprtf` |
| `YouTubeLoader` | `video_url, languages=None` | `youtube-transcript-api` |
| `UnstructuredLoader` | `path` | `unstructured` |
| `DoclingLoader` | `path` | `docling` |
| `S3Loader` | `bucket, prefix="", extensions=None, region="us-east-1"` | `boto3` |
| `AmazonTextractLoader` | `path, region="us-east-1"` | `boto3` |
| `GCSLoader` | `bucket, prefix="", extensions=None` | `google-cloud-storage` |
| `GoogleDriveLoader` | `file_ids=None, folder_id="", credentials_path=""` | `google-api-python-client` |
| `AzureBlobLoader` | `container, conn_string="", prefix="", extensions=None` | `azure-storage-blob` |
| `DropboxLoader` | `paths, token=""` | `dropbox` |
| `HuaweiOBSLoader` | `bucket, prefix="", ak="", sk="", endpoint=""` | `esdk-obs-python` (imports `obs`) |
| `TencentCOSLoader` | `bucket, prefix="", region="", secret_id="", secret_key=""` | `cos-python-sdk-v5` |

Only `TextLoader`, `CSVLoader`, `JSONLLoader` and `WebLoader` are
re-exported from `duxx_ai.rag`; import the others from
`duxx_ai.rag.loaders`.

## Splitters

| Class | Constructor | Behaviour |
|---|---|---|
| `CharacterSplitter` | `chunk_size=1000, chunk_overlap=200, separator="\n"` | Fixed-size character windows, broken at the last `separator` inside the window. |
| `RecursiveSplitter` | `chunk_size=1000, chunk_overlap=200, separators=None` | Splits on `"\n\n"`, then `"\n"`, `". "`, `" "`, then characters, until pieces fit. `chunk_overlap` is only used in the final character fallback. |
| `TokenSplitter` | `chunk_size=512, chunk_overlap=50, chars_per_token=4.0` | `CharacterSplitter` on spaces, with sizes converted from tokens at a fixed 4 characters per token (no tokenizer). |

Use `split(document)` or `split_many(documents)`. Chunks keep the
parent's `source` and `metadata` and add `chunk_index` (and `start_char`
for `CharacterSplitter`).

## Embedders

An `Embedder` has `embed(text) -> list[float]`, `embed_many(texts)` and a
`dimension` property.

!!! danger "LocalEmbedder is for tests only"
    `LocalEmbedder(dimension=384)` hashes character trigrams into a
    vector. It is deterministic and needs no dependencies, but it has no
    understanding of meaning. Use it for tests and examples only.

**Hosted APIs over `httpx`** (pass `api_key=` or set the environment
variable):

| Class | Default model | Credential |
|---|---|---|
| `OpenAIEmbedder` | `text-embedding-3-small` | `OPENAI_API_KEY` |
| `AzureEmbedder` | deployment `text-embedding-ada-002` | `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT` |
| `CohereEmbedder` | `embed-english-v3.0` | `COHERE_API_KEY` |
| `VoyageEmbedder` | `voyage-3` | `VOYAGE_API_KEY` |
| `GoogleEmbedder` | `models/text-embedding-004` | `GOOGLE_API_KEY` |
| `NVIDIAEmbedder` | `nvidia/nv-embedqa-e5-v5` | `NVIDIA_API_KEY` |
| `JinaEmbedder` | `jina-embeddings-v3` | `JINA_API_KEY` |
| `NomicEmbedder` | `nomic-embed-text-v1.5` | `NOMIC_API_KEY` |
| `AlephAlphaEmbedder` | `luminous-base` | `ALEPH_ALPHA_API_KEY` |
| `UpstageEmbedder` | `solar-embedding-1-large-query` | `UPSTAGE_API_KEY` |
| `WatsonxEmbedder` | `ibm/slate-125m-english-rtrvr` | `WATSONX_API_KEY`, project id |
| `GradientEmbedder` | `bge-large` | `GRADIENT_ACCESS_TOKEN` |
| `MinimaxEmbedder` | `embo-01` | `MINIMAX_API_KEY` |
| `BaichuanEmbedder` | | `BAICHUAN_API_KEY` |
| `QianfanEmbedder` | `embedding-v1` | `QIANFAN_AK`, `QIANFAN_SK` |
| `DashScopeEmbedder` | `text-embedding-v3` | `DASHSCOPE_API_KEY` |
| `VolcEngineEmbedder` | `doubao-embedding` | `VOLC_API_KEY` |
| `SparkEmbedder` | | `SPARK_API_KEY` |
| `ZhipuEmbedder` | `embedding-3` | `ZHIPU_API_KEY` |
| `ClarifaiEmbedder` | `BAAI-bge-base-en-v15` | `CLARIFAI_PAT` |
| `EdenAIEmbedder` | provider `openai` | `EDENAI_API_KEY` |
| `PredictionGuardEmbedder` | `bridgetower-large-itm-mlm-itc` | `PREDICTIONGUARD_API_KEY` |

**OpenAI-compatible endpoints** (one generated class each; constructor
`model=<default>, api_key=""`): `MistralEmbedder`, `TogetherEmbedder`,
`FireworksEmbedder`, `DeepInfraEmbedder`, `GroqEmbedder`,
`OpenRouterEmbedder`, `AnyscaleEmbedder`, `PerplexityEmbedder`,
`LeptonEmbedder`, `NebiusEmbedder`, `XAIEmbedder`, `CloudflareEmbedder`
and `DatabricksEmbedder` call the provider's hosted `/embeddings`
endpoint. `CloudflareEmbedder` and `DatabricksEmbedder` have
placeholder URLs (`{account_id}`, `YOUR_WORKSPACE`) baked in that you
cannot change through the constructor, so they do not work as shipped.
Whether a given provider offers the default model is not verified.

**Self-hosted servers** (no key): `OllamaEmbedder`
(`http://localhost:11434/v1`), `LMStudioEmbedder`
(`http://localhost:1234/v1`) and `VLLMEmbedder`
(`http://localhost:8000/v1`) are OpenAI-compatible classes with fixed
URLs. `InfinityEmbedder(model=..., url="http://localhost:7997")`,
`TEIEmbedder(url="http://localhost:8080")` and
`LlamaCppEmbedder(url="http://localhost:8080")` take a URL.

**Local libraries:**

| Class | Install |
|---|---|
| `HuggingFaceEmbedder(model_name="all-MiniLM-L6-v2", device=None)` | `sentence-transformers` |
| `FastEmbedEmbedder(model="BAAI/bge-small-en-v1.5")` | `fastembed` |
| `Model2VecEmbedder(model="minishlab/potion-base-8M")` | `model2vec` |
| `GPT4AllEmbedder(model=...)` | `gpt4all` |
| `SpacyEmbedder(model="en_core_web_md")` | `spacy` plus the model |
| `OpenVINOEmbedder(model="BAAI/bge-small-en-v1.5")` | `optimum[openvino]` |
| `BedrockEmbedder(model="amazon.titan-embed-text-v2:0", region="us-east-1")` | `boto3` |
| `SageMakerEmbedder(endpoint_name, region="us-east-1")` | `boto3` |
| `OCIEmbedder(model=..., compartment_id="")` | `oci` |

The placeholder embedders are listed in the
[next section](#what-is-real-and-what-is-a-placeholder).

## Vector stores

A `VectorStore` takes an embedder in its constructor and has
`add(documents) -> ids`, `search(query, top_k=5) -> list[SearchResult]`
(each with `.document` and `.score`), `delete(doc_ids) -> int` and
`count()`.

`InMemoryVectorStore(embedder)` needs nothing else. It computes cosine
similarity against every stored vector in pure Python, so it is only
suitable for small collections, and it is lost when the process exits.

Adapters for external stores (install the client package shown):

| Class | Main constructor arguments | Install |
|---|---|---|
| `FAISSVectorStore` | `dimension=None` | `faiss-cpu`, `numpy` |
| `ChromaVectorStore` | `collection_name="duxx_ai", persist_directory=None` | `chromadb` |
| `QdrantVectorStore` | `collection_name, url=None, api_key=None, dimension=None` | `qdrant-client` |
| `PineconeVectorStore` | `index_name, api_key=None, dimension=None` | `pinecone` (`PINECONE_API_KEY`) |
| `WeaviateVectorStore` | `collection_name="DuxxAI", url="http://localhost:8080", api_key=None` | `weaviate-client` |
| `MilvusVectorStore` | `collection_name, uri="http://localhost:19530", dimension=None` | `pymilvus` |
| `LanceDBVectorStore` | `table_name="duxx_ai", uri=".lancedb"` | `lancedb` |
| `ElasticsearchVectorStore` | `index_name, url="http://localhost:9200", api_key=None, dimension=None` | `elasticsearch` |
| `OpenSearchVectorStore` | `index_name, hosts=None, http_auth=None, dimension=None` | `opensearch-py` |
| `RedisVectorStore` | `index_name, url="redis://localhost:6379", dimension=None` | `redis` (RediSearch on the server) |
| `MongoDBAtlasVectorStore` | `connection_string, db_name, collection, index_name` | `pymongo` |
| `PGVectorStore` | `connection_string, table_name="duxx_embeddings", dimension=None` | `psycopg2` (pgvector on the server) |
| `SupabaseVectorStore` | `url="", key="", table="documents"` | `supabase` |
| `UpstashVectorStore` | `url="", token=""` | `upstash-vector` |
| `TurbopufferVectorStore` | `namespace="duxx_ai", api_key=""` | `turbopuffer` |
| `VectaraVectorStore` | `corpus_key="duxx", api_key=""` | none (`VECTARA_API_KEY`) |
| `Neo4jVectorStore` | `url="bolt://localhost:7687", username, password, index_name` | `neo4j` |
| `CassandraVectorStore` | `table, keyspace, token, db_id` | `cassio` |
| `SQLiteVecStore` | `db_path="duxx_vectors.db", dimension=None` | `sqlite-vec` |
| `DuckDBVectorStore` | `db_path=":memory:", table="vectors"` | `duckdb` |
| `SingleStoreVectorStore` | `host, port=3306, user, password, database, table` | `singlestoredb` |
| `TiDBVectorStore` | `host, port=4000, user, password, database, table` | `pymysql` |
| `MySQLVectorStore` | `host, user, password, database, table` | `mysql-connector-python` |
| `ClickHouseVectorStore` | `host, port=8123, table, dimension=None` | `clickhouse-connect` |
| `AnnoyVectorStore` | `dimension=None, n_trees=10` | `annoy` |
| `ScaNNVectorStore` | `dimension=None` | `scann`, `numpy` |
| `UsearchVectorStore` | `dimension=None` | `usearch`, `numpy` |
| `DeepLakeVectorStore` | `path="./deeplake_duxx", token=""` | `deeplake` |
| `VespaVectorStore` | `url="http://localhost:8080", schema="duxx"` | none (HTTP) |
| `MarqoVectorStore` | `index_name, url="http://localhost:8882"` | `marqo` |
| `MeilisearchVectorStore` | `index_name, url="http://localhost:7700", api_key=""` | `meilisearch` |

All of them take `embedder` as the first argument. For persistent
semantic memory attached to agents, also consider DuxxDB through
[Memory tiers](memory.md) and [Using DuxxDB](duxxdb.md); there is no
DuxxDB `VectorStore` adapter in `duxx_ai.rag`.

## Retrievers

A `Retriever` has one method: `retrieve(query, top_k=5) -> list[Document]`.

**Core retrievers (no extra packages):**

| Class | Constructor | How it ranks |
|---|---|---|
| `VectorRetriever` | `vector_store, min_score=0.0` | The store's similarity search; drops results below `min_score`. |
| `KeywordRetriever` | `documents=None` | Counts how many query words each document contains. Add more with `add(documents)`. |
| `BM25Retriever` | `documents, k1=1.5, b=0.75` | Okapi BM25 on lower-cased `\w+` tokens. Documents with score 0 are dropped. |
| `HybridRetriever` | `vector_retriever, keyword_retriever, vector_weight=0.6, keyword_weight=0.4, k=60` | Weighted Reciprocal Rank Fusion of the two result lists (each fetched with `top_k * 3`). `keyword_retriever` is typed as `KeywordRetriever`, but any retriever works. |
| `EnsembleRetriever` | `retrievers, weights=None` | Weighted fusion of any number of retrievers. |

**Wrappers that post-process another retriever:**

| Class | Constructor | What it does |
|---|---|---|
| `RerankerRetriever` | `base_retriever, method="cohere", model="rerank-english-v3.0", api_key="", rerank_fn=None, fetch_k=20` | Fetches `fetch_k` candidates and reranks them. `method="cohere"` calls the Cohere API (`COHERE_API_KEY`); `method="cross_encoder"` uses `sentence-transformers` (pass a cross-encoder `model`, because the default is a Cohere model name); `method="custom"` calls `rerank_fn(query, docs, top_k)`. |
| `CohereRerankRetriever` | `base_retriever, model="rerank-english-v3.0", api_key="", fetch_k=20` | Cohere rerank. |
| `FlashRankRetriever` | `base_retriever, model="ms-marco-MiniLM-L-12-v2", fetch_k=20` | Local rerank with `flashrank`. |
| `ParentDocRetriever` | `chunk_retriever, parent_documents` | Searches chunks, returns their parent documents (matched by chunk `source` or `metadata["parent_id"]`). |
| `MultiQueryRetriever` | `base_retriever, query_count=3, llm_provider=None` | Runs a few rewrites of the query (reversed words, keywords only, "explain ...") and merges results. The rewrites are heuristic; `llm_provider` is stored but not used. |
| `ContextualCompressionRetriever` | `base_retriever, min_sentences=2` | Keeps only sentences that share words with the query. |
| `DocumentCompressorRetriever` | `base_retriever, compressor=None, max_tokens=500` | Truncates each document to `max_tokens` words. `compressor` is stored but not used. |
| `DeduplicationRetriever` | `base_retriever, similarity_threshold=0.85` | Drops near-duplicates (word-set Jaccard). |
| `LongContextReorderRetriever` | `base_retriever` | Puts the best results at the start and end of the list. |
| `MaxMarginalRelevanceRetriever` | `base_retriever, lambda_mult=0.5` | Re-orders for diversity using word overlap. |
| `TimeWeightedRetriever` | `base_retriever, decay_rate=0.01` | Mixes rank (70%) with recency (30%) from `metadata["timestamp"]` or `metadata["created_at"]` (epoch seconds or ISO string). |
| `SelfQueryRetriever` | `base_retriever, metadata_fields=None` | Pulls simple filters out of the query text with regular expressions. |
| `GraphRAGRetriever` | `base_retriever` | Also searches for capitalised phrases found in the query. There is no knowledge graph. |

**Need scikit-learn:**

| Class | Constructor | Notes |
|---|---|---|
| `TFIDFRetriever` | `documents` | TF-IDF cosine similarity. |
| `KNNRetriever` | `documents, embedder=None` | Nearest neighbours on embedder vectors, or TF-IDF if no embedder. |
| `SVMRetriever` | `documents, embedder=None` | Despite the name, ranks by TF-IDF cosine similarity; no SVM is trained and `embedder` is ignored. |

**Web and hosted search** (HTTP; key from the argument or the variable
shown): `TavilyRetriever` (`TAVILY_API_KEY`), `WebSearchRetriever`
(DuckDuckGo, no key), `GoogleSearchRetriever` (`GOOGLE_API_KEY`,
`GOOGLE_CSE_ID`), `BingSearchRetriever` (`BING_SEARCH_KEY`),
`BraveSearchRetriever` (`BRAVE_API_KEY`), `SerpAPIRetriever`
(`SERPAPI_API_KEY`), `SerperRetriever` (`SERPER_API_KEY`), `ExaRetriever`
(`EXA_API_KEY`), `YouRetriever` (`YDC_API_KEY`), `SearchAPIRetriever`
(`SEARCHAPI_KEY`), `SearxNGRetriever(url="http://localhost:8888")`,
`PubMedRetriever` (no key), `WikipediaRetriever` and `ArxivRetriever`
(use the matching loaders), `AskNewsRetriever`, `ZepRetriever`
(`ZEP_API_KEY`), `RememberizerRetriever` (`REMEMBERIZER_API_KEY`),
`VectaraRetriever` (`VECTARA_API_KEY`), `NVIDIARetriever`
(`NVIDIA_API_KEY`).

**Managed search services:** `AmazonKendraRetriever(index_id, region)`
(`boto3`), `AzureAISearchRetriever(index_name, api_key, endpoint)`
(`AZURE_SEARCH_KEY`), `ElasticsearchRetriever(index_name, url, api_key)`,
`PineconeHybridRetriever(index_name, embedder, api_key, alpha)`
(`pinecone`), `VertexAISearchRetriever(data_store_id, project_id, location)`
(`GOOGLE_ACCESS_TOKEN`).

## What is real and what is a placeholder

Many class names in `duxx_ai.rag` are generated by three factory
functions. They import cleanly and accept any keyword arguments, but they
do not talk to the named product:

| Factory | What the generated class actually does |
|---|---|
| `_embedder_stub` | Ignores the model and key and returns `LocalEmbedder` hash vectors. |
| `_vector_store_stub` | Stores everything in an `InMemoryVectorStore`; nothing reaches the named database. |
| `_retriever_stub` | `retrieve()` always returns an empty list. |

Placeholder embedders (35): `SnowflakeEmbedder`, `OCIGenAIEmbedder`,
`AivenEmbedder`, `HunYuanEmbedder`, `DoubaoEmbedder`, `StepFunEmbedder`,
`BGEEmbedder`, `E5Embedder`, `GTEEmbedder`, `InstructEmbedder`,
`MxbaiEmbedder`, `NomicLocalEmbedder`, `SnowflakeArcticEmbedder`,
`StellaEmbedder`, `MultilingualE5Embedder`, `BookendAIEmbedder`,
`EmbaasEmbedder`, `LLMRailsEmbedder`, `LocalAIEmbedder`,
`NLPCloudEmbedder`, `IsaacusEmbedder`, `KonkoEmbedder`,
`OVHCloudEmbedder`, `PremAIEmbedder`, `SolarEmbedder`,
`YandexGPTEmbedder`, `NaverEmbedder`, `MosaicMLEmbedder`,
`TextEmbedEmbedder`, `TitanTakeoffEmbedder`, `OpenClipEmbedder`,
`IPEXLLMEmbedder`, `LASEREmbedder`, `AscendEmbedder`,
`ModelScopeEmbedder`. For BGE, E5, GTE, Mxbai, Nomic, Arctic and Stella
models, use `HuggingFaceEmbedder` with the model name instead.

Placeholder retrievers (49): `AmazonKnowledgeBasesRetriever`,
`AmazonBedrockRetriever`, `GoogleVertexSearchRetriever`,
`AzureCognitiveSearchRetriever`, `CohereRAGRetriever`,
`NVIDIARAGRetriever`, `WatsonxDiscoveryRetriever`,
`SnowflakeCortexRetriever`, `MojeekRetriever`, `DuckDuckGoRetriever`,
`NimbleSearchRetriever`, `NimbleExtractRetriever`, `OxylabsRetriever`,
`CloreRetriever`, `LinkupRetriever`, `ValyuRetriever`,
`CogneeRetriever`, `KayAIRetriever`, `SECFilingRetriever`,
`DriaRetriever`, `ChaindeskRetriever`, `EmbedchainRetriever`,
`NeedleRetriever`, `OutlineRetriever`, `BoxRetriever`,
`PermitRetriever`, `EgnyteRetriever`, `NeuralDBRetriever`,
`GalaxiaRetriever`, `PineconeRetriever`, `ChromaRetriever`,
`QdrantRetriever`, `WeaviateRetriever`, `MilvusRetriever`,
`ElasticBM25Retriever`, `MetalRetriever`, `LlamaIndexRetriever`,
`HyDERetriever`, `RAGFusionRetriever`, `StepBackRetriever`,
`RAGTokenRetriever`, `ColBERTRetriever`, `SPLADERetriever`,
`BGERerankerRetriever`, `JinaRerankerRetriever`,
`VoyageRerankerRetriever`, `RAGatouillRetriever`, `NanoPQRetriever`,
`RePhraseQueryRetriever`. To search a vector database, use the matching
`...VectorStore` adapter with `VectorRetriever`.

Placeholder vector stores (121). Some share a product with a real
adapter (for example `WeaviateHybridVectorStore`,
`ChromaPersistentVectorStore`, `QdrantCloudVectorStore`,
`ZillizVectorStore`, `MilvusLiteVectorStore`,
`PineconeServerlessVectorStore`); use the real adapter from the table
above instead.

??? note "Full list of placeholder vector stores"
    `AstraDBVectorStore`, `AtlasVectorStore`, `AlloyDBVectorStore`,
    `BigQueryVectorStore`, `CloudSQLPGVectorStore`,
    `CloudSQLMySQLVectorStore`, `SpannerVectorStore`,
    `BigtableVectorStore`, `FirestoreVectorStore`,
    `MemorystoreRedisVectorStore`, `VertexAIFeatureStoreVectorStore`,
    `VertexAIVectorSearchVectorStore`, `AzureCosmosDBNoSQLVectorStore`,
    `AzureCosmosDBMongoVectorStore`, `AzureAISearchVectorStore`,
    `AzurePostgresVectorStore`, `AmazonDocDBVectorStore`,
    `AmazonMemoryDBVectorStore`, `AmazonNeptuneVectorStore`,
    `SnowflakeVectorStore`, `CockroachDBVectorStore`, `NeonVectorStore`,
    `PlanetScaleVectorStore`, `CrunchyBridgeVectorStore`,
    `TemboVectorStore`, `TimescaleVectorStore`, `RocksetVectorStore`,
    `StarRocksVectorStore`, `OceanBaseVectorStore`,
    `AnalyticDBVectorStore`, `HologresVectorStore`, `DashVectorStore`,
    `TencentVectorDBStore`, `BaiduVectorDBStore`, `LindormVectorStore`,
    `MyScaleVectorStore`, `RelytVectorStore`, `DingDBVectorStore`,
    `ValdVectorStore`, `EpsillVectorStore`, `JaguarVectorStore`,
    `SemaDBVectorStore`, `VLiteVectorStore`, `NucliaDBVectorStore`,
    `MomentoVectorStore`, `KdbAIVectorStore`, `TileDBVectorStore`,
    `VikingDBVectorStore`, `ZillizVectorStore`, `AwaDBVectorStore`,
    `BagelVectorStore`, `ClarifaiVectorStore`,
    `DocArrayHnswVectorStore`, `DocArrayInMemoryVectorStore`,
    `FalkorDBVectorStore`, `GelVectorStore`, `TypesenseVectorStore`,
    `MoorsheVectorStore`, `ManticoreVectorStore`, `XataVectorStore`,
    `SurrealDBVectorStore`, `CrateDBVectorStore`, `OracleAIVectorStore`,
    `SAP_HANA_VectorStore`, `DataStaxVectorStore`,
    `TeradataVectorStore`, `YellowbrickVectorStore`, `YDBVectorStore`,
    `PathwayVectorStore`, `KineticaVectorStore`,
    `ApacheDorisVectorStore`, `ECloudVectorStore`, `MariaDBVectorStore`,
    `OpenGaussVectorStore`, `SQLServerVectorStore`, `VeDBVectorStore`,
    `LambdaDBVectorStore`, `ApertureDBVectorStore`, `VDMSVectorStore`,
    `ZeusDBVectorStore`, `ZvecVectorStore`, `ChaindeskVectorStore`,
    `TablestoreVectorStore`, `TairVectorStore`, `MomentoVIVectorStore`,
    `SKLearnVectorStore`, `TensorFlowVectorStore`, `HNSWLibVectorStore`,
    `NMSLibVectorStore`, `PyNNDescentVectorStore`, `NGTVectorStore`,
    `WeaviateHybridVectorStore`, `QdrantSparseVectorStore`,
    `MilvusHybridVectorStore`, `PGVectorScaleVectorStore`,
    `PGVectoRSVectorStore`, `ChromaHybridVectorStore`,
    `DatabricksVectorStore`, `SnowparkVectorStore`, `AivenVectorStore`,
    `ZepVectorStore`, `ZepCloudVectorStore`, `BreeebsVectorStore`,
    `FleetAIVectorStore`, `VectorizeVectorStore`,
    `EmbedchainVectorStore`, `NeedleVectorStore`, `OutlineVectorStore`,
    `BoxVectorStore`, `PermitVectorStore`, `GalaxiaVectorStore`,
    `MotherDuckVectorStore`, `LanternVectorStore`, `HippoVectorStore`,
    `InfiniFlowVectorStore`, `TigrisVectorStore`,
    `WeaviateCloudVectorStore`, `PineconeServerlessVectorStore`,
    `MilvusLiteVectorStore`, `ChromaPersistentVectorStore`,
    `QdrantCloudVectorStore`.

The release notes for 0.7.0 to 0.17.0 announced large integration counts
(for example "145 Vector Stores"). Those counts include these
placeholders.

## Contextual retrieval

`duxx_ai.rag.contextual.ContextualRetrieval` implements the technique
Anthropic published as
[Contextual Retrieval](https://www.anthropic.com/engineering/contextual-retrieval):
before indexing, each chunk gets a short description of where it sits in
the whole document, and that enriched text is used for both the vector
index and a BM25 index. Queries search both, fuse the rankings with
Reciprocal Rank Fusion, and optionally rerank. Duxx AI does not publish
its own measurements of the quality gain.

```python
import asyncio
from duxx_ai.rag import LocalEmbedder
from duxx_ai.rag.contextual import ContextualRetrieval


async def main():
    cr = ContextualRetrieval(
        embedder=LocalEmbedder(),   # use a real embedder in practice
        llm_provider=None,          # None = heuristic context, no LLM calls
        chunk_size=200,             # words, not characters
        chunk_overlap=40,
        use_reranking=False,
    )
    await cr.add_document(open("report.txt").read(), source="report.txt")
    for doc in await cr.query("why did operating margin fall", top_k=3):
        print(doc.doc_id, doc.metadata["original_content"][:80])
    print(cr.stats)

asyncio.run(main())
```

Things to know:

* `add_document`, `add_documents` and `query` are coroutines.
* `chunk_size` and `chunk_overlap` count **words** (the pipeline does its
  own splitting; it does not use the splitter classes).
* `llm_provider` is a Duxx AI LLM provider, for example
  `create_provider(LLMConfig(provider="anthropic", model=...))` from
  `duxx_ai.core.llm`. With an LLM, one call per chunk is made and cached
  in memory. With `llm_provider=None`, the context is built from the
  document's first line and the sentence before the chunk.
* The default `vector_store` is an `InMemoryVectorStore`; pass any
  `VectorStore` to change it.
* Reranking (`use_reranking=True`, the default) runs only when there are
  more fused results than `top_k`. It uses `reranker(query, docs, top_k)`
  if you pass one; otherwise it calls the Cohere rerank API when
  `rerank_api_key` or `COHERE_API_KEY` is set, and otherwise returns the
  fused order unchanged.
* Other parameters: `initial_fetch_k=150` (candidates from each index),
  `final_top_k=20` (default `top_k`), `semantic_weight=0.6`,
  `bm25_weight=0.4`, `use_contextual_bm25=True`,
  `use_contextual_embeddings=True`, `rerank_model="rerank-english-v3.0"`.
* Returned documents contain the contextualised text in `content` and
  the original chunk in `metadata["original_content"]`.

The building blocks are usable on their own: `ChunkContextualizer`
(`await contextualize(full_document, chunks)`) and `ContextualBM25`
(`add(documents)`, `search(query, top_k=20) -> list[SearchResult]`).

## Related

* [Memory tiers](memory.md) and [Using DuxxDB](duxxdb.md) for persistent
  hybrid recall attached to agents.
* `duxx_ai.core.patterns.AgenticRAG` (see the
  [Core reference](../reference/core.md#duxx_ai.core.patterns.AgenticRAG))
  for an agent loop that decides when to retrieve.
* API reference: [RAG](../reference/rag.md).
