# Vector-search-Engine-

A vector search engine built from scratch in C++. Given a query vector, it returns the top-k most similar stored vectors. The goal is to use it as the retrieval/memory layer for my local AI assistant.

Embeddings are generated with [Ollama](https://ollama.com) (`nomic-embed-text`, 768 dimensions). The search itself is written in C++ with no external libraries.

> **Status:** work in progress. The embedding pipeline is done. The C++ search is being built next.

## How it works

1. **Embed:** text is sent to Ollama, which returns a 768-number vector per text.
2. **Normalize:** each vector is divided by its own length, so every vector has length 1. For unit vectors, cosine similarity is just the dot product, which makes search cheaper.
3. **Store:** vectors are written to a binary file.
4. **Search (C++):** compare the query against stored vectors and keep the best k using a heap.

## Requirements

Python 3, a C++17 compiler
