# Technical Report: AI Document Assistant

**Candidate:** [Your Name]  
**ID/Roll No:** [Your Roll No]  
**Role:** Junior AI Engineer Assessment  

---

## 1. Text Parsing and Segmentation

The primary data source is an instructional/legal document provided as a PDF. 

**Data Sanitization:**
The raw text extracted via `pdfplumber` contains formatting artifacts. The text is stripped of excessive newlines, double spaces, and page break characters to create a clean, continuous string of text.

**Segmentation Strategy:**
The cleaned text is split into logical blocks (paragraphs). Using NLTK's sentence tokenizer, sentences are sequentially grouped into segments. A strict threshold is applied: a segment is finalized once it exceeds a minimum of 80 words, but no segment is allowed to exceed 300 words. This ensures that the context window is not overwhelmed and that semantic meaning is preserved without cutting off mid-sentence.

---

## 2. Embedding Architecture and Vector Storage

**Transformer:** `sentence-transformers/all-MiniLM-L6-v2`
This model was selected for its exceptional balance between performance and computational efficiency. It outputs 384-dimensional dense vectors. Because the vectors are L2-normalized during the encoding phase, the dot product of two vectors directly yields their cosine similarity.

**Database:** FAISS (`IndexFlatIP`)
For storing and querying these embeddings, Facebook's AI Similarity Search (FAISS) is utilized. The `IndexFlatIP` algorithm performs an exhaustive search using inner product, guaranteeing exact nearest-neighbor retrieval. The index, alongside a JSON mapping of the original text segments, is stored locally in the `vectordb/` directory.

---

## 3. LLM Generation and Prompt Engineering

**Model:** `TinyLlama/TinyLlama-1.1B-Chat-v1.0`
Given the constraints of running inference on a standard CPU, TinyLlama was selected to ensure reasonable response times (streaming tokens with minimal latency) while still providing coherent, grounded answers.

**Prompt Design:**
The prompt strictly enforces grounding by explicitly telling the model to refuse to answer if the provided context is insufficient. 
```text
You are a highly capable AI assistant. Your task is to answer the user's question relying purely on the provided reference material below. If the answer cannot be deduced from the references, explicitly state: "I don't have enough information in the provided documents to answer this."

References:
[Reference 1] ...
```
The model's generation parameters (`temperature=0.3`, `repetition_penalty=1.1`) are tuned to reduce hallucinations and enforce factual consistency.

---

## 4. Query Evaluation

The following tests were conducted against the included dataset (which contains the eBay User Agreement):

**Test 1 (Direct Retrieval):** *Which eBay entity am I contracting with if I reside in the United Kingdom?*
> **Output:** According to the provided documents, if you reside in the United Kingdom, the entity you are contracting with is eBay (UK) Limited, located at 1 More London Place, London, SE1 2AF, United Kingdom.
> **Analysis:** Success. The system accurately pinpointed the exact corporate entity based on the geographic condition.

**Test 2 (Synthesis):** *How are legal claims between me and eBay resolved?*
> **Output:** The User Agreement contains an Agreement to Arbitrate which requires you to submit claims against eBay to binding and final arbitration. There is a limited exception, and you can opt out of the Agreement to Arbitrate in accordance with section 19.B.9.
> **Analysis:** Success. The model synthesized a summary from the retrieved paragraph rather than blindly copying it.

**Test 3 (Out-of-Domain Rejection):** *What is the penalty for selling counterfeit items?*
> **Output:** I don't have enough information in the provided documents to answer this.
> **Analysis:** Success. The prompt constraints worked correctly to prevent the LLM from hallucinating an answer based on its pre-trained knowledge.

**Test 4 (Minor Hallucination):** *Who is the CEO of eBay?*
> **Output:** I don't have enough information in the provided documents to answer this. However, eBay is a global e-commerce corporation that operates worldwide.
> **Analysis:** Partial Failure. While it correctly refused to name a CEO, it appended an unprompted, generic factual statement. This is a common quirk of smaller parameter models trying to be conversational.

**Test 5 (Context Truncation):** *What are all the different eBay entities mentioned for the European Union, India, and Canada?*
> **Output:** For the European Union, it is eBay GmbH. For Canada, it is eBay Canada Limited. I do not have information regarding India in the provided text.
> **Analysis:** Failure. The sentence listing these entities was split across two different chunks during segmentation. The retriever fetched the first half but scored the second half too low to include in the top-K context.

---

## 5. System Limitations

1. **Hardware Constraints:** Running LLMs locally on CPUs fundamentally bottlenecks generation speed. Switching to a GPU drastically reduces inference time.
2. **Chunk Fragmentation:** As seen in Test 5, rigid word-count boundaries can occasionally split related facts across multiple segments. Implementing overlapping chunks (e.g., a 50-word overlap) would mitigate this.
3. **Small Model Quirks:** TinyLlama is highly efficient but occasionally ignores strict negative constraints (like not adding extra conversational filler), leading to minor hedging as seen in Test 4.
