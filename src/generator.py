from threading import Thread

PROMPT_STRUCTURE = """You are a highly capable AI assistant. Your task is to answer the user's question relying purely on the provided reference material below. If the answer cannot be deduced from the references, explicitly state: "I don't have enough information in the provided documents to answer this."

References:
{references}

User Question: {question}

Assistant Answer:"""

class ResponseSynthesizer:
    def __init__(self, llm_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0"):
        self.llm_id = llm_id
        self.llm_tokenizer = None
        self.llm_engine = None

    def initialize_model(self):
        print(f"Booting up LLM: {self.llm_id}")
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForCausalLM
        except ModuleNotFoundError as err:
            raise ModuleNotFoundError("Requires transformers and torch.") from err

        self.llm_tokenizer = AutoTokenizer.from_pretrained(self.llm_id)

        try:
            self.llm_engine = AutoModelForCausalLM.from_pretrained(
                self.llm_id,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None,
                load_in_4bit=torch.cuda.is_available()
            )
        except Exception as warn:
            print(f"Fallback to standard precision (4-bit failed): {warn}")
            self.llm_engine = AutoModelForCausalLM.from_pretrained(
                self.llm_id,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None,
                load_in_4bit=False
            )
        print("LLM booted and ready.")

    def construct_prompt(self, query, matched_segments):
        ref_blocks = []
        for idx, match in enumerate(matched_segments):
            ref_blocks.append(f"[Reference {idx+1}]\n{match['content']}")
        combined_refs = "\n\n".join(ref_blocks)
        return PROMPT_STRUCTURE.format(references=combined_refs, question=query)

    def stream_response(self, query, matched_segments):
        if self.llm_engine is None:
            self.initialize_model()

        full_prompt = self.construct_prompt(query, matched_segments)
        tokenized_input = self.llm_tokenizer(full_prompt, return_tensors="pt")
        
        try:
            import torch
            from transformers import TextIteratorStreamer
        except ModuleNotFoundError as err:
            raise ModuleNotFoundError("Streaming needs transformers and torch.") from err

        if torch.cuda.is_available():
            tokenized_input = tokenized_input.to("cuda")

        token_streamer = TextIteratorStreamer(
            self.llm_tokenizer,
            skip_prompt=True,
            skip_special_tokens=True
        )

        gen_params = {
            **tokenized_input,
            "streamer": token_streamer,
            "max_new_tokens": 512,
            "temperature": 0.3,
            "do_sample": True,
            "repetition_penalty": 1.1,
        }

        worker_thread = Thread(target=self.llm_engine.generate, kwargs=gen_params)
        worker_thread.start()

        for new_token in token_streamer:
            yield new_token

    def create_response(self, query, matched_segments):
        if self.llm_engine is None:
            self.initialize_model()

        full_prompt = self.construct_prompt(query, matched_segments)
        tokenized_input = self.llm_tokenizer(full_prompt, return_tensors="pt")
        
        import torch
        if torch.cuda.is_available():
            tokenized_input = tokenized_input.to("cuda")

        with torch.no_grad():
            output_tokens = self.llm_engine.generate(
                **tokenized_input,
                max_new_tokens=512,
                temperature=0.3,
                do_sample=True,
                repetition_penalty=1.1
            )

        final_tokens = output_tokens[0][tokenized_input["input_ids"].shape[1]:]
        return self.llm_tokenizer.decode(final_tokens, skip_special_tokens=True)
