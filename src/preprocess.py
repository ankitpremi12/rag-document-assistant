import os
import re
import json

def verify_nltk_setup():
    try:
        import nltk
        from nltk.data import find
        find("tokenizers/punkt")
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError(
            "The 'nltk' library is missing. Please run `pip install nltk`."
        ) from e
    except LookupError:
        import nltk
        nltk.download("punkt", quiet=True)

def read_source_file(filepath):
    extension = os.path.splitext(filepath)[1].lower()
    if extension == ".pdf":
        try:
            import pdfplumber
        except ModuleNotFoundError as e:
            raise ModuleNotFoundError(
                "PDF extraction requires 'pdfplumber'. Install via `pip install pdfplumber`."
            ) from e
        
        extracted_content = ""
        with pdfplumber.open(filepath) as pdf_doc:
            for page_num in range(len(pdf_doc.pages)):
                page_data = pdf_doc.pages[page_num].extract_text()
                if page_data:
                    extracted_content += page_data + "\n"
        return extracted_content
    elif extension == ".txt":
        with open(filepath, "r", encoding="utf-8") as text_file:
            return text_file.read()
    else:
        raise ValueError(f"File format {extension} is not supported.")

def sanitize_content(raw_string):
    raw_string = re.sub(r'\n{3,}', '\n\n', raw_string)
    raw_string = re.sub(r'[ \t]+', ' ', raw_string)
    raw_string = re.sub(r'\x0c', '\n', raw_string)
    
    formatted_lines = []
    for raw_line in raw_string.split('\n'):
        trimmed = raw_line.strip()
        if trimmed:
            formatted_lines.append(trimmed)
            
    return '\n'.join(formatted_lines)

def segment_text(clean_text, min_length=80, max_length=300):
    blocks = clean_text.split('\n\n')
    final_segments = []
    active_segment = []
    active_length = 0

    for block in blocks:
        block = block.strip()
        if not block:
            continue
            
        verify_nltk_setup()
        try:
            import nltk
            from nltk.tokenize import sent_tokenize
        except ModuleNotFoundError as e:
            raise ModuleNotFoundError("NLTK required. Run `pip install nltk`.") from e
            
        try:
            parsed_sentences = sent_tokenize(block)
        except LookupError:
            parsed_sentences = re.split(r'(?<=[.!?])\s+', block)
            
        for sentence in parsed_sentences:
            num_words = len(sentence.split())
            if active_length + num_words > max_length and active_length >= min_length:
                segment_str = ' '.join(active_segment).strip()
                if segment_str:
                    final_segments.append(segment_str)
                active_segment = [sentence]
                active_length = num_words
            else:
                active_segment.append(sentence)
                active_length += num_words

    if active_segment:
        remaining_str = ' '.join(active_segment).strip()
        if remaining_str:
            final_segments.append(remaining_str)

    return final_segments

def export_segments(segment_list, destination_dir):
    os.makedirs(destination_dir, exist_ok=True)
    meta_info = []
    
    for idx, seg in enumerate(segment_list):
        filename = os.path.join(destination_dir, f"segment_{idx:04d}.txt")
        with open(filename, "w", encoding="utf-8") as f:
            f.write(seg)
            
        meta_info.append({
            "id": idx,
            "filepath": filename,
            "length": len(seg.split()),
            "snippet": seg[:100]
        })

    with open(os.path.join(destination_dir, "segment_meta.json"), "w") as f:
        json.dump(meta_info, f, indent=2)

    print(f"Exported {len(segment_list)} segments into {destination_dir}")
    return meta_info

def process_and_segment(filepath, target_folder):
    print(f"Reading {filepath}...")
    content = read_source_file(filepath)
    print(f"Extracted {len(content)} characters.")

    sanitized = sanitize_content(content)
    print(f"Post-cleanup character count: {len(sanitized)}")

    segments = segment_text(sanitized)
    print(f"Generated {len(segments)} segments.")

    if segments:
        avg_len = sum(len(s.split()) for s in segments) / len(segments)
        print(f"Mean segment length: {avg_len:.1f} words.")
    else:
        print("No segments created.")

    meta = export_segments(segments, target_folder)
    return segments, meta
