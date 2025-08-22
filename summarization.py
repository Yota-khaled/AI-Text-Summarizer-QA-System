from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, AutoConfig, pipeline
from nltk.tokenize import sent_tokenize

local_model_path = r"C:\Users\Ayakhaled\Downloads\local_models\t5-small"

config = AutoConfig.from_pretrained(local_model_path, local_files_only=True)

tokenizer = AutoTokenizer.from_pretrained(local_model_path, local_files_only=True)

model = AutoModelForSeq2SeqLM.from_pretrained(
    local_model_path,
    config=config,
    local_files_only=True
)

summarizer = pipeline("summarization", model=model, tokenizer=tokenizer)

def summarize(text, max_length=300, min_length=50):
    summary = summarizer(
        text, 
        max_length=max_length, 
        min_length=min_length, 
        do_sample=False,
        truncation=True,
        clean_up_tokenization_spaces=True
    )
    return summary[0]['summary_text']


def summarize_long(text, chunk_size=500):
    """Summarize very long texts by splitting and summarizing each part."""
    sentences = sent_tokenize(text)
    chunks = []
    current_chunk = ""
    for sent in sentences:
        if len(tokenizer.tokenize(current_chunk + " " + sent)) > chunk_size:
            chunks.append(current_chunk.strip())
            current_chunk = sent
        else:
            current_chunk += " " + sent
    if current_chunk:
        chunks.append(current_chunk.strip())

    summaries = [summarize(chunk) for chunk in chunks]
    return " ".join(summaries)

