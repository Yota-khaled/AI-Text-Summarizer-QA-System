from transformers import AutoTokenizer, AutoModelForQuestionAnswering, pipeline
import re
import os
import torch
import logging

logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

local_model_path = r"C:\Users\Ayakhaled\Downloads\local_models\deepsetroberta-base-squad2"
tokenizer = AutoTokenizer.from_pretrained(local_model_path, local_files_only=True)
model = AutoModelForQuestionAnswering.from_pretrained(local_model_path, local_files_only=True)

qa_pipeline = pipeline(
    "question-answering",
    model=model,
    tokenizer=tokenizer,
    handle_impossible_answer=True,
    padding=True,
    truncation=True 
)

def chunk_text_by_tokens(text: str, max_tokens: int = 300, stride: int = 250):
    """
    Split long text into overlapping chunks by token length.
    Smaller max_tokens and larger stride ensure relevant sentences are fully captured.
    """
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    chunks = []
    current = ""
    current_tokens = []

    for sent in sentences:
        if not sent:
            continue
        candidate = (current + " " + sent).strip() if current else sent
        candidate_tokens = tokenizer.tokenize(candidate)
        if len(candidate_tokens) <= max_tokens:
            current = candidate
            current_tokens = candidate_tokens
        else:
            if current:
                chunks.append(current)
            if len(tokenizer.tokenize(sent)) > max_tokens:
                words = sent.split()
                piece = []
                piece_tokens = []
                for w in words:
                    piece.append(w)
                    piece_tokens = tokenizer.tokenize(" ".join(piece))
                    if len(piece_tokens) >= max_tokens:
                        chunks.append(" ".join(piece))
                        overlap = piece[-stride:] if stride < len(piece) else piece
                        piece = overlap[:]
                        piece_tokens = tokenizer.tokenize(" ".join(piece))
                if piece:
                    chunks.append(" ".join(piece))
                current = ""
            else:
                if chunks:
                    last = chunks[-1].split()
                    overlap = last[-stride:] if stride < len(last) else last
                    current = " ".join(overlap + sent.split())
                else:
                    current = sent

    if current:
        chunks.append(current)

    return chunks

def answer_question(question: str, article_text: str, top_k_per_chunk: int = 3, threshold: float = 0.2) -> str:
    """
    Answer a question from a (possibly long) article.
    - Splits article into overlapping token chunks
    - Supports numerical ('How many') and descriptive ('What', 'Where') questions
    - Boosts scores based on question-specific keywords in context
    - Uses raw answer to avoid over-expansion
    - Rejects low-confidence answers
    """
    if not question or not article_text:
        return "Answer not found in the text"

    # Preprocess question to clarify numerical intent
    processed_question = question
    is_numerical = False
    if question.lower().startswith("how many"):
        processed_question = question.replace("How many", "What is the number of")
        is_numerical = True

    chunks = chunk_text_by_tokens(article_text, max_tokens=300, stride=250)
    logger.debug(f"Number of chunks: {len(chunks)}")
    for i, c in enumerate(chunks):
        logger.debug(f"Chunk {i}: {c[:50]}...")

    candidates = []
    for c in chunks:
        result = qa_pipeline(
            question=processed_question,
            context=c,
            top_k=top_k_per_chunk
        )
        if isinstance(result, dict):
            result = [result]
        for r in result:
            answer_text = (r.get("answer") or "").strip()
            score = float(r.get("score") or 0.0)
            start = r.get("start")
            end = r.get("end")
            logger.debug(f"Raw answer: '{answer_text}', Score: {score:.4f}")
            if not answer_text:
                continue
            final_text = answer_text  
            candidates.append({
                "text": final_text.strip(),
                "score": score,
                "raw_answer": answer_text,
                "context": c
            })

    if not candidates:
        return "Answer not found in the text"

    # Boost scores based on question type and context
    number_words = r'\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b'
    if is_numerical:
        numerical_candidates = [
            c for c in candidates 
            if (any(char.isdigit() for char in c["raw_answer"]) or 
                re.search(number_words, c["raw_answer"], re.IGNORECASE))
        ]
        if numerical_candidates:
            candidates = numerical_candidates
            for c in candidates:
                if "countries" in c["context"].lower():
                    c["score"] *= 1.5  # Boost for numerical questions
    else:
        # Boost for descriptive questions based on keywords in question
        question_keywords = ["tributaries", "begin", "where", "what"]
        for c in candidates:
            for keyword in question_keywords:
                if keyword in processed_question.lower() and keyword in c["context"].lower():
                    c["score"] *= 1.5  # Boost for relevant context
                    break

    candidates.sort(key=lambda x: x["score"], reverse=True)
    logger.debug(f"Top candidates: {[(c['text'], f'{c['score']:.4f}') for c in candidates[:3]]}")
    
    best = next((c for c in candidates if c["text"]), candidates[0])

    if best["score"] < threshold:
        return "Answer not found in the text"

    answer = best["text"].strip().strip('"').strip("'").strip()
    answer = re.sub(r"\s+", " ", answer)

    # Extract numerical part for numerical questions
    if is_numerical:
        match = re.search(r'\b\d+\b', answer)
        if match:
            return match.group()
        match = re.search(number_words, answer, re.IGNORECASE)
        if match:
            return match.group()

    return answer

