# /// script
# dependencies = [
#     "fastapi",
#     "uvicorn",
#     "transformers",
#     "torch",
#     "sentencepiece",
#     "pydantic",
# ]
# ///

import os
import torch
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import List
from transformers import T5Tokenizer, T5ForConditionalGeneration, BertTokenizer, BertModel
from contextlib import asynccontextmanager

# Global placeholders
t5_tokenizer = None
t5_model = None
bert_tokenizer = None
bert_model = None
device = "cpu"

@asynccontextmanager
async def lifespan(app: FastAPI):
    global t5_tokenizer, t5_model, bert_tokenizer, bert_model, device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"RecallAI: Loading Hugging Face models on: {device}...")
    try:
        t5_tokenizer = T5Tokenizer.from_pretrained("t5-small")
        t5_model = T5ForConditionalGeneration.from_pretrained("t5-small").to(device)
        bert_tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
        bert_model = BertModel.from_pretrained("bert-base-uncased").to(device)
        print("RecallAI: All models loaded successfully!")
    except Exception as e:
        print(f"RecallAI: Error loading models: {e}")
        raise e
    yield

# Initialize FastAPI with lifespan
app = FastAPI(title="RecallAI Backend", version="1.0.0", lifespan=lifespan)

# Enable CORS for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic Schemas
class GenerateRequest(BaseModel):
    text: str

class Flashcard(BaseModel):
    id: int
    question: str
    reference: str

class GenerateResponse(BaseModel):
    flashcards: List[Flashcard]

class GradeRequest(BaseModel):
    question: str
    reference: str
    user_answer: str

class GradeResponse(BaseModel):
    score: float
    grade: str
    feedback: str

# Helper Functions
def parse_notes_to_paragraphs(notes: str) -> List[str]:
    # Split by lines and clean
    lines = [line.strip() for line in notes.split("\n") if line.strip()]
    paragraphs = []
    current_para = ""
    
    for line in lines:
        # Group short lines or bullet points together into paragraphs
        if len(line) < 60:
            if current_para:
                current_para += " " + line
            else:
                current_para = line
        else:
            if current_para:
                paragraphs.append(current_para)
            current_para = line
            
    if current_para:
        paragraphs.append(current_para)
        
    # Filter out extremely short or useless paragraphs
    return [p for p in paragraphs if len(p) >= 40]

def get_t5_summary(text: str) -> str:
    input_text = "summarize: " + text
    inputs = t5_tokenizer.encode(input_text, return_tensors="pt", max_length=512, truncation=True).to(device)
    with torch.no_grad():
        summary_ids = t5_model.generate(
            inputs,
            max_length=60,
            min_length=20,
            length_penalty=2.0,
            num_beams=4,
            early_stopping=True
        )
    return t5_tokenizer.decode(summary_ids[0], skip_special_tokens=True)

def get_bert_embedding(text: str):
    inputs = bert_tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=512)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = bert_model(**inputs)
        
    # Mean pooling using attention mask
    attention_mask = inputs['attention_mask']
    token_embeddings = outputs.last_hidden_state
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
    sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
    return sum_embeddings / sum_mask

# API Endpoints
@app.post("/api/generate", response_model=GenerateResponse)
async def generate_flashcards(request: GenerateRequest):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Input text cannot be empty.")
    
    paragraphs = parse_notes_to_paragraphs(request.text)
    if not paragraphs:
        raise HTTPException(status_code=400, detail="Could not parse any valid paragraphs from notes. Make sure notes are long enough.")
    
    flashcards = []
    for idx, para in enumerate(paragraphs):
        try:
            # Create a user question prompt
            # Extract first sentence as context prompt
            sentences = [s.strip() for s in para.split(".") if s.strip()]
            first_sentence = sentences[0] if sentences else para[:60]
            if not first_sentence.endswith("?"):
                question = f"Explain the core concept or details relating to: '{first_sentence}.'"
            else:
                question = f"Answer the following query based on the context: '{first_sentence}'"
            
            # Generate reference summary using T5
            reference = get_t5_summary(para)
            
            flashcards.append(Flashcard(
                id=idx + 1,
                question=question,
                reference=reference
            ))
        except Exception as e:
            print(f"Error generating card for paragraph {idx}: {e}")
            continue
            
    if not flashcards:
        raise HTTPException(status_code=500, detail="Failed to generate flashcards. Please check inputs.")
        
    return GenerateResponse(flashcards=flashcards)

@app.post("/api/grade", response_model=GradeResponse)
async def grade_answer(request: GradeRequest):
    if not request.user_answer.strip():
        raise HTTPException(status_code=400, detail="User answer cannot be empty.")
        
    try:
        # Get embeddings
        user_emb = get_bert_embedding(request.user_answer)
        ref_emb = get_bert_embedding(request.reference)
        
        # Calculate Cosine Similarity
        cosine_sim = F.cosine_similarity(user_emb, ref_emb).item()
        
        # Scale to a user-friendly score (0.0 to 1.0)
        # BERT-base cosine similarity is anisotropic; positive matches generally > 0.6
        lower_bound = 0.50
        upper_bound = 0.95
        scaled_score = (cosine_sim - lower_bound) / (upper_bound - lower_bound)
        scaled_score = max(0.0, min(1.0, scaled_score))
        
        score_percent = round(scaled_score * 100, 1)
        
        # Grade & Feedback
        if score_percent >= 85.0:
            grade = "Excellent"
            feedback = "Spot on! Your response shows a deep understanding and covers the key concepts perfectly."
        elif score_percent >= 65.0:
            grade = "Good"
            feedback = "Very good! You captured the main idea, though you could mention a few more supporting details."
        elif score_percent >= 40.0:
            grade = "Needs Improvement"
            feedback = "Partial match. You're on the right track, but missed some core facts from the reference answer."
        else:
            grade = "Incorrect"
            feedback = "Your answer deviates significantly from the reference text. Review the card and try again!"
            
        return GradeResponse(
            score=score_percent,
            grade=grade,
            feedback=feedback
        )
    except Exception as e:
        print(f"Error grading answer: {e}")
        raise HTTPException(status_code=500, detail=f"Grading failed: {str(e)}")

# Serve Static Frontend
@app.get("/", response_class=HTMLResponse)
async def get_index():
    static_file_path = os.path.join(os.path.dirname(__file__), "static", "index.html")
    if os.path.exists(static_file_path):
        with open(static_file_path, "r", encoding="utf-8") as f:
            return f.read()
    return """
    <html>
        <head><title>RecallAI - Error</title></head>
        <body style="font-family: sans-serif; text-align: center; padding-top: 100px; background-color: #0d0f12; color: #fff;">
            <h1>RecallAI Frontend not found</h1>
            <p>Please ensure that static/index.html is created at the correct location.</p>
        </body>
    </html>
    """

if __name__ == "__main__":
    import uvicorn
    import os
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8008"))
    uvicorn.run("app:app", host=host, port=port, reload=False)
