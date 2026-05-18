import pandas as pd
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
from tqdm import tqdm

# ── Config — edit these ───────────────────────────────────────────────────────
INPUT_CSV       = "C:\\Users\\Calle\\Desktop\\Kod\\D7047E\\ProjectD0047E\\Data\\SQuAD-v1.1.csv"
OUTPUT_CSV      = "C:\\Users\\Calle\\Desktop\\Kod\\D7047E\\ProjectD0047E\\Data\\paraphrased.csv"


QUESTION_COL    = "question"
NUM_PARAPHRASES = 5
BATCH_SIZE      = 32                # lower if you hit OOM, raise for more speed
# ─────────────────────────────────────────────────────────────────────────────
 
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")
 
print("Loading model...")
tokenizer = AutoTokenizer.from_pretrained("Vamsi/T5_Paraphrase_Paws")
model = AutoModelForSeq2SeqLM.from_pretrained("Vamsi/T5_Paraphrase_Paws").to(device)
model.eval()
 
 
def paraphrase_batch(sentences: list[str], n: int = NUM_PARAPHRASES) -> list[list[str]]:
    """
    Given a list of sentences, return a list of lists:
      result[i] = n paraphrases for sentences[i]
    """
    texts = [f"paraphrase: {s} </s>" for s in sentences]
 
    encoding = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=256,
        return_tensors="pt",
    )
    input_ids      = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)
 
    with torch.no_grad():
        # generate produces (batch_size * n) sequences in order:
        # [s0_p0, s0_p1, ..., s0_pN, s1_p0, ...]
        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=256,
            do_sample=True,
            top_k=120,
            top_p=0.95,
            early_stopping=True,
            num_return_sequences=n,
        )
 
    decoded = [
        tokenizer.decode(o, skip_special_tokens=True, clean_up_tokenization_spaces=True)
        for o in outputs
    ]
 
    # Re-group: decoded is flat [s0*n, s1*n, ...], chunk into groups of n
    return [decoded[i * n : (i + 1) * n] for i in range(len(sentences))]
 
 
# ── Load data ─────────────────────────────────────────────────────────────────
df = pd.read_csv(INPUT_CSV)
 
if QUESTION_COL not in df.columns:
    raise ValueError(
        f"Column '{QUESTION_COL}' not found. Available columns: {list(df.columns)}"
    )
 
other_cols  = [c for c in df.columns if c != QUESTION_COL]
output_rows = []
rows        = df.to_dict("records")
 
# ── Batch loop ────────────────────────────────────────────────────────────────
for batch_start in tqdm(range(0, len(rows), BATCH_SIZE), desc="Paraphrasing"):
    batch_rows      = rows[batch_start : batch_start + BATCH_SIZE]
    batch_questions = [r[QUESTION_COL] for r in batch_rows]
 
    batch_paraphrases = paraphrase_batch(batch_questions)
 
    for row, paraphrases in zip(batch_rows, batch_paraphrases):
        for i, para in enumerate(paraphrases, start=1):
            new_row = {c: row[c] for c in other_cols}
            new_row[QUESTION_COL]       = row[QUESTION_COL]
            new_row["paraphrase"]       = para
            new_row["paraphrase_index"] = i
            output_rows.append(new_row)
 
# ── Save ──────────────────────────────────────────────────────────────────────
out_df = pd.DataFrame(output_rows)
front  = [QUESTION_COL, "paraphrase", "paraphrase_index"]
out_df = out_df[front + other_cols]
 
out_df.to_csv(OUTPUT_CSV, index=False)
print(f"\nDone! {len(out_df)} rows written to '{OUTPUT_CSV}'")
## ── Config — edit these ───────────────────────────────────────────────────────
#
#    OLLAMA_URL      = "http://localhost:11434/api/generate"  
#    MODEL           = "mistral"
#    NUM_PARAPHRASES = 5
#    TEMPERATURE     = 0.8   # higher = more varied paraphrases
#    LIMIT           = None  # set to an int (e.g. 10) to process only the first N rows or None to process all of them
#    RETRY_LIMIT     = 3
#    RETRY_DELAY     = 2     # seconds between retries
#    # ─────────────────────────────────────────────────────────────────────────────
#    
#    
#    PROMPT_TEMPLATE = """\
#    Generate exactly {n} paraphrases of the following question.
#    Each paraphrase must:
#    - Ask for the same information as the original
#    - Use different wording, sentence structure, or phrasing
#    - Remain clear and natural
#    - Be on its own numbered line (1. ... 2. ... etc.)
#    
#    Original question: {question}
#    
#    Output only the numbered list, nothing else."""
#    
#    
#    def call_ollama(prompt: str) -> str:
#        payload = {
#            "model": MODEL,
#            "prompt": prompt,
#            "stream": False,
#            "options": {"temperature": TEMPERATURE},
#        }
#        for attempt in range(1, RETRY_LIMIT + 1):
#            try:
#                response = requests.post(OLLAMA_URL, json=payload, timeout=60)
#                response.raise_for_status()
#                return response.json().get("response", "").strip()
#            except requests.RequestException as e:
#                if attempt == RETRY_LIMIT:
#                    raise RuntimeError(f"Ollama request failed after {RETRY_LIMIT} attempts: {e}")
#                time.sleep(RETRY_DELAY)
#    
#    
#    def parse_paraphrases(raw: str, n: int) -> list[str]:
#        """Extract numbered lines from the model output."""
#        lines = []
#        for line in raw.splitlines():
#            line = line.strip()
#            if line and line[0].isdigit():
#                cleaned = line.lstrip("0123456789").lstrip(".)-: ").strip()
#                if cleaned:
#                    lines.append(cleaned)
#        # Pad with empty strings if the model returned fewer than expected
#        while len(lines) < n:
#            lines.append("")
#        return lines[:n]
#    
#    
#    def main():
#        # ── Load ──────────────────────────────────────────────────────────────────
#        print(f"Loading {INPUT_CSV} …")
#        df = pd.read_csv(INPUT_CSV)
#    
#        required = {"title", "context", "question", "answer", "answer_start", "answer_end"}
#        missing  = required - set(df.columns)
#        if missing:
#            raise ValueError(f"Input CSV is missing columns: {missing}")
#    
#        if LIMIT:
#            df = df.head(LIMIT)
#    
#        print(f"Rows to process: {len(df)}")
#    
#        # ── Add paraphrase columns ────────────────────────────────────────────────
#        for i in range(1, NUM_PARAPHRASES + 1):
#            df[f"paraphrase_{i}"] = ""
#    
#        # ── Process ───────────────────────────────────────────────────────────────
#        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Paraphrasing"):
#            question = str(row["question"]).strip()
#            if not question:
#                continue
#    
#            prompt = PROMPT_TEMPLATE.format(n=NUM_PARAPHRASES, question=question)
#    
#            try:
#                raw = call_ollama(prompt)
#                paraphrases = parse_paraphrases(raw, NUM_PARAPHRASES)
#            except Exception as e:
#                print(f"\n Row {idx} failed: {e}")
#                paraphrases = [""] * NUM_PARAPHRASES
#    
#            for i, p in enumerate(paraphrases, start=1):
#                df.at[idx, f"paraphrase_{i}"] = p
#    
#        # ── Save ──────────────────────────────────────────────────────────────────
#        df.to_csv(OUTPUT_CSV, index=False)
#        print(f"\n Done! Saved to {OUTPUT_CSV}")
#        print(f"   Columns: {list(df.columns)}")
#    
#    
#    if __name__ == "__main__":
#        main()