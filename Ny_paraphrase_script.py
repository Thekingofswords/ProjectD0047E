The Ollama script generates text via an HTTP API, so the GPU is controlled by Ollama itself, not the Python script. Here's what to do:
1. Make sure Ollama is using your GPU
Run this in your terminal to check:
bashollama run gemma:latest
Then in another terminal:
bashnvidia-smi
If you see ollama in the process list, it's already using the GPU.
2. If Ollama isn't picking up the GPU, make sure you have the right Ollama build. On Windows, download the installer from ollama.com — it includes CUDA support automatically.

That said, you can speed up the script on the Python side by parallelising the HTTP requests instead of sending them one at a time. Here's the updated script:
pythonimport time
import requests
import pandas as pd
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

# ── Config — edit these ───────────────────────────────────────────────────────
INPUT_CSV       = "/home/jovyan/Project/Data/SQuAD-v1.1.csv"
OUTPUT_CSV      = "/home/jovyan/Project/Data/paraphrased_ny.csv"
OLLAMA_URL      = "http://localhost:11434/api/generate"
MODEL           = "gemma:latest"
NUM_PARAPHRASES = 5
TEMPERATURE     = 0.8
LIMIT           = None
RETRY_LIMIT     = 3
RETRY_DELAY     = 2
NUM_WORKERS     = 4   # parallel requests to Ollama — tune based on your GPU VRAM
# ─────────────────────────────────────────────────────────────────────────────


PROMPT_TEMPLATE = """\
Generate exactly {n} paraphrases of the following question.
Each paraphrase must:
- Ask for the same information as the original
- Use different wording, sentence structure, or phrasing
- Remain clear and natural
- Be on its own numbered line (1. ... 2. ... etc.)

Original question: {question}

Output only the numbered list, nothing else."""


def call_ollama(prompt: str) -> str:
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": TEMPERATURE},
    }
    for attempt in range(1, RETRY_LIMIT + 1):
        try:
            response = requests.post(OLLAMA_URL, json=payload, timeout=60)
            response.raise_for_status()
            return response.json().get("response", "").strip()
        except requests.RequestException as e:
            if attempt == RETRY_LIMIT:
                raise RuntimeError(f"Ollama request failed after {RETRY_LIMIT} attempts: {e}")
            time.sleep(RETRY_DELAY)


def parse_paraphrases(raw: str, n: int) -> list[str]:
    lines = []
    for line in raw.splitlines():
        line = line.strip()
        if line and line[0].isdigit():
            cleaned = line.lstrip("0123456789").lstrip(".)-: ").strip()
            if cleaned:
                lines.append(cleaned)
    while len(lines) < n:
        lines.append("")
    return lines[:n]


def process_row(idx: int, question: str) -> tuple[int, list[str]]:
    if not question:
        return idx, [""] * NUM_PARAPHRASES
    prompt = PROMPT_TEMPLATE.format(n=NUM_PARAPHRASES, question=question)
    try:
        raw = call_ollama(prompt)
        return idx, parse_paraphrases(raw, NUM_PARAPHRASES)
    except Exception as e:
        print(f"\n Row {idx} failed: {e}")
        return idx, [""] * NUM_PARAPHRASES


def main():
    # ── Load ──────────────────────────────────────────────────────────────────
    print(f"Loading {INPUT_CSV} …")
    df = pd.read_csv(INPUT_CSV)

    required = {"title", "context", "question", "answer", "answer_start", "answer_end"}
    missing  = required - set(df.columns)
    if missing:
        raise ValueError(f"Input CSV is missing columns: {missing}")

    if LIMIT:
        df = df.head(LIMIT)

    print(f"Rows to process: {len(df)}")

    for i in range(1, NUM_PARAPHRASES + 1):
        df[f"paraphrase_{i}"] = ""

    # ── Process in parallel ───────────────────────────────────────────────────
    futures = {}
    with ThreadPoolExecutor(max_workers=NUM_WORKERS) as executor:
        for idx, row in df.iterrows():
            future = executor.submit(process_row, idx, str(row["question"]).strip())
            futures[future] = idx

        for future in tqdm(as_completed(futures), total=len(futures), desc="Paraphrasing"):
            idx, paraphrases = future.result()
            for i, p in enumerate(paraphrases, start=1):
                df.at[idx, f"paraphrase_{i}"] = p

    # ── Save ──────────────────────────────────────────────────────────────────
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\n Done! Saved to {OUTPUT_CSV}")
    print(f"   Columns: {list(df.columns)}")


if __name__ == "__main__":
    main()