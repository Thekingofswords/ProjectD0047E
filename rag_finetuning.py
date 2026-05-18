"""
RAG Fine-tuning Module
======================
Fine-tunes both the retriever (bi-encoder via DPR-style contrastive learning)
and the generator (causal LM via SFT) using the dataset produced by
RAGDatasetLoader.

Dependencies
------------
    pip install transformers datasets sentence-transformers trl torch accelerate

Usage
-----
    from rag_dataset_loader import RAGDatasetLoader
    from rag_finetuning import RetrieverFineTuner, GeneratorFineTuner

    loader = RAGDatasetLoader("your_dataset.csv").load()

    # Fine-tune retriever
    retriever_tuner = RetrieverFineTuner(loader.df)
    retriever_tuner.prepare_triplets()
    retriever_tuner.train(output_dir="models/retriever")

    # Fine-tune generator
    generator_tuner = GeneratorFineTuner(loader.df)
    generator_tuner.prepare_training_data()
    generator_tuner.train(output_dir="models/generator")
"""

import os
import random
import logging
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd
import torch
from torch.utils.data import DataLoader

logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(levelname)s — %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Shared config dataclasses
# ---------------------------------------------------------------------------

@dataclass
class RetrieverTrainingConfig:
    """Hyperparameters for retriever fine-tuning."""
    base_model: str       = "sentence-transformers/all-MiniLM-L6-v2"
    output_dir: str       = "models/retriever"
    epochs: int           = 3
    batch_size: int       = 16
    learning_rate: float  = 2e-5
    warmup_steps: int     = 100
    max_seq_length: int   = 256
    # Negatives strategy: "random" | "intra_question"
    # intra_question: uses paraphrases of OTHER questions as negatives —
    #   harder and more realistic than pure random negatives.
    negatives_strategy: str = "intra_question"
    num_hard_negatives: int = 3
    eval_split: float     = 0.1
    seed: int             = 42


@dataclass
class GeneratorTrainingConfig:
    """Hyperparameters for generator fine-tuning."""
    base_model: str       = "google/flan-t5-base"   # swap for any causal/seq2seq LM
    output_dir: str       = "models/generator"
    epochs: int           = 3
    batch_size: int       = 8
    learning_rate: float  = 3e-5
    warmup_ratio: float   = 0.03
    max_input_length: int = 512
    max_target_length: int = 64
    weight_decay: float   = 0.01
    eval_split: float     = 0.1
    seed: int             = 42
    # If True, each paraphrase produces its own training example
    use_paraphrases: bool = True
    # Prompt template — {question} and {context} are filled at runtime
    prompt_template: str  = (
        "Answer the question using only the context below.\n\n"
        "Context: {context}\n\n"
        "Question: {question}\n\n"
        "Answer:"
    )


# ---------------------------------------------------------------------------
# Retriever fine-tuner
# ---------------------------------------------------------------------------

class RetrieverFineTuner:
    """
    Fine-tunes a bi-encoder retriever using contrastive (triplet) learning
    via the sentence-transformers library.

    Each training example is a triplet:
        anchor   — a question or paraphrase
        positive — the gold context passage
        negative — an unrelated context passage

    The model learns to push anchor↔positive closer and
    anchor↔negative further apart in embedding space.
    """

    def __init__(self, df: pd.DataFrame, config: Optional[RetrieverTrainingConfig] = None):
        self.df = df.copy()
        self.config = config or RetrieverTrainingConfig()
        self.triplets: list[dict] = []
        self.model = None

    # ------------------------------------------------------------------
    # Step 1 — Build triplets
    # ------------------------------------------------------------------

    def prepare_triplets(self) -> "RetrieverFineTuner":
        """
        Build (anchor, positive, negative) triplets from the dataset.
        Returns self for chaining.
        """
        logger.info("Building training triplets...")
        random.seed(self.config.seed)

        # Index: question → set of context strings belonging to that question
        question_to_contexts: dict[str, set[str]] = (
            self.df.groupby("question")["context"]
            .apply(set)
            .to_dict()
        )
        all_contexts = list(self.df["context"].unique())

        triplets = []
        for _, row in self.df.iterrows():
            anchor   = row["paraphrase"]          # query variant
            positive = row["context"]             # gold passage

            # Negative sampling
            if self.config.negatives_strategy == "intra_question":
                # Exclude contexts that belong to the SAME question
                own_contexts = question_to_contexts[row["question"]]
                candidate_negatives = [c for c in all_contexts if c not in own_contexts]
            else:
                candidate_negatives = [c for c in all_contexts if c != positive]

            if not candidate_negatives:
                continue  # skip if no negatives available (tiny datasets)

            negatives = random.sample(
                candidate_negatives,
                min(self.config.num_hard_negatives, len(candidate_negatives)),
            )
            for neg in negatives:
                triplets.append({
                    "anchor":   anchor,
                    "positive": positive,
                    "negative": neg,
                })

        self.triplets = triplets
        logger.info(f"Built {len(triplets)} triplets from {len(self.df)} rows.")
        return self

    # ------------------------------------------------------------------
    # Step 2 — Train
    # ------------------------------------------------------------------

    def train(self, output_dir: Optional[str] = None) -> "RetrieverFineTuner":
        """
        Fine-tune the bi-encoder. Saves the model to output_dir.
        Returns self for chaining.
        """
        try:
            from sentence_transformers import SentenceTransformer, InputExample, losses
            from torch.utils.data import DataLoader as STDataLoader
        except ImportError:
            raise ImportError("pip install sentence-transformers")

        if not self.triplets:
            raise RuntimeError("Call prepare_triplets() before train().")

        out = output_dir or self.config.output_dir
        os.makedirs(out, exist_ok=True)

        logger.info(f"Loading base model: {self.config.base_model}")
        self.model = SentenceTransformer(self.config.base_model)

        # Train / eval split
        random.seed(self.config.seed)
        random.shuffle(self.triplets)
        split = int(len(self.triplets) * (1 - self.config.eval_split))
        train_triplets = self.triplets[:split]
        eval_triplets  = self.triplets[split:]

        train_examples = [
            InputExample(texts=[t["anchor"], t["positive"], t["negative"]])
            for t in train_triplets
        ]
        eval_examples = [
            InputExample(texts=[t["anchor"], t["positive"], t["negative"]])
            for t in eval_triplets
        ]

        train_loader = STDataLoader(
            train_examples,
            shuffle=True,
            batch_size=self.config.batch_size,
        )

        loss_fn = losses.TripletLoss(model=self.model)

        # Evaluator — cosine similarity on eval pairs
        from sentence_transformers.evaluation import TripletEvaluator
        evaluator = TripletEvaluator.from_input_examples(
            eval_examples, name="rag-retriever-eval"
        )

        total_steps = len(train_loader) * self.config.epochs
        logger.info(f"Training for {self.config.epochs} epochs / {total_steps} steps...")

        self.model.fit(
            train_objectives=[(train_loader, loss_fn)],
            evaluator=evaluator,
            epochs=self.config.epochs,
            warmup_steps=self.config.warmup_steps,
            output_path=out,
            optimizer_params={"lr": self.config.learning_rate},
            show_progress_bar=True,
        )

        logger.info(f"Retriever saved to: {out}")
        return self

    def get_retriever_fn(self, top_k: int = 5):
        """
        Returns a retriever callable compatible with RAGDatasetLoader.to_ragas_dataset().
        Builds an in-memory FAISS index over the dataset contexts.

        fn(query: str) -> list[str]
        """
        if self.model is None:
            raise RuntimeError("Train the model first or load a saved model.")

        try:
            import faiss
            import numpy as np
        except ImportError:
            raise ImportError("pip install faiss-cpu")

        contexts = list(self.df["context"].unique())
        logger.info(f"Encoding {len(contexts)} contexts for FAISS index...")
        embeddings = self.model.encode(contexts, show_progress_bar=True, convert_to_numpy=True)

        # L2-normalise → inner product == cosine similarity
        faiss.normalize_L2(embeddings)
        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)

        def retriever_fn(query: str) -> list[str]:
            q_emb = self.model.encode([query], convert_to_numpy=True)
            faiss.normalize_L2(q_emb)
            _, indices = index.search(q_emb, top_k)
            return [contexts[i] for i in indices[0] if i < len(contexts)]

        return retriever_fn


# ---------------------------------------------------------------------------
# Generator fine-tuner
# ---------------------------------------------------------------------------

class GeneratorFineTuner:
    """
    Fine-tunes a seq2seq or causal LM generator using SFT (supervised
    fine-tuning) via HuggingFace Trainer.

    Each training example is:
        input  — prompt_template filled with {question} and {context}
        target — gold answer string
    """

    def __init__(self, df: pd.DataFrame, config: Optional[GeneratorTrainingConfig] = None):
        self.df = df.copy()
        self.config = config or GeneratorTrainingConfig()
        self.train_dataset = None
        self.eval_dataset  = None
        self.model         = None
        self.tokenizer     = None

    # ------------------------------------------------------------------
    # Step 1 — Build training examples
    # ------------------------------------------------------------------

    def prepare_training_data(self) -> "GeneratorFineTuner":
        """
        Convert the dataframe into tokenised HuggingFace datasets.
        Returns self for chaining.
        """
        try:
            from datasets import Dataset
            from transformers import AutoTokenizer
        except ImportError:
            raise ImportError("pip install transformers datasets")

        logger.info("Preparing generator training data...")

        query_col = "paraphrase" if self.config.use_paraphrases else "question"

        records = []
        for _, row in self.df.iterrows():
            prompt = self.config.prompt_template.format(
                question=row[query_col],
                context=row["context"],
            )
            records.append({"input_text": prompt, "target_text": row["answer"]})

        full_ds = Dataset.from_list(records)

        # Train / eval split
        split = full_ds.train_test_split(
            test_size=self.config.eval_split,
            seed=self.config.seed,
        )

        logger.info(f"Loading tokenizer: {self.config.base_model}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.base_model)

        def tokenize(batch):
            model_inputs = self.tokenizer(
                batch["input_text"],
                max_length=self.config.max_input_length,
                truncation=True,
                padding="max_length",
            )
            labels = self.tokenizer(
                batch["target_text"],
                max_length=self.config.max_target_length,
                truncation=True,
                padding="max_length",
            )
            # Mask padding tokens in labels so they don't contribute to loss
            label_ids = [
                [(l if l != self.tokenizer.pad_token_id else -100) for l in lab]
                for lab in labels["input_ids"]
            ]
            model_inputs["labels"] = label_ids
            return model_inputs

        logger.info("Tokenising datasets...")
        self.train_dataset = split["train"].map(tokenize, batched=True)
        self.eval_dataset  = split["test"].map(tokenize, batched=True)

        logger.info(
            f"Train: {len(self.train_dataset)} examples | "
            f"Eval: {len(self.eval_dataset)} examples"
        )
        return self

    # ------------------------------------------------------------------
    # Step 2 — Train
    # ------------------------------------------------------------------

    def train(self, output_dir: Optional[str] = None) -> "GeneratorFineTuner":
        """
        Fine-tune the generator. Saves the model and tokenizer to output_dir.
        Returns self for chaining.
        """
        try:
            from transformers import (
                AutoModelForSeq2SeqLM,
                AutoModelForCausalLM,
                Seq2SeqTrainer,
                Seq2SeqTrainingArguments,
                DataCollatorForSeq2Seq,
                EarlyStoppingCallback,
            )
        except ImportError:
            raise ImportError("pip install transformers accelerate")

        if self.train_dataset is None:
            raise RuntimeError("Call prepare_training_data() before train().")

        out = output_dir or self.config.output_dir
        os.makedirs(out, exist_ok=True)

        logger.info(f"Loading model: {self.config.base_model}")
        # Auto-detect seq2seq vs causal — seq2seq covers T5, BART, etc.
        try:
            self.model = AutoModelForSeq2SeqLM.from_pretrained(self.config.base_model)
            is_seq2seq = True
        except Exception:
            self.model = AutoModelForCausalLM.from_pretrained(self.config.base_model)
            is_seq2seq = False

        logger.info(f"Model type: {'seq2seq' if is_seq2seq else 'causal LM'}")

        data_collator = DataCollatorForSeq2Seq(
            tokenizer=self.tokenizer,
            model=self.model,
            padding=True,
        )

        training_args = Seq2SeqTrainingArguments(
            output_dir=out,
            num_train_epochs=self.config.epochs,
            per_device_train_batch_size=self.config.batch_size,
            per_device_eval_batch_size=self.config.batch_size,
            learning_rate=self.config.learning_rate,
            warmup_ratio=self.config.warmup_ratio,
            weight_decay=self.config.weight_decay,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            predict_with_generate=is_seq2seq,
            logging_steps=50,
            seed=self.config.seed,
            report_to="none",       # swap to "wandb" or "tensorboard" as needed
        )

        trainer = Seq2SeqTrainer(
            model=self.model,
            args=training_args,
            train_dataset=self.train_dataset,
            eval_dataset=self.eval_dataset,
            tokenizer=self.tokenizer,
            data_collator=data_collator,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
        )

        logger.info("Starting generator training...")
        trainer.train()

        self.model.save_pretrained(out)
        self.tokenizer.save_pretrained(out)
        logger.info(f"Generator saved to: {out}")
        return self

    def get_generator_fn(self, max_new_tokens: int = 64):
        """
        Returns a generator callable compatible with RAGDatasetLoader.to_ragas_dataset().

        fn(query: str, contexts: list[str]) -> str
        """
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Train the model first or load a saved model.")

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(device)
        self.model.eval()

        def generator_fn(query: str, contexts: list[str]) -> str:
            combined_context = " ".join(contexts)
            prompt = self.config.prompt_template.format(
                question=query,
                context=combined_context,
            )
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                max_length=self.config.max_input_length,
                truncation=True,
            ).to(device)

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    num_beams=4,
                    early_stopping=True,
                )

            return self.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

        return generator_fn


# ---------------------------------------------------------------------------
# End-to-end orchestrator
# ---------------------------------------------------------------------------

class RAGFineTuner:
    """
    Convenience class that orchestrates retriever + generator fine-tuning
    and wires everything back to the RAGDatasetLoader for final RAGAS eval.
    """

    def __init__(
        self,
        loader,                                          # RAGDatasetLoader instance
        retriever_config: Optional[RetrieverTrainingConfig] = None,
        generator_config: Optional[GeneratorTrainingConfig] = None,
    ):
        self.loader   = loader
        self.retriever_tuner = RetrieverFineTuner(loader.df, retriever_config)
        self.generator_tuner = GeneratorFineTuner(loader.df, generator_config)

    def train_retriever(self) -> "RAGFineTuner":
        self.retriever_tuner.prepare_triplets().train()
        return self

    def train_generator(self) -> "RAGFineTuner":
        self.generator_tuner.prepare_training_data().train()
        return self

    def train_all(self) -> "RAGFineTuner":
        logger.info("=== Fine-tuning Retriever ===")
        self.train_retriever()
        logger.info("=== Fine-tuning Generator ===")
        self.train_generator()
        return self

    def evaluate(self, metrics=None) -> pd.DataFrame:
        """
        Build a RAGAS dataset using the fine-tuned retriever + generator
        and return evaluation scores.
        """
        from rag_dataset_loader import run_ragas_evaluation

        retriever_fn = self.retriever_tuner.get_retriever_fn()
        generator_fn = self.generator_tuner.get_generator_fn()

        ragas_ds = self.loader.to_ragas_dataset(
            retriever_fn=retriever_fn,
            generator_fn=generator_fn,
        )
        return run_ragas_evaluation(ragas_ds, metrics=metrics)


# ---------------------------------------------------------------------------
# Quick-start example
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from rag_dataset_loader import RAGDatasetLoader

    # 1. Load dataset
    loader = RAGDatasetLoader("your_dataset.csv").load()
    loader.print_report()

    # 2. Configure (optional — defaults are sensible)
    retriever_config = RetrieverTrainingConfig(
        epochs=3,
        batch_size=16,
        negatives_strategy="intra_question",
        num_hard_negatives=3,
    )
    generator_config = GeneratorTrainingConfig(
        base_model="google/flan-t5-base",
        epochs=3,
        batch_size=8,
        use_paraphrases=True,
    )

    # 3. Train both components
    tuner = RAGFineTuner(loader, retriever_config, generator_config)
    tuner.train_all()

    # 4. Evaluate with RAGAS
    scores = tuner.evaluate()
    print("\nPost fine-tuning RAGAS scores:")
    print(scores.to_string())
