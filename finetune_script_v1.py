import pandas as pd
import numpy as np
import evaluate
from dataclasses import dataclass, field
from typing import Optional
from datetime import datetime
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import Dataset
from trl import SFTTrainer, SFTConfig
from peft import LoraConfig
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class GeneratorTrainingConfig:
    """Hyperparameters for generator fine-tuning."""
    base_model:             str   = "HuggingFaceTB/SmolLM2-360M-Instruct"
    output_dir:             str   = "models/finetune/generator"
    logging_steps:          int   = 50           # How often we log everything
    logging_strategy:       str   = "steps"
    epochs:                 int   = 3
    batch_size:             int   = 8
    learning_rate:          float = 3e-5
    warmup_ratio:           float = 0.03
    max_input_length:       int   = 512
    max_target_length:      int   = 64
    report_to:              str   = "none"       # "wandb", "comet_ml", "tensorboard", "none"
    project_name:           str   = "generator-project"
    weight_decay:           float = 0.01
    seed:                   int   = 42
    save_total_limit:       int   = 1            # 1 = only keep best checkpoint
    eval_strategy:          str   = "epoch"      # "epoch" or "steps"
    eval_steps:             int   = 50           # only used when eval_strategy="steps"
    eval_batch_size:        int   = 1            # keep low to avoid OOM during evaluation
    eval_accumulation_steps: int  = 4            # offload predictions to CPU every N steps
    load_best_model_at_end: bool  = True
    use_paraphrases:        bool  = False
    system_prompt:          str   = "You are a helpful AI assistant named SmolLM, trained by Hugging Face.\n\n"
    prompt_template:        str   = (
        "Answer the question using only the context below.\n\n"
        "Context: {context}\n\n"
        "Question: {question}\n\n"
        "Answer:"
    )
    run_name: str = field(
        default_factory=lambda: datetime.now().strftime("generator-%Y%m%d-%H%M%S")
    )

    def __post_init__(self):
        # save_strategy must always match eval_strategy
        self.save_strategy = self.eval_strategy
        self.save_steps    = self.eval_steps


class Generator:
    """
    Fine-tunes a causal LM generator using SFT (supervised fine-tuning)
    via HuggingFace TRL's SFTTrainer.

    Each training example is:
        input  — prompt_template filled with {question} and {context}
        target — gold answer string
    """

    def __init__(
        self,
        training:   pd.DataFrame,
        validation: pd.DataFrame,
        eval_para:  Optional[bool] = False,
        config:     Optional[GeneratorTrainingConfig] = None,
        model=None,
    ):
        self.training   = training.copy()
        self.validation = validation.copy()
        self.config     = config or GeneratorTrainingConfig()
        self.eval_para  = eval_para or False

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.base_model)
        self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load model — use provided model or load from config
        if model is not None:
            self.model = model.to(device)
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.config.base_model
            ).to(device)

        self.train_dataset = None  # populated in prepare_training_data()
        self.eval_dataset  = None

        # Metrics
        self.bleu   = evaluate.load("sacrebleu")
        self.meteor = evaluate.load("meteor")

    # ------------------------------------------------------------------
    # Step 1 — Build training examples
    # ------------------------------------------------------------------
    def prepare_training_data(self) -> "Generator":

        ANSWER_COL  = "answer"
        CONTEXT_COL = "context"

        def build_records(df: pd.DataFrame, use_para: bool) -> list:
            records = []
            for _, row in df.iterrows():
                if not use_para:
                    questions = [row["question"]]
                else:
                    para_cols = [
                        c for c in
                        ["paraphrase_1", "paraphrase_2", "paraphrase_3",
                         "paraphrase_4", "paraphrase_5"]
                        if c in df.columns
                    ]
                    questions = [row[c] for c in para_cols if pd.notna(row[c])]

                    # Fallback to main question if no paraphrase columns found
                    if not questions:
                        print(
                            "Warning: use_para=True but no paraphrase columns found, "
                            "falling back to 'question' column."
                        )
                        questions = [row["question"]]

                for q in questions:
                    prompt = self.config.prompt_template.format(
                        question=q,
                        context=row[CONTEXT_COL],
                    )
                    messages = [
                        {"role": "system", "content": self.config.system_prompt},
                        {"role": "user",   "content": prompt},
                    ]
                    formatted = self.tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    records.append({
                        "input_text":  formatted,
                        "target_text": row[ANSWER_COL],
                        "text":        formatted + row[ANSWER_COL].strip() + self.tokenizer.eos_token,
                    })
            return records

        train_records = build_records(self.training,   self.config.use_paraphrases)
        val_records   = build_records(self.validation, self.eval_para)

        # Guard against empty datasets
        if len(train_records) == 0:
            raise ValueError(
                "Training dataset is empty — check your dataframe columns."
            )
        if len(val_records) == 0:
            raise ValueError(
                "Validation dataset is empty — check your dataframe columns "
                "or set eval_para=False."
            )

        self.train_dataset = Dataset.from_list(train_records)
        self.eval_dataset  = Dataset.from_list(val_records)

        print(f"Train examples : {len(self.train_dataset)}")
        print(f"Val   examples : {len(self.eval_dataset)}")
        return self

    # ------------------------------------------------------------------
    # Step 2 — Metrics
    # ------------------------------------------------------------------
    def _preprocess_logits(self, logits, labels):

        return logits.argmax(dim=-1).to(torch.int32)

    def compute_metrics(self, eval_pred) -> dict:
        predictions, labels = eval_pred

        vocab_size = self.tokenizer.vocab_size

        # Replace -100 (masked prompt tokens) before decoding
        labels = np.where(labels != -100, labels, self.tokenizer.pad_token_id)

        # Clip to valid token range, cast to int32, convert to Python lists
        # (.tolist() converts numpy ints to Python ints for the Rust tokenizer backend)
        predictions = np.clip(predictions, 0, vocab_size - 1).astype(np.int32).tolist()
        labels      = np.clip(labels,      0, vocab_size - 1).astype(np.int32).tolist()

        decoded_preds  = self.tokenizer.batch_decode(predictions, skip_special_tokens=True)
        decoded_labels = self.tokenizer.batch_decode(labels,      skip_special_tokens=True)

        decoded_preds  = [p.strip() for p in decoded_preds]
        decoded_labels = [l.strip() for l in decoded_labels]

        bleu_score   = self.bleu.compute(
            predictions=decoded_preds,
            references=[[ref] for ref in decoded_labels],
        )
        meteor_score = self.meteor.compute(
            predictions=decoded_preds,
            references=decoded_labels,
        )

        return {
            "bleu":   round(bleu_score["score"],    4),
            "meteor": round(meteor_score["meteor"], 4),
        }

    # ------------------------------------------------------------------
    # Step 3 — Train
    # ------------------------------------------------------------------
    def train(self) -> "Generator":
        """Fine-tune with SFTTrainer and LoRA. Returns self for chaining."""
        if self.train_dataset is None or self.eval_dataset is None:
            raise RuntimeError("Call prepare_training_data() before train().")

        lora_config = LoraConfig(
            r=4,
            lora_alpha=8,
            lora_dropout=0.1,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "v_proj", "k_proj"],
        )

        sft_config = SFTConfig(
            output_dir                   = self.config.output_dir,
            num_train_epochs             = self.config.epochs,
            per_device_train_batch_size  = self.config.batch_size,
            per_device_eval_batch_size   = self.config.eval_batch_size,
            learning_rate                = self.config.learning_rate,
            warmup_ratio                 = self.config.warmup_ratio,
            weight_decay                 = self.config.weight_decay,
            eval_strategy                = self.config.eval_strategy,
            eval_steps                   = self.config.eval_steps,
            eval_accumulation_steps      = self.config.eval_accumulation_steps,
            save_strategy                = self.config.save_strategy,
            save_steps                   = self.config.save_steps,
            save_total_limit             = self.config.save_total_limit,
            metric_for_best_model        = "eval_loss",
            load_best_model_at_end       = self.config.load_best_model_at_end,
            seed                         = self.config.seed,
            logging_strategy             = self.config.logging_strategy,
            logging_steps                = self.config.logging_steps,
            dataset_text_field           = "text",
            max_length                   = self.config.max_input_length + self.config.max_target_length,
            report_to                    = self.config.report_to,
            run_name                     = self.config.run_name,
            completion_only_loss         = True,
        )

        trainer = SFTTrainer(
            model                         = self.model,
            args                          = sft_config,
            train_dataset                 = self.train_dataset,
            eval_dataset                  = self.eval_dataset,
            processing_class              = self.tokenizer,
            peft_config                   = lora_config,
            compute_metrics               = self.compute_metrics,
            preprocess_logits_for_metrics = self._preprocess_logits,
        )

        trainer.train()
        self.model = trainer.model
        return self

    # ------------------------------------------------------------------
    # Step 4 — Inference
    # ------------------------------------------------------------------
    def generate(self, question: str, context: str, max_new_tokens: int = 64) -> str:
        prompt = self.config.prompt_template.format(
            question=question,
            context=context,
        )
        messages = [
            {"role": "system", "content": self.config.system_prompt},
            {"role": "user",   "content": prompt},
        ]
        formatted = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(formatted, return_tensors="pt").to(device)
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                pad_token_id=self.tokenizer.eos_token_id,
                temperature=0.2,
                top_p=0.9,
                do_sample=True,
            )
        # Decode only the newly generated tokens (not the prompt)
        new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()