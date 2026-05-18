import pandas as pd
import numpy as np
import evaluate
from dataclasses import dataclass, field
from typing import Optional
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import Dataset
from trl import SFTTrainer, SFTConfig
from peft import LoraConfig
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"
checkpoint = "HuggingFaceTB/SmolLM2-360M-Instruct"
@dataclass
class GeneratorTrainingConfig:
    """Hyperparameters for generator fine-tuning."""
    base_model: str        = "HuggingFaceTB/SmolLM2-360M-Instruct"
    output_dir: str        = "models/generator"
    epochs: int            = 3
    batch_size: int        = 8
    learning_rate: float   = 3e-5
    warmup_ratio: float    = 0.03
    max_input_length: int  = 512
    max_target_length: int = 64
    weight_decay: float    = 0.01
    seed: int              = 42
    use_paraphrases: bool  = False
    system_prompt: str     = "You are a helpful AI assistant named SmolLM, trained by Hugging Face.\n\n"
    prompt_template: str   = (
        "Answer the question using only the context below.\n\n"
        "Context: {context}\n\n"
        "Question: {question}\n\n"
        "Answer:"
    )

class Generator:
    """
    Fine-tunes a causal LM generator using SFT (supervised fine-tuning)
    via HuggingFace TRL's SFTTrainer.

    Each training example is:
        input   prompt_template filled with {question} and {context}
        target  gold answer string
    """

    def __init__(
        self,
        training: pd.DataFrame,
        validation: pd.DataFrame,                        
        eval_para: Optional[bool] = False,               
        config: Optional[GeneratorTrainingConfig] = None,
        model=None,                                      
    ):
        self.training   = training.copy()
        self.validation = validation.copy()
        self.config     = config or GeneratorTrainingConfig()
        self.eval_para  = eval_para or False

        
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.base_model)
        self.tokenizer.pad_token = self.tokenizer.eos_token  # SmolLM2 has no pad token

        
        if model is not None:
            self.model = model.to(device)
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.config.base_model
            ).to(device)

        self.train_dataset = None  
        self.eval_dataset  = None

        # Metrics
        self.bleu   = evaluate.load("sacrebleu")
        self.meteor = evaluate.load("meteor")

    # ------------------------------------------------------------------
    # Step 1 Build training examples
    # ------------------------------------------------------------------
    def prepare_training_data(self) -> "Generator":
        """
        Convert the dataframes into tokenised HuggingFace Datasets.
        Returns self for chaining.
        """
        ANSWER_COL  = "answer"
        CONTEXT_COL = "context"

        
        def build_records(df: pd.DataFrame, use_para: bool) -> list[dict]:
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

                for q in questions:
                    prompt = self.config.prompt_template.format(
                        question=q,
                        context=row[CONTEXT_COL],)
                    messages = [{"role": "system", "content": self.config.system_prompt}, {"role": "user", "content": prompt}]
                    formatted = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    records.append({
                        "input_text":  formatted,
                        "target_text": row[ANSWER_COL],
                        "text": formatted + " " + row[ANSWER_COL] + self.tokenizer.eos_token,
                    })
            return records

        train_records = build_records(self.training,   self.config.use_paraphrases)
        val_records   = build_records(self.validation, self.eval_para)   #eval_para controls val set

        self.train_dataset = Dataset.from_list(train_records)
        self.eval_dataset  = Dataset.from_list(val_records)

        print(f"Train examples : {len(self.train_dataset)}")
        print(f"Val   examples : {len(self.eval_dataset)}")
        return self

    # ------------------------------------------------------------------
    # Step 2 Metrics
    # ------------------------------------------------------------------
    def compute_metrics(self, eval_pred) -> dict:
        predictions, labels = eval_pred

        labels = np.where(labels != -100, labels, self.tokenizer.pad_token_id)

        decoded_preds  = self.tokenizer.batch_decode(predictions, skip_special_tokens=True)
        decoded_labels = self.tokenizer.batch_decode(labels,      skip_special_tokens=True)

        # Strip whitespace
        decoded_preds  = [p.strip() for p in decoded_preds]
        decoded_labels = [l.strip() for l in decoded_labels]

        bleu_score   = self.bleu.compute(
            predictions=decoded_preds,
            references=[[ref] for ref in decoded_labels],   # sacrebleu expects list-of-lists
        )
        meteor_score = self.meteor.compute(
            predictions=decoded_preds,
            references=decoded_labels,
        )

        return {
            "bleu":   round(bleu_score["score"],       4),
            "meteor": round(meteor_score["meteor"],    4),
        }

    # ------------------------------------------------------------------
    # Step 2  Train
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
            output_dir            = self.config.output_dir,
            num_train_epochs      = self.config.epochs,
            per_device_train_batch_size = self.config.batch_size,
            per_device_eval_batch_size  = self.config.batch_size,
            learning_rate         = self.config.learning_rate,
            warmup_ratio          = self.config.warmup_ratio,
            weight_decay          = self.config.weight_decay,
            eval_strategy         = "epoch",
            save_strategy         = "best",
            metric_for_best_model = "bleu",
            predict_with_generate = True,
            max_seq_length        = self.config.max_input_length + self.config.max_target_length,
            seed                  = self.config.seed,
            logging_steps         = 50,
            dataset_text_field    = "text",   # the combined prompt+answer field
        )

        trainer = SFTTrainer(
            model           = self.model,
            args            = sft_config,
            train_dataset   = self.train_dataset,
            eval_dataset    = self.eval_dataset,
            tokenizer       = self.tokenizer,
            peft_config     = lora_config,
            compute_metrics = self.compute_metrics,
        )

        trainer.train()
        self.model = trainer.model   # keep the LoRA-adapted model
        return self
    def generate(self, question: str, context: str, max_new_tokens: int = 64) -> str:
        prompt = self.config.prompt_template.format(
            question=question,
            context=context,
        )
        messages = [
            {"role": "system", "content": self.config.system_prompt},
            {"role": "user",   "content": prompt},
        ]
        # fix 2: use apply_chat_template at inference too — must match training format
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
        new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()