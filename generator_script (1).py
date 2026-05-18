
'''
How to use incase mr Ludvig or mr Bertil want to try this out :)
Start by defining the training config, ex:
config = GeneratorTrainingConfig(
    output_dir="models/fintune/test"
    epochs=3,
    batch_size=8,
    learning_rate=3e-5,
    report_to="wandb eller comet eller va fasen vi vill köra",
    run_name="namn_pa_korningen"
    use_paraphrases=False,   #set True om vi vill använda paraphrase Q's 
)
Next we define the generator and train it, ex:
my_model = AutoModelForCausalLM.from_pretrained("my-local-checkpoint") can be used if we've already done some training and want to load it

gen = Generator(
    training=train_df,
    validation=val_df,
    model=my_model,       #skips loading from config.base_model, if we want to train from scratch we skip this
).prepare_training_data().train()


Another ex:
gen = (
    Generator(
        training=train_df,
        validation=val_df,
        eval_para=False,     #set True to use paraphrases in validation too
        config=config,
    )
    .prepare_training_data()
    .train()
)


Once training is done, or we have loaded a model we do for example:
answer = gen.generate(
    question="What is the capital of France?",
    context="France is a country in Western Europe. Its capital is Paris.",
)
print(answer)
'''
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
@dataclass
class GeneratorTrainingConfig:
    """Hyperparameters for generator fine-tuning."""
    base_model: str        = "HuggingFaceTB/SmolLM2-360M-Instruct"
    output_dir: str        = "models/finetune/generator"
    logging_steps: int     = 50           #How often we log everything
    epochs: int            = 3
    batch_size: int        = 8
    learning_rate: float   = 3e-5
    warmup_ratio: float    = 0.03
    max_input_length: int  = 512
    max_target_length: int = 64
    report_to:    str = "none"            #What logging program we want to use, wandb, comet, tensorbord etc
    run_name:     str = "generator-smollm2" 
    project_name: str = "generator-project"
    weight_decay: float    = 0.01
    seed: int              = 42
    save_total_limit:       int  = 1     #How many checkpoints we want to save(1 saves the best, 2 saves the second best as well)
       # "epoch", "steps", or "no"             Might have to add this if we notice that it takes to long between saves
    eval_strategy: str = "epoch"
    eval_steps:    int = 50
            # only used when save_strategy="steps"
    #If we change this, change it in SFTConfig to apply it, best would be to add save_strategy = self.config-save_strategy etc.
    load_best_model_at_end: bool = True  #Determines if we load the best checkpoint at the end
    use_paraphrases: bool  = False
    system_prompt: str     = "You are a helpful AI assistant named SmolLM, trained by Hugging Face.\n\n" #Added this back since self.tokenizer.apply_chat_template does does not apply this, it applies EOL and stuff like that to format it like it needs to.
    prompt_template: str   = (
        "Answer the question using only the context below.\n\n"
        "Context: {context}\n\n"
        "Question: {question}\n\n"
        "Answer:"
    )

    def __post_init__(self):
        # eval and save strategy must always match
        self.save_strategy = "best"
        self.save_steps = self.eval_steps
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
            df = df.dropna(subset=["question", "answer", "context"]).reset_index(drop=True)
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
    
        vocab_size = self.tokenizer.vocab_size
    
        # Replace -100 in labels before any casting
        labels = np.where(labels != -100, labels, self.tokenizer.pad_token_id)
    
        # Clip to valid token range and cast both to int32, then to Python lists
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
    # Step 2  Train
    # ------------------------------------------------------------------

    def train(self) -> "Generator":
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
            output_dir                  = self.config.output_dir,
            num_train_epochs            = self.config.epochs,
            per_device_train_batch_size = self.config.batch_size,
            per_device_eval_batch_size  = self.config.batch_size,
            learning_rate               = self.config.learning_rate,
            warmup_ratio                = self.config.warmup_ratio,
            weight_decay                = self.config.weight_decay,
            eval_strategy               = self.config.eval_strategy,
            save_strategy               = self.config.save_strategy,
            metric_for_best_model       = "eval_loss",
            seed                        = self.config.seed,
            logging_strategy            = self.config.eval_strategy,                      # log every N steps
            logging_steps               = self.config.logging_steps,
            dataset_text_field          = "text",       
            max_length                  = self.config.max_input_length + self.config.max_target_length,  
            report_to                   = self.config.report_to,
            run_name                    = self.config.run_name,
            completion_only_loss        = True,
            save_total_limit       = self.config.save_total_limit,
            load_best_model_at_end = self.config.load_best_model_at_end,
        )
    
        trainer = SFTTrainer(
            model            = self.model,
            args             = sft_config,
            train_dataset    = self.train_dataset,
            eval_dataset     = self.eval_dataset,
            processing_class = self.tokenizer,          
            peft_config      = lora_config,
            compute_metrics  = self.compute_metrics,
            preprocess_logits_for_metrics = self._preprocess_logits,
        )
    
        trainer.train()
        self.model = trainer.model
        return self
    def _preprocess_logits(self, logits, labels):
        return logits.argmax(dim=-1).to(torch.int32)
    def generate(self, question: str, context: str, max_new_tokens: int = 64) -> str:
        prompt = self.config.prompt_template.format(
            question=question,
            context=context,
        )
        messages = [{"role": "system", "content": self.config.system_prompt}, {"role": "user", "content": prompt}]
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