#!pip install evaluate sacrebleu nltk
#!pip install evaluate sacrebleu nltk trl peft datasets transformers
#!pip install comet_ml
from comet_ml import Experiment
from generator_script import Generator, GeneratorTrainingConfig
import pandas as pd
from dataclasses import asdict
from datetime import datetime
print("klar")
print("klar2")
run_name = datetime.now().strftime("plain-%Y%m%d-%H%M%S")
train_df = pd.read_csv("/home/jovyan/Project/Data/train_data.csv")
val_df   = pd.read_csv("/home/jovyan/Project/Data/val_data.csv")
config = GeneratorTrainingConfig(
    output_dir      = f"Models/plain/{run_name}",
    logging_steps   = 1,
    epochs          = 2,
    batch_size      = 4,
    learning_rate   = 3e-5,
    use_paraphrases = False,
    report_to       = "comet_ml",
    run_name        = run_name,
)

experiment = Experiment(
    api_key          = "lZ6VM5qo8Rz8JKYXjXVS3zWzs",
    project_name     = "D7047E/Project",
    experiment_name  = run_name,
)
experiment.log_parameters(asdict(config))
print("klar utan paraphrase(plain)")

gen = (
    Generator(
        training=train_df,
        validation=val_df,
        config=config,
    )
    .prepare_training_data()
    .train()
)
experiment.end()