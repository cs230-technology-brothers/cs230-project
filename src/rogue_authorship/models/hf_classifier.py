"""A transformer encoder fine-tuned as a 2-label sequence classifier, on a hub model or from
scratch.

With `BASE_MODEL` (any hub encoder with a sequence-classification head) the hub model and its tokenizer are used. With
`BASE_MODEL = None`, a cased WordPiece tokenizer (`VOCAB_SIZE`) and DistilBERT at its default size are first trained
with masked language modelling on the run's `pretrain_corpus.parquet` (train split only). Fine-tuning keeps every human
train row and at most `AI_PER_HUMAN` AI rows per human row, weights the loss inversely to class frequency, scores dev
after each epoch and keeps the epoch with the best dev AUROC. Each training run starts from `set_seed(SEED)`, so a model
depends on its config only. Finished steps are loaded from the run dir; interrupted training continues from its last
checkpoint.

The model is saved as `<unit>__<name>/` (safetensors, tokenizer), which Predictor loads; score() is the one scoring
loop of training-time evaluation and serving. The fine-tuning recipe's parts (finetune_sample, class_weights,
weighted_loss, training_args, dev_auroc) are public so that a notebook can train with the same code as fit().

The serving path (HFClassifier.load and score, tokenizer_for) imports only torch and the transformers model and
tokenizer classes. The training-only packages (`datasets`, and `accelerate` through Trainer) are imported inside the
functions that train, so a server image can leave them out (tests/authorship/test_predict.py blocks them).
"""

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import torch
from torch.nn.functional import cross_entropy
from transformers import AutoModelForSequenceClassification, AutoTokenizer, PreTrainedTokenizerFast

from rogue_authorship import UNITS
from rogue_authorship.models.base import HF_FILES, Model

if TYPE_CHECKING:
    from datasets import Dataset
    from transformers import TrainingArguments

torch.set_float32_matmul_precision("high")  # TF32 for SetFit's fp32 training


def tag(config: dict) -> str:
    """The encoder's part of model names: the hub id with / as _, or "scratch"."""
    return "scratch" if config["BASE_MODEL"] is None else config["BASE_MODEL"].replace("/", "_")


def tokenizer_for(config: dict, run_dir: Path) -> PreTrainedTokenizerFast:
    """The hub model's tokenizer, or a WordPiece tokenizer trained on the pretraining corpus (saved to tokenizer/)."""
    from tokenizers.implementations import BertWordPieceTokenizer
    from tokenizers.processors import BertProcessing

    directory = Path(run_dir) / "tokenizer"
    if config["BASE_MODEL"] is not None or directory.exists():
        loaded = AutoTokenizer.from_pretrained(config["BASE_MODEL"] or directory)
        assert isinstance(loaded, PreTrainedTokenizerFast)
        tokenizer = loaded
    else:
        corpus = pd.read_parquet(Path(run_dir) / "pretrain_corpus.parquet")["text"]
        wordpiece = BertWordPieceTokenizer(lowercase=False, strip_accents=False)
        wordpiece.train_from_iterator(
            corpus, vocab_size=config["VOCAB_SIZE"], special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
        )
        vocab = wordpiece.get_vocab()
        wordpiece.post_processor = BertProcessing(("[SEP]", vocab["[SEP]"]), ("[CLS]", vocab["[CLS]"]))
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=wordpiece._tokenizer,
            pad_token="[PAD]",
            unk_token="[UNK]",
            cls_token="[CLS]",
            sep_token="[SEP]",
            mask_token="[MASK]",
            model_max_length=config["MAX_LEN"],
            model_input_names=["input_ids", "attention_mask"],
        )
        tokenizer.save_pretrained(directory)
    ids = tokenizer("ls")["input_ids"]
    assert ids[0] == tokenizer.cls_token_id and ids[-1] == tokenizer.sep_token_id, "tokenizer adds no [CLS]/[SEP]"
    return tokenizer


def tokenized(tokenizer, texts, max_len: int, labels=None) -> "Dataset":
    from datasets import Dataset, disable_progress_bars

    disable_progress_bars()
    data = {"text": list(texts)} | ({} if labels is None else {"label": list(labels)})
    return Dataset.from_dict(data).map(
        lambda b: tokenizer(b["text"], truncation=True, max_length=max_len), batched=True, remove_columns="text"
    )


def encoder_state(config: dict, run_dir: Path) -> list[Path]:
    """What encoder() reuses once built: with no hub model, the tokenizer and MLM trained on the run's train texts."""
    run_dir = Path(run_dir)
    return [] if config["BASE_MODEL"] is not None else [run_dir / d for d in ("tokenizer", "mlm_checkpoints", "mlm")]


def encoder(config: dict, run_dir: Path) -> tuple[PreTrainedTokenizerFast, str]:
    """(tokenizer, the encoder to fine-tune): the hub model, or `mlm/` after MLM pretraining (done once per run)."""
    from datasets import disable_progress_bars

    disable_progress_bars()  # SetFit builds its datasets after calling this
    run_dir = Path(run_dir)
    tokenizer = tokenizer_for(config, run_dir)
    mlm_dir = run_dir / "mlm"
    if config["BASE_MODEL"] is None and not mlm_dir.exists():
        from transformers import (
            DataCollatorForLanguageModeling,
            DistilBertConfig,
            DistilBertForMaskedLM,
            Trainer,
            TrainingArguments,
            set_seed,
        )
        from transformers.trainer_utils import get_last_checkpoint

        set_seed(config["SEED"])
        corpus = pd.read_parquet(run_dir / "pretrain_corpus.parquet")["text"]
        eval_texts = corpus.sample(frac=config["PRETRAIN_EVAL_FRAC"], random_state=config["SEED"])
        mlm = DistilBertForMaskedLM(DistilBertConfig(vocab_size=len(tokenizer), pad_token_id=tokenizer.pad_token_id))
        checkpoints = run_dir / "mlm_checkpoints"
        args = TrainingArguments(
            output_dir=str(checkpoints),
            num_train_epochs=config["PRETRAIN_EPOCHS"],
            max_steps=config["MAX_STEPS"],
            per_device_train_batch_size=config["PRETRAIN_BATCH_SIZE"],
            per_device_eval_batch_size=config["PRETRAIN_BATCH_SIZE"],
            learning_rate=config["PRETRAIN_LR"],
            warmup_steps=config["PRETRAIN_WARMUP"],
            weight_decay=config["WEIGHT_DECAY"],
            train_sampling_strategy="group_by_length",
            logging_steps=0.01,
            eval_strategy="steps",
            eval_steps=0.05,
            save_strategy="epoch",
            save_total_limit=1,
            bf16=True,
            report_to="none",
            seed=config["SEED"],
            disable_tqdm=True,
        )
        trainer = Trainer(
            model=mlm,
            args=args,
            train_dataset=tokenized(tokenizer, corpus.drop(eval_texts.index), config["MAX_LEN"]),
            eval_dataset=tokenized(tokenizer, eval_texts, config["MAX_LEN"]),
            data_collator=DataCollatorForLanguageModeling(tokenizer, mlm_probability=config["MLM_PROBABILITY"]),
        )
        result = trainer.train(
            resume_from_checkpoint=get_last_checkpoint(str(checkpoints)) if checkpoints.exists() else None
        )
        print(
            f"{result.global_step:,} steps in {result.metrics['train_runtime'] / 60:.1f} min "
            f"({result.metrics['train_steps_per_second']:.2f} steps/s); "
            f"eval loss {trainer.evaluate()['eval_loss']:.3f}"
        )
        trainer.save_model(str(mlm_dir))
        tokenizer.save_pretrained(mlm_dir)
        pd.DataFrame(trainer.state.log_history).to_csv(run_dir / "mlm_log.csv", index=False)
    return tokenizer, config["BASE_MODEL"] or str(mlm_dir)


def finetune_sample(train: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Every human train row and at most AI_PER_HUMAN AI rows per human row (sampled with SEED)."""
    human, ai = train[train["label"] == 0], train[train["label"] == 1]
    n = min(len(ai), config["AI_PER_HUMAN"] * len(human))
    return pd.concat([human, ai.sample(n=n, random_state=config["SEED"])])


def class_weights(labels) -> torch.Tensor:
    """Cross-entropy weights inversely proportional to class frequency, n / (2 n_class): each class weighs half."""
    return torch.tensor(len(labels) / (2 * np.bincount(labels)), dtype=torch.float32)


def weighted_loss(weight: torch.Tensor):
    """A Trainer `compute_loss_func`: cross-entropy over the (human, AI) logits with class weights."""

    def loss(outputs, labels, num_items_in_batch=None):
        return cross_entropy(outputs.logits.float(), labels, weight=weight.to(outputs.logits.device))

    return loss


def dev_auroc(prediction) -> dict[str, float]:
    """A Trainer `compute_metrics`: dev AUROC of the log-odds logit(AI) - logit(human), to pick the best epoch."""
    from sklearn.metrics import roc_auc_score

    logits = prediction.predictions
    return {"auroc": roc_auc_score(prediction.label_ids, logits[:, 1] - logits[:, 0])}


def training_args(config: dict, output_dir: Path) -> "TrainingArguments":
    """Fine-tuning settings: FINETUNE_* epochs, batch size, LR and warmup, bf16, dev scored and a checkpoint saved
    each epoch, and the checkpoint with the best dev AUROC loaded at the end."""
    from transformers import TrainingArguments

    return TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=config["FINETUNE_EPOCHS"],
        max_steps=config["MAX_STEPS"],
        per_device_train_batch_size=config["FINETUNE_BATCH_SIZE"],
        per_device_eval_batch_size=256,
        learning_rate=config["FINETUNE_LR"],
        warmup_steps=config["FINETUNE_WARMUP"],
        weight_decay=config["WEIGHT_DECAY"],
        logging_steps=0.02,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="auroc",
        bf16=True,
        report_to="none",
        seed=config["SEED"],
        disable_tqdm=True,
    )


class HFClassifier(Model):
    kind = "hf_classifier"
    pickle_free = True  # safetensors weights, JSON tokenizer

    @classmethod
    def names(cls, config: dict) -> list[tuple[str, str]]:
        return [(unit, f"distilbert_{tag(config)}") for unit in UNITS]

    def path(self, run_dir: Path) -> Path:
        return Path(run_dir) / f"{self.unit}__{self.name}"

    def files(self) -> list[str]:
        return [f"{self.unit}__{self.name}/{name}" for name in HF_FILES]

    def resume_state(self, run_dir: Path) -> list[Path]:
        return [*encoder_state(self.config, run_dir), Path(run_dir) / f"{self.unit}__{self.name}_checkpoints"]

    def fit(self, train: pd.DataFrame, dev: pd.DataFrame, run_dir: Path) -> None:
        from transformers import DataCollatorWithPadding, Trainer, set_seed
        from transformers.trainer_utils import get_last_checkpoint

        config, run_dir = self.config, Path(run_dir)
        tokenizer, model_dir = encoder(config, run_dir)
        # the classification head's init draws from the global RNG: seed here, so a model depends on its config only
        set_seed(config["SEED"])
        sample = finetune_sample(train, config)
        final, checkpoints = self.path(run_dir), run_dir / f"{self.unit}__{self.name}_checkpoints"
        args = training_args(config, checkpoints)
        trainer = Trainer(
            model=AutoModelForSequenceClassification.from_pretrained(model_dir, num_labels=2),
            args=args,
            train_dataset=tokenized(tokenizer, sample["text"], config["MAX_LEN"], sample["label"]),
            eval_dataset=tokenized(tokenizer, dev["text"], config["MAX_LEN"], dev["label"]),
            data_collator=DataCollatorWithPadding(tokenizer),
            compute_metrics=dev_auroc,
            compute_loss_func=weighted_loss(class_weights(sample["label"])),
        )
        print(f"{self.unit}: fine-tuning on {sample['label'].value_counts().sort_index().to_dict()} (human, AI)")
        # resumes an interrupted fit; a finished one's checkpoints restore the same model (delete them to retrain)
        last = get_last_checkpoint(str(checkpoints)) if checkpoints.exists() else None
        if last:
            print(f"{self.unit}: resuming from {last} (delete {checkpoints.name}/ to train from scratch)")
        result = trainer.train(resume_from_checkpoint=last)
        print(
            f"{result.global_step:,} steps in {result.metrics['train_runtime'] / 60:.1f} min; "
            f"best dev AUROC {trainer.state.best_metric:.4f} at {trainer.state.best_model_checkpoint}"
        )
        trainer.save_model(str(final))
        pd.DataFrame(trainer.state.log_history).to_csv(run_dir / f"{self.unit}__{self.name}_log.csv", index=False)
        del trainer
        torch.cuda.empty_cache()

    def load(self, run_dir: Path) -> "HFClassifier":
        """Weights from safetensors only (no pickle); bf16 autocast on a GPU with native bf16, else fp32."""
        path = self.path(run_dir)
        self.torch_device = torch.device(self.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.bf16 = self.torch_device.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
        tokenizer = AutoTokenizer.from_pretrained(path)
        assert tokenizer is not None, path
        self.tokenizer = tokenizer
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(path, use_safetensors=True).to(self.torch_device).eval()
        )
        return self

    @torch.inference_mode()
    def logits(self, texts: Sequence[str], batch_size: int = 256) -> torch.Tensor:
        """float32 logits (human, AI) of cleaned texts, truncated to MAX_LEN tokens, padded per batch."""
        out = []
        for i in range(0, len(texts), batch_size):
            # as numpy: the same int64 arrays, and np.asarray reads the tokenizer's lists faster than torch.tensor
            batch = self.tokenizer(
                list(texts[i : i + batch_size]),
                truncation=True,
                max_length=self.config["MAX_LEN"],
                padding=True,
                return_tensors="np",
            )
            inputs = {name: torch.from_numpy(array).to(self.torch_device) for name, array in batch.items()}
            with torch.autocast(self.torch_device.type, dtype=torch.bfloat16, enabled=self.bf16):
                # left on the device: .cpu() here would wait for the GPU before the next batch is tokenized
                out.append(self.model(**inputs).logits.float())
        return torch.cat([torch.zeros((0, 2)), *(scored.cpu() for scored in out)])

    def score(self, texts: Sequence[str], batch_size: int = 256) -> np.ndarray:
        logits = self.logits(texts, batch_size)
        return (logits[:, 1] - logits[:, 0]).numpy().astype(np.float64)

    def proba(self, texts: Sequence[str]) -> np.ndarray:
        return torch.softmax(self.logits(texts), dim=-1)[:, 1].numpy()
