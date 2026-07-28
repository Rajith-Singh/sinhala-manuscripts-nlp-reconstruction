"""
Word-level Masked Language Model for predicting missing words in context.
Loads pre-trained multilingual BERT/RoBERTa models (e.g. XLM-RoBERTa)
and supports fine-tuning on Sinhala text.
"""

from __future__ import annotations

import os
import torch
from pathlib import Path
from typing import Any

class SinhalaWordMLM:
    """
    Word-level Masked Language Model wrapping Hugging Face's transformers.
    Defaults to xlm-roberta-base which has strong native support for Sinhala.
    """

    def __init__(self, model_name: str = "xlm-roberta-base", device: str | None = None) -> None:
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = None
        self.model = None
        self.is_loaded = False
        self.mask_token = "<mask>"

    def load(self) -> bool:
        """Load tokenizer and model weights from disk or HF Hub."""
        try:
            from transformers import AutoModelForMaskedLM, AutoTokenizer
            print(f"Loading pre-trained Masked LM '{self.model_name}' on {self.device}...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForMaskedLM.from_pretrained(self.model_name).to(self.device)
            self.mask_token = self.tokenizer.mask_token or "<mask>"
            self.is_loaded = True
            print("✓ Word-level MLM loaded successfully.")
            return True
        except Exception as e:
            print(f"Warning: Failed to load pre-trained MLM model '{self.model_name}': {e}.")
            print("Running in fallback rule-based/mock MLM mode.")
            self.is_loaded = False
            return False

    def predict_masked_words(self, text_with_mask: str, top_k: int = 5) -> list[dict[str, Any]]:
        """
        Predict candidate replacement words for a masked token.
        Input text can use '▁', '[MASK]', '<mask>', '<MASK>', or '<mask >' as the mask placeholder.
        """
        if not self.is_loaded or self.model is None or self.tokenizer is None:
            # Model not loaded: return empty list rather than static fallback
            return []

        # Standardize mask string to the model's expected token
        standard_text = text_with_mask
        placeholders = ["▁", "[MASK]", "<mask>", "<MASK>", "<mask >"]
        for p in placeholders:
            if p in standard_text:
                standard_text = standard_text.replace(p, self.mask_token)

        if self.mask_token not in standard_text:
            # If no mask token exists, append one to the end
            standard_text = standard_text.strip() + " " + self.mask_token

        try:
            inputs = self.tokenizer(standard_text, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Find index of mask token
            input_ids = inputs["input_ids"][0]
            mask_token_id = self.tokenizer.mask_token_id
            mask_indices = (input_ids == mask_token_id).nonzero(as_tuple=True)[0]
            
            if len(mask_indices) == 0:
                return []
                
            mask_idx = mask_indices[0].item()

            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits
            
            # Get logits at the masked position
            mask_logits = logits[0, mask_idx]
            probs = torch.softmax(mask_logits, dim=-1)
            top_probs, top_ids = probs.topk(top_k + 5) # Retrieve slightly more to filter subwords

            results: list[dict[str, Any]] = []
            for p, idx in zip(top_probs, top_ids):
                word = self.tokenizer.decode([idx]).strip()
                # Clean up sentencepiece subword markers (e.g. ' ' for XLM-R)
                word = word.replace(" ", "").strip()
                # Filter out special tokens and punctuation
                if not word or word in self.tokenizer.all_special_tokens or word in ".,;:!?\"'()":
                    continue
                # Avoid duplicates
                if any(r["token_str"] == word for r in results):
                    continue
                results.append({
                    "token_str": word,
                    "score": float(p.item())
                })
                if len(results) >= top_k:
                    break
            return results
        except Exception as e:
            # Log the error for debugging
            print(f"Error during word MLM inference: {e}")
            # Return an empty list to indicate no predictions
            return []

    def fine_tune(
        self,
        train_sentences: list[str],
        val_sentences: list[str],
        output_dir: Path | str,
        epochs: int = 1,
        batch_size: int = 4,
        lr: float = 5e-5,
    ) -> None:
        """
        Fine-tunes the MLM model on target sentences using Hugging Face's trainer.
        Designed to be lightweight/customizable.
        """
        if not self.is_loaded:
            self.load()
        if not self.is_loaded or self.model is None or self.tokenizer is None:
            print("Cannot fine-tune: MLM model not loaded and load failed.")
            return

        print(f"Starting MLM fine-tuning on {len(train_sentences)} train sentences...")
        from transformers import DataCollatorForLanguageModeling, Trainer, TrainingArguments

        # Create temporary dataset
        class TextDataset(torch.utils.data.Dataset):
            def __init__(self, texts: list[str], tokenizer) -> None:
                self.examples = tokenizer(texts, truncation=True, max_length=128, padding=False)

            def __len__(self) -> int:
                return len(self.examples["input_ids"])

            def __getitem__(self, idx: int) -> dict[str, list[int]]:
                return {k: v[idx] for k, v in self.examples.items()}

        train_ds = TextDataset(train_sentences, self.tokenizer)
        val_ds = TextDataset(val_sentences, self.tokenizer)
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer, mlm=True, mlm_probability=0.15
        )

        training_args = TrainingArguments(
            output_dir=str(output_dir),
            overwrite_output_dir=True,
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            save_steps=1000,
            save_total_limit=1,
            evaluation_strategy="epoch",
            learning_rate=lr,
            weight_decay=0.01,
            logging_steps=10,
            report_to="none"
        )

        trainer = Trainer(
            model=self.model,
            args=training_args,
            data_collator=data_collator,
            train_dataset=train_ds,
            eval_dataset=val_ds,
        )

        trainer.train()
        self.model.save_pretrained(str(output_dir))
        self.tokenizer.save_pretrained(str(output_dir))
        self.model_name = str(output_dir)
        print("✓ MLM fine-tuning complete and saved.")
