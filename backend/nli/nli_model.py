
"""Local DeBERTa-based Natural Language Inference verifier."""

from typing import Sequence

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from backend.rag.schemas import NLIPair


class DeBERTaNLIVerifier:
    """
    Compares evidence (premise) against a claim (hypothesis).

    Returns one prediction per input pair, preserving input order.
    """

    MODEL_ID = "cross-encoder/nli-deberta-v3-base"

    def __init__(
        self,
        model_id: str = MODEL_ID,
        device: str = "cpu",
        batch_size: int = 8,
        max_length: int = 512,
    ):
        self.name = f"DeBERTa-NLI:{model_id}"
        self.batch_size = batch_size
        self.max_length = max_length
        self.device = torch.device(device)

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_id
        )
        self.model.to(self.device)
        self.model.eval()

        # Read the model's actual class mapping.
        id2label = self.model.config.id2label

        self.class_mapping = {}

        for index, raw_label in id2label.items():
            label = str(raw_label).strip().lower()

            if "entail" in label:
                self.class_mapping[int(index)] = "Supported"
            elif "contrad" in label:
                self.class_mapping[int(index)] = "Contradicted"
            elif "neutral" in label:
                self.class_mapping[int(index)] = "Unknown"

        expected = {"Supported", "Contradicted", "Unknown"}

        if set(self.class_mapping.values()) != expected:
            raise ValueError(
                "The model does not expose a recognised three-class NLI "
                f"mapping. Found: {id2label}"
            )

    @torch.inference_mode()
    def verify(self, pairs: Sequence[NLIPair]) -> list[dict]:
        if not pairs:
            return []

        results = []

        for start in range(0, len(pairs), self.batch_size):
            batch = pairs[start:start + self.batch_size]

            # NLI convention: premise first, hypothesis second.
            premises = [pair.evidence_text for pair in batch]
            hypotheses = [pair.claim_text for pair in batch]

            inputs = self.tokenizer(
                premises,
                hypotheses,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )

            inputs = {
                key: value.to(self.device)
                for key, value in inputs.items()
            }

            logits = self.model(**inputs).logits
            probabilities = torch.softmax(logits, dim=-1)

            for pair, probability_row in zip(batch, probabilities):
                scores = {}

                for index, probability in enumerate(probability_row):
                    label = self.class_mapping[index]
                    scores[label] = float(probability.item())

                predicted_index = int(torch.argmax(probability_row).item())
                predicted_label = self.class_mapping[predicted_index]

                results.append({
                    "claim_id": pair.claim_id,
                    "evidence_id": pair.evidence_id,
                    "label": predicted_label,
                    "scores": scores,
                })

        return results

