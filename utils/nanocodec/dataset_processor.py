from datasets import load_dataset, load_from_disk, Audio, DatasetDict
from typing import Dict, Any, List, Optional
from ..config_manager import DatasetConfig


class DatasetProcessor:
    """Handles loading and preprocessing of HuggingFace datasets"""

    def __init__(self, dataset_config: DatasetConfig, sample_rate: Optional[int] = 22050):
        # sample_rate=None means: do not cast the audio column (keep source SR).
        # Used when do_tokenize=False so the original audio is preserved as-is.
        self.config = dataset_config
        self.sample_rate = sample_rate
        self.dataset = None
        self.preserve_columns: List[str] = []  # columns added by speaker embedding step

    def load_dataset(self, num_proc: int = 5) -> None:
        """Load dataset from HuggingFace Hub or from local disk (load_from_disk)."""
        dataset_desc = f"{self.config.name}"
        if self.config.sub_name:
            dataset_desc += f" ({self.config.sub_name})"
        dataset_desc += f" [{self.config.split}]"

        if self.config.local:
            print(f"📦 Loading dataset from disk: {dataset_desc}")
            ds = load_from_disk(self.config.name)
            # load_from_disk returns Dataset or DatasetDict; pick the requested split.
            if isinstance(ds, DatasetDict):
                ds = ds[self.config.split]
            self.dataset = ds
        else:
            print(f"📦 Loading dataset: {dataset_desc}")
            self.dataset = load_dataset(
                self.config.name,
                self.config.sub_name,  # Can be None
                num_proc=num_proc,
                split=self.config.split,
                verification_mode='no_checks',  # Skip verification to reduce logs
                trust_remote_code=True  # Allow datasets with custom code
            )

        if self.sample_rate is not None:
            self.dataset = self.dataset.cast_column(
                self.config.audio_column_name, Audio(self.sample_rate)
            )

        print(f"  ✅ Loaded {len(self.dataset)} samples from {dataset_desc}")

    def get_dataset(self):
        """Get the loaded dataset"""
        if self.dataset is None:
            raise ValueError("Dataset not loaded. Call load_dataset() first.")
        return self.dataset

    def prepare_item(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """
        Prepare a single item for processing.
        Extracts text, audio, speaker (if specified), and adds constant fields.
        """
        prepared = {
            "text": item[self.config.text_column_name],
            "wave": item[self.config.audio_column_name]["array"],
        }

        # Add speaker column if specified in config
        if self.config.speaker_column_name:
            prepared["speaker"] = item[self.config.speaker_column_name]

        # Add constant fields from config
        constant_cols = self.config.get_constant_columns()
        prepared.update(constant_cols)

        # Pass-through columns from the speaker embedding step.
        # Applied AFTER constant_cols so that when do_clusters: true produces a
        # speaker_id column (integer), it takes precedence over any same-named
        # add_constant key (string).
        for col in self.preserve_columns:
            if col in item:
                prepared[col] = item[col]

        return prepared
