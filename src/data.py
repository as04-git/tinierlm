"""
Data loading for TinierLM.

The dataset and tokenizer are NOT vendored in this repository. They are pulled
from the Hugging Face Hub at runtime:

    dataset:   https://huggingface.co/datasets/ChemCogLab/tinier_stories
    tokenizer: tinier_stories_bpe_512.json  (512-token BPE, same repo)

``tinier_stories`` is a compact TinyStories variant used for the ECE324
token-budgeted training exercise. Sequences are packed: stories are
concatenated with a [BOS] separator and chopped into fixed-length windows so
almost no tokens are wasted on padding.
"""
import torch
import torch.utils.data as torch_data
import tokenizers
import datasets
import huggingface_hub

REPO_ID = "ChemCogLab/tinier_stories"
TOKENIZER_FILE = "tinier_stories_bpe_512.json"
MAX_SEQ_LENGTH = 196
VOCAB_SIZE = 512
SEQ = MAX_SEQ_LENGTH - 1  # inputs/targets are shifted by one


def load_tokenizer():
    path = huggingface_hub.hf_hub_download(
        repo_id=REPO_ID, filename=TOKENIZER_FILE, repo_type="dataset"
    )
    tok = tokenizers.Tokenizer.from_file(path)
    return tok


def load_dataset():
    return datasets.load_dataset(REPO_ID)


def create_loaders(dataset, tokenizer, batch_size=128, max_len=MAX_SEQ_LENGTH):
    pad_id = tokenizer.token_to_id("[PAD]")
    bos_id = tokenizer.token_to_id("[BOS]")

    def collate(batch):
        ids = []
        for item in batch:
            ids.append(bos_id)
            ids.extend(item["ids"])
        n = len(ids) // max_len
        if n == 0:
            ids += [pad_id] * (max_len - len(ids))
            n = 1
        c = torch.tensor(ids[: n * max_len], dtype=torch.long).view(n, max_len)
        return c[:, :-1], c[:, 1:]

    return tuple(
        torch_data.DataLoader(
            dataset[s],
            batch_size=batch_size,
            shuffle=(s == "train"),
            collate_fn=collate,
            drop_last=(s == "train"),
        )
        for s in ["train", "validation", "test"]
    )
