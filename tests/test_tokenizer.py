import tempfile
import unittest
from pathlib import Path
from tokenization.tokenizer import (
    merge_pair,
    train_bpe,
    build_vocab,
    encode,
    decode,
    get_special_tokens,
    decode_with_special_tokens,
    save_tokenizer,
    load_tokenizer,
)


class TokenizerTest(unittest.TestCase):
    def test_tokenizer(self):
        text = "Hello, world! 你好！"

        # Test 1: Encode and decode
        merges = train_bpe(text, vocab_size=270)
        vocab = build_vocab(merges)

        ids = encode(text, merges)
        assert decode(ids, vocab) == text


        # Test 2: Special tokens
        special_tokens = get_special_tokens(merges)

        ids_with_special = ids + [special_tokens["<|endoftext|>"]]

        decoded = decode_with_special_tokens(
            ids_with_special, vocab, special_tokens
        )

        assert decoded == text + "<|endoftext|>"


        # Test 3: Save and load
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "merges.pkl"
            save_tokenizer(merges, path)
            self.assertEqual(load_tokenizer(path), merges)

        # Test 4: Unicode
        vocab = {
                0: b"\xe4",
                1: b"\xbd\xa0"
            }

        assert decode([0, 1], vocab) == "你"


        # Test 5: BPE merge
        ids = [1, 2, 1, 2, 3]

        result = merge_pair(
                ids,
                pair=(1, 2),
                new_id=256
            )

        assert result == [256, 256, 3]
