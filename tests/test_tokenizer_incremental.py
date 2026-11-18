import random
import tempfile
import unittest
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import tokenization.tokenizer as tokenizer
from tokenization.tokenizer import (train_bpe, train_bpe_from_iterator,
                       encode, encode_chunk, build_vocab,
                       decode, save_tokenizer, load_tokenizer, get_special_tokens,
                       BPEEncoder)
from tokenization.tokenizer_legacy import (train_bpe as train_bpe_reference,
                              encode as encode_reference)
import tokenization.tokenizer_legacy as tokenizer_legacy


def preparation_worker_cache_info():
    """供多进程集成测试读取实际工作进程中的缓存统计。"""
    from pretraining import prepare
    return prepare._encoder.cache_info()._asdict()


class IncrementalBPETest(unittest.TestCase):
    def test_reference_merge_order_and_encoding(self):
        rng = random.Random(11)
        for _ in range(100):
            text = ''.join(rng.choice('abcde     \n你好é🙂')
                           for _ in range(rng.randrange(1, 500)))
            size = rng.randrange(256, 340)
            expected = train_bpe_reference(text, size)
            actual = train_bpe(text, size)
            self.assertEqual(list(actual.items()), list(expected.items()))
            for sample in (text, text[::-1], 'aaaaaaa ababab ababc 你好！'):
                self.assertEqual(encode(sample, actual), encode_reference(sample, actual))
                self.assertEqual(decode(encode(sample, actual), build_vocab(actual)), sample)

    def test_overlapping_and_stale_heap_entries(self):
        merges = {(97, 97): 256, (256, 97): 257, (256, 256): 258}
        for length in range(100):
            text = 'a' * length
            self.assertEqual(encode_chunk(text.encode(), merges), encode_reference(text, merges))

    def test_chunk_merge_priority_and_neighbor_updates(self):
        cases = [
            # Equal-priority overlaps must merge from left to right.
            ([10, 10, 10], {(10, 10): 256}, [256, 10]),
            # Consuming a candidate's left slot invalidates that candidate.
            ([10, 20, 30], {(10, 20): 256, (20, 30): 257,
                           (256, 30): 258}, [258]),
            # A right slot can remain active but hold a different token ID.
            ([10, 20, 30], {(20, 30): 256, (10, 20): 257,
                           (10, 256): 258}, [258]),
            # A new candidate can appear on each side of a merged token.
            ([10, 20, 30, 40], {(20, 30): 256, (10, 256): 257,
                               (257, 40): 258}, [258]),
        ]
        for ids, merges, expected in cases:
            # The same adjacency behavior must hold for short and long inputs.
            for padding in ([], [255] * 100):
                with self.subTest(ids=ids, merges=merges, padding=len(padding)):
                    original = ids + padding
                    self.assertEqual(encode_chunk(original, merges), expected + padding)
                    self.assertEqual(original, ids + padding)

    def test_heap_encoding_for_all_chunk_lengths(self):
        merges = train_bpe('aaaaaaa abababab 你好你好你好', 280)
        for length in (0, 1, 98, 99, 100, 101, 512):
            text = 'a' * length
            with self.subTest(length=length):
                with patch.object(tokenizer, 'merge_pair', wraps=tokenizer.merge_pair) as merge:
                    actual = encode_chunk(text.encode('utf-8'), merges)
                merge.assert_not_called()
                self.assertEqual(actual, encode_reference(text, merges))
        # UTF-8 multibyte inputs also use the same heap encoder.
        text = '你好' * 17
        self.assertEqual(len(text.encode('utf-8')), 102)
        with patch.object(tokenizer, 'merge_pair', wraps=tokenizer.merge_pair) as merge:
            self.assertEqual(encode_chunk(text.encode('utf-8'), merges),
                             encode_reference(text, merges))
        merge.assert_not_called()

    def test_iterator_ties_and_progress(self):
        documents = ['abab', 'abc', 'abab', 'xyz', 'aaaaa']
        reports = []
        actual = train_bpe_from_iterator(iter(documents), 300,
                                        progress=lambda done, total: reports.append((done, total)))
        # All these documents are single regex chunks; newline separates them
        # in the legacy oracle without introducing additional adjacent pairs.
        expected = train_bpe_reference('\n'.join(documents), 300)
        self.assertEqual(list(actual.items()), list(expected.items()))
        self.assertEqual(reports, [(i, 44) for i in range(1, len(actual) + 1)])

    def test_empty_bytes_unicode_and_persistence(self):
        self.assertEqual(train_bpe('', 16383), {})
        text = ''.join(chr(i) for i in range(256)) + '𠮷🙂é\u0301\r\n'
        merges = train_bpe(text, 300)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'merges.pkl'
            save_tokenizer(merges, path)
            loaded = load_tokenizer(path)
            self.assertEqual(tokenizer_legacy.load_tokenizer(path), merges)
            tokenizer_legacy.save_tokenizer(merges, path)
            self.assertEqual(load_tokenizer(path), merges)
        self.assertEqual(merges, loaded)
        self.assertEqual(decode(encode(text, loaded), build_vocab(loaded)), text)
        self.assertEqual(tokenizer_legacy.decode(encode(text, loaded),
                         tokenizer_legacy.build_vocab(loaded)), text)
        self.assertEqual(get_special_tokens(loaded)['<|endoftext|>'], 256 + len(loaded))

    def test_document_boundaries_and_size(self):
        self.assertEqual(train_bpe_from_iterator(['a', 'b'], 300), {})
        self.assertEqual(train_bpe_from_iterator(['ab', 'ab'], 257), {(97, 98): 256})
        for invalid in (255, 300.5, True):
            with self.assertRaises(ValueError):
                train_bpe('', invalid)


class CachedEncoderTest(unittest.TestCase):
    def test_cross_document_hit_and_output_isolation(self):
        encoder = BPEEncoder({(97, 98): 256})
        with patch.object(tokenizer, 'encode_chunk', wraps=encode_chunk) as chunk_encoder:
            first = encoder.encode('ab')
            first.append(999)  # 调用方修改结果，不得污染缓存。
            self.assertEqual(encoder.encode('ab!'), [256, 33])
        self.assertEqual(chunk_encoder.call_count, 2)  # ab 只算一次，另算 !。
        self.assertEqual(encoder.cache_info().hits, 1)
        self.assertEqual(encoder.cache_info().misses, 2)

    def test_lru_eviction_capacity_and_clear(self):
        encoder = BPEEncoder({}, cache_size=2)
        for text in ('a', 'b', 'a', 'c'):
            self.assertEqual(encoder.encode(text), encode(text, {}))
        # 最近访问了 a，因此插入 c 时淘汰 b。
        self.assertEqual(encoder.cache_info().hits, 1)
        self.assertEqual(encoder.cache_info().currsize, 2)
        encoder.encode('b')
        self.assertEqual(encoder.cache_info().misses, 4)
        self.assertEqual(encoder.cache_info().currsize, 2)
        encoder.clear_cache()
        self.assertEqual(encoder.cache_info().currsize, 0)
        self.assertEqual(encoder.cache_info().hits, 0)
        self.assertEqual(encoder.cache_info().misses, 0)

    def test_rules_are_snapshotted_and_encoders_are_independent(self):
        merges = {(97, 98): 256}
        first = BPEEncoder(merges)
        self.assertEqual(first.encode('ab'), [256])
        merges.clear()
        merges[(98, 99)] = 256
        second = BPEEncoder(merges)
        self.assertEqual(first.encode('ab'), [256])
        first.clear_cache()
        self.assertEqual(first.encode('ab'), [256])
        self.assertEqual(second.encode('ab'), [97, 98])

    def test_byte_limit_and_disabled_cache(self):
        encoder = BPEEncoder({}, max_chunk_bytes=6)
        encoder.encode('你好')  # 6 字节，允许缓存。
        encoder.encode('你好')
        self.assertEqual(encoder.cache_info().hits, 1)
        for _ in range(2):
            self.assertEqual(encoder.encode('你好吗'), encode('你好吗', {}))  # 9 字节，不缓存。
        self.assertEqual(encoder.cache_info().currsize, 1)
        self.assertEqual(encoder.cache_info().misses, 1)
        disabled = BPEEncoder({}, cache_size=0)
        disabled.encode('ab')
        disabled.encode('ab')
        self.assertEqual(disabled.cache_info().hits, 0)
        self.assertEqual(disabled.cache_info().currsize, 0)
        for keyword in ('cache_size', 'max_chunk_bytes'):
            for invalid in (-1, True, 1.5):
                with self.subTest(keyword=keyword, invalid=invalid), self.assertRaises(ValueError):
                    BPEEncoder({}, **{keyword: invalid})

    def test_cached_encoding_matches_existing_and_legacy(self):
        text = 'hello hello 你好！🙂 abc ' + 'a' * 400
        merges = train_bpe(text, 300)
        encoder = BPEEncoder(merges, cache_size=4)
        for document in ('', text, text[::-1], '你好！hello', text):
            self.assertEqual(encoder.encode(document), encode(document, merges))
            self.assertEqual(encoder.encode(document), encode_reference(document, merges))

    def test_preparation_worker_reuses_cache_and_reloads_rules(self):
        from pretraining import prepare
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'merges.pkl'
            merges = {(97, 98): 256}
            save_tokenizer(merges, path)
            # 不让测试修改模块的原始工作进程状态。
            with patch.object(prepare, '_encoder', None), patch.object(prepare, '_eos', None):
                prepare.worker_init(path, cache_size=2)
                for split in ('train', 'validation'):
                    self.assertEqual(prepare.encode_document(dict(split=split, text='ab')),
                                     (split, [256, 257]))
                self.assertEqual(prepare._encoder.cache_info().hits, 1)
                save_tokenizer({(98, 99): 256}, path)
                prepare.worker_init(path, cache_size=2)
                self.assertEqual(prepare._encoder.cache_info().currsize, 0)
                self.assertEqual(prepare.encode_document(dict(split='train', text='ab')),
                                 ('train', [97, 98, 257]))

    def test_story_preparation_reuses_cache_and_preserves_eos(self):
        from pretraining.prepare import encode_stories
        with patch.object(tokenizer, 'encode_chunk', wraps=encode_chunk) as chunk_encoder:
            ids = encode_stories(['ab', 'ab'], {(97, 98): 256}, 257)
        self.assertEqual(ids.tolist(), [256, 257, 256, 257])
        self.assertEqual(chunk_encoder.call_count, 1)

    def test_process_pool_initializer_and_cross_document_reuse(self):
        from pretraining import prepare
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'merges.pkl'
            save_tokenizer({(97, 98): 256}, path)
            with ProcessPoolExecutor(max_workers=1, initializer=prepare.worker_init,
                                     initargs=(str(path), 2, 256)) as pool:
                rows = [dict(split='train', text='ab'), dict(split='validation', text='ab')]
                self.assertEqual(list(pool.map(prepare.encode_document, rows)),
                                 [('train', [256, 257]), ('validation', [256, 257])])
                info = pool.submit(preparation_worker_cache_info).result()
            self.assertEqual(info['hits'], 1)
            self.assertEqual(info['currsize'], 1)


if __name__ == '__main__':
    unittest.main()
