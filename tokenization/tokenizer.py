"""字节级 BPE：增量训练、堆编码和双向邻接索引。

设计主要对照 Hugging Face Tokenizers 的 BPE trainer/word（v0.22.1）。
保留本项目的正则、并列选择顺序和序列化格式，具体对照见 docs/tokenizer-design.md。
"""
import heapq
import pickle
from collections import Counter, defaultdict
from functools import lru_cache

import regex as re


# 先分出字母、数字、标点和空白等片段；BPE 只在片段内部合并。
PATTERN = (
    r"'(?i:[sdmt]|ll|ve|re)"
    r"|[^\r\n\p{L}\p{N}]?\p{L}+"
    r"|\p{N}{1,2}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]"
    r"|\s+(?!\S)"
    r"|\s+"
)

def pretokenize(text):
    """按正则返回文本片段，保留匹配到的空白。"""
    return re.findall(PATTERN, text)


def text_to_bytes(text):
    """每个字节对应一个初始 token ID（0～255）。"""
    return [tuple(chunk.encode("utf-8")) for chunk in pretokenize(text)]


def merge_pair(ids, pair, new_id):
    """从左到右替换所有不重叠的 pair；返回新列表。"""
    result = []
    position = 0
    while position < len(ids):
        if position + 1 < len(ids) and (ids[position], ids[position + 1]) == pair:
            result.append(new_id)
            position += 2
        else:
            result.append(ids[position])
            position += 1
    return result


def _pair_statistics(token_ids):
    """统计一份片段内每个 pair 的次数和首次位置（尚未乘语料重复次数）。"""
    pair_counts = Counter()
    first_positions = {}
    for position, pair in enumerate(zip(token_ids, token_ids[1:])):
        pair_counts[pair] += 1
        first_positions.setdefault(pair, position)
    return pair_counts, first_positions


class _TrainingPairIndex:
    """集中维护训练期间的计数、位置和候选堆，避免主循环直接操作所有表。

    pair_counts[pair]：全语料频次。
    pair_positions[pair][chunk_id]：在该片段内首次出现的位置。
    position_heaps[pair]：快速找到该 pair 最早出现的片段和位置。
    candidate_heap：优先选最高频 pair；并列按最早片段、最左位置选择。
    versions[pair]：只接受最新候选，旧记录留待弹出或定期清理。
    """

    def __init__(self, chunks, chunk_frequencies):
        self.pair_counts = Counter()
        self.pair_positions = defaultdict(dict)
        self.position_heaps = defaultdict(list)
        self.versions = Counter()
        self.candidate_heap = []

        for chunk_id, token_ids in enumerate(chunks):
            local_counts, first_positions = _pair_statistics(token_ids)
            for pair, count in local_counts.items():
                self.pair_counts[pair] += count * chunk_frequencies[chunk_id]
                self.pair_positions[pair][chunk_id] = first_positions[pair]
                # 初始化按 chunk_id 递增插入，天然满足最小堆顺序。
                self.position_heaps[pair].append((chunk_id, first_positions[pair]))
        self.refresh(self.pair_counts)

    def affected_chunks(self, pair):
        """先快照编号，更新时可以安全修改位置索引。"""
        return list(self.pair_positions[pair])

    def replace_chunk(self, chunk_id, old_tokens, new_tokens, frequency):
        """仅更新这个片段贡献的差额，返回需要刷新候选的 pairs。"""
        old_counts, _ = _pair_statistics(old_tokens)
        new_counts, new_positions = _pair_statistics(new_tokens)
        changed_pairs = set()
        for pair in old_counts.keys() | new_counts.keys():
            count_delta = new_counts[pair] - old_counts[pair]
            positions = self.pair_positions[pair]
            old_position = positions.get(chunk_id)
            new_position = new_positions.get(pair)
            # 计数和首次位置都没变，就保留原索引和堆记录。
            if count_delta == 0 and old_position == new_position:
                continue
            self.pair_counts[pair] += count_delta * frequency
            if old_position != new_position:
                if new_position is None:
                    del positions[chunk_id]
                else:
                    positions[chunk_id] = new_position
                    heapq.heappush(self.position_heaps[pair], (chunk_id, new_position))
            changed_pairs.add(pair)
        return changed_pairs

    def _publish(self, pair):
        """把某个 pair 更新后的频次和最早位置发布到全局堆。"""
        self.versions[pair] += 1
        if not self.pair_counts[pair]:
            self.pair_positions.pop(pair, None)
            self.position_heaps.pop(pair, None)
            return

        positions = self.pair_positions[pair]
        position_heap = self.position_heaps[pair]
        while position_heap:
            chunk_id, position = position_heap[0]
            if positions.get(chunk_id) == position:
                break
            heapq.heappop(position_heap)
        # 只在旧记录积累较多时重建；阈值控制清理频率，不影响合并规则。
        if len(position_heap) > 2 * len(positions) + 128:
            position_heap[:] = positions.items()
            heapq.heapify(position_heap)

        first_chunk, first_position = position_heap[0]
        heapq.heappush(self.candidate_heap, (
            -self.pair_counts[pair], first_chunk, first_position, pair, self.versions[pair],
        ))

    def refresh(self, changed_pairs):
        """所有受影响片段处理完后，再发布本轮最终统计并清理旧候选。"""
        for pair in changed_pairs:
            self._publish(pair)
        if len(self.candidate_heap) > 4 * len(self.pair_positions) + 1024:
            self.candidate_heap[:] = [
                entry for entry in self.candidate_heap if self._is_current(entry)
            ]
            heapq.heapify(self.candidate_heap)

    def _is_current(self, entry):
        _, _, _, pair, version = entry
        return self.pair_counts[pair] > 0 and version == self.versions[pair]

    def pop_best(self):
        """跳过旧候选；没有可合并 pair 时返回 None。"""
        while self.candidate_heap:
            entry = heapq.heappop(self.candidate_heap)
            if self._is_current(entry):
                _, _, _, pair, _ = entry
                return pair
        return None


def train_bpe_from_iterator(documents, vocab_size=300, *, progress=None):
    """逐份读取完整文档，学习最多 vocab_size - 256 条合并规则。

    vocab_size 只计普通 token，EOS 另外预留。相同片段按出现次数加权，
    文档之间不合并。内存随不同片段及其 pair 索引增长，并非常量内存。
    频次并列时按最早片段、最左位置选择，保持原版训练顺序。
    """
    if type(vocab_size) is not int or vocab_size < 256:
        raise ValueError('vocab_size must be an integer >= 256')

    chunk_counts = Counter()
    for document in documents:
        for match in re.finditer(PATTERN, document):
            chunk_counts[tuple(match.group().encode('utf-8'))] += 1
    chunks = list(chunk_counts)
    chunk_frequencies = list(chunk_counts.values())
    del chunk_counts

    pair_index = _TrainingPairIndex(chunks, chunk_frequencies)
    merges = {}
    for new_id in range(256, vocab_size):
        best_pair = pair_index.pop_best()
        if best_pair is None:
            break

        changed_pairs = set()
        for chunk_id in pair_index.affected_chunks(best_pair):
            old_tokens = chunks[chunk_id]
            new_tokens = tuple(merge_pair(old_tokens, best_pair, new_id))
            changed_pairs.update(pair_index.replace_chunk(
                chunk_id, old_tokens, new_tokens, chunk_frequencies[chunk_id],
            ))
            chunks[chunk_id] = new_tokens

        merges[best_pair] = new_id
        pair_index.refresh(changed_pairs)
        if progress is not None:
            progress(len(merges), vocab_size - 256)
    return merges


def train_bpe(text, vocab_size=300):
    """单份文本入口；训练逻辑与文档迭代器入口相同。"""
    return train_bpe_from_iterator([text], vocab_size)


def encode_chunk(ids, merges):
    """编码一个字节片段，使用堆选择规则、双向邻接索引维护有效 token。

    本项目的规则按学习顺序插入 merges，新 ID 单调递增，因此 ID 也是优先级。
    同一规则从左往右合并。槽位不移动：左槽位保存新 token，右槽位失效，
    邻居链接跳过失效槽位。-1 表示没有邻居。所有片段使用相同的算法。
    """
    token_ids = list(ids)
    num_slots = len(token_ids)
    if num_slots < 2:
        return token_ids

    prev_slot = list(range(-1, num_slots - 1))
    next_slot = list(range(1, num_slots)) + [-1]
    is_active = [True] * num_slots
    merge_heap = []

    def enqueue_pair(left_slot):
        """检查这个槽位与当前右邻居；有规则时加入候选，不立即合并。"""
        if left_slot == -1:
            return
        right_slot = next_slot[left_slot]
        if right_slot == -1:
            return

        left_id, right_id = token_ids[left_slot], token_ids[right_slot]
        merged_id = merges.get((left_id, right_id))
        if merged_id is None:
            return
        # 前两项决定优先级：先较早规则，再较左位置；保存旧 ID 用于过期检查。
        heapq.heappush(merge_heap, (
            merged_id, left_slot, right_slot, left_id, right_id,
        ))

    # 初始相邻 pair 全部检查一次；之后每次合并只检查新 token 的两侧。
    for left_slot in range(num_slots - 1):
        enqueue_pair(left_slot)

    while merge_heap:
        (merged_id, left_slot, right_slot,
         expected_left_id, expected_right_id) = heapq.heappop(merge_heap)

        # 先前的合并可能已消耗槽位、改变邻居或替换 token，使候选过期。
        if not is_active[left_slot] or not is_active[right_slot]:
            continue
        if next_slot[left_slot] != right_slot:
            continue
        if (token_ids[left_slot] != expected_left_id
                or token_ids[right_slot] != expected_right_id):
            continue

        # 合并后把右槽位从双向链接中摘除；数组元素本身不移动。
        token_ids[left_slot] = merged_id
        is_active[right_slot] = False
        right_neighbor = next_slot[right_slot]
        next_slot[left_slot] = right_neighbor
        if right_neighbor != -1:
            prev_slot[right_neighbor] = left_slot

        # 新出现的相邻关系只有：左邻居 → 新 token，以及新 token → 右邻居。
        enqueue_pair(prev_slot[left_slot])
        enqueue_pair(left_slot)

    return [token_id for token_id, active in zip(token_ids, is_active) if active]


def encode(text, merges):
    """预切分后逐片段编码；重复片段只在当前文档内缓存。"""
    token_ids = []
    encoded_chunks = {}
    for match in re.finditer(PATTERN, text):
        chunk = match.group()
        if chunk not in encoded_chunks:
            encoded_chunks[chunk] = encode_chunk(chunk.encode('utf-8'), merges)
        token_ids.extend(encoded_chunks[chunk])
    return token_ids


class BPEEncoder:
    """绑定固定合并规则的编码器，跨多次 encode 调用复用片段结果。

    LRU 缓存满后淘汰最久未使用的片段。默认最多 8192 项，只缓存不超过
    256 个 UTF-8 字节的片段；长片段照常编码，但不占用缓存。
    每个进程创建自己的实例。更换词表时创建新实例，缓存不会混用。
    """

    def __init__(self, merges, *, cache_size=8192, max_chunk_bytes=256):
        if type(cache_size) is not int or cache_size < 0:
            raise ValueError('cache_size must be an integer >= 0')
        if type(max_chunk_bytes) is not int or max_chunk_bytes < 0:
            raise ValueError('max_chunk_bytes must be an integer >= 0')

        # 固定本实例的规则快照；调用方之后修改原字典也不会使缓存失效。
        rules = dict(merges)

        def encode_bytes(chunk_bytes):
            # 缓存存不可变元组，避免返回给调用方的列表被修改后污染缓存。
            return tuple(encode_chunk(chunk_bytes, rules))

        self._encode_uncached = encode_bytes
        self._encode_cached = lru_cache(maxsize=cache_size)(encode_bytes)
        self._max_chunk_bytes = max_chunk_bytes

    def encode(self, text):
        """编码一篇文本；每次返回独立列表，缓存保留给后续文档复用。"""
        token_ids = []
        for match in re.finditer(PATTERN, text):
            chunk_bytes = match.group().encode('utf-8')
            if len(chunk_bytes) <= self._max_chunk_bytes:
                encoded = self._encode_cached(chunk_bytes)
            else:
                encoded = self._encode_uncached(chunk_bytes)
            token_ids.extend(encoded)
        return token_ids

    def cache_info(self):
        """返回命中次数、未命中次数、容量上限和当前项数。"""
        return self._encode_cached.cache_info()

    def clear_cache(self):
        """释放缓存，并清零命中统计；合并规则快照保持不变。"""
        self._encode_cached.cache_clear()


def build_vocab(merges):
    """按学习顺序构建 token ID → 原始字节；新 token 拼接已有两个 token。"""
    vocab = {token_id: bytes([token_id]) for token_id in range(256)}
    for pair, new_id in merges.items():
        left_id, right_id = pair
        vocab[new_id] = vocab[left_id] + vocab[right_id]
    return vocab


def decode(token_ids, vocab):
    """先拼接完整字节序列再解码；单个 token 未必是完整 UTF-8 字符。"""
    byte_sequence = b"".join(vocab[token_id] for token_id in token_ids)
    return byte_sequence.decode("utf-8")


def save_tokenizer(merges, path):
    """只保存合并规则字典，保持与旧版 pickle 格式兼容。"""
    with open(path, "wb") as f:
        pickle.dump(merges, f)


def load_tokenizer(path):
    """读取本项目保存的合并规则。"""
    with open(path, "rb") as f:
        return pickle.load(f)


def get_special_tokens(merges):
    """普通 token 连续编号后，紧接着预留一个 EOS ID。"""
    return {"<|endoftext|>": 256 + len(merges)}


def decode_with_special_tokens(token_ids, vocab, special_tokens):
    """遇到 EOS 时先解码之前的字节，再输出 EOS 的可读标记。"""
    endoftext_id = special_tokens["<|endoftext|>"]
    text_parts = []
    pending_bytes = bytearray()
    for token_id in token_ids:
        if token_id == endoftext_id:
            if pending_bytes:
                text_parts.append(pending_bytes.decode("utf-8"))
                pending_bytes.clear()
            text_parts.append("<|endoftext|>")
        else:
            pending_bytes.extend(vocab[token_id])
    if pending_bytes:
        text_parts.append(pending_bytes.decode("utf-8"))
    return "".join(text_parts)
