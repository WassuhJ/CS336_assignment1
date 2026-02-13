import os
from typing import BinaryIO
from collections import Counter, defaultdict
from typing import Dict, List, Tuple, Iterable, Iterator
import regex as re
from multiprocessing import Pool, cpu_count
import json


class Tokenizer:
    """BPE Tokenizer with GPT-2 style encoding"""
    
    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ):
        self.vocab = vocab
        self.vocab_reverse = {v: k for k, v in vocab.items()}
        self.merges = merges
        self.merge_ranks = {pair: i for i, pair in enumerate(merges)}
        self.special_tokens = special_tokens or []
        
        # Cache for BPE encoding results
        self.cache: dict[bytes, list[bytes]] = {}
        
        # Pre-tokenization pattern (GPT-2 style)
        self.pat = re.compile(
            r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        )
        
        # Special tokens pattern
        self.special_pattern = self._build_special_pattern()

    def _build_special_pattern(self):
        """Build regex pattern for special tokens"""
        if not self.special_tokens:
            return None
        
        sorted_tokens = sorted(self.special_tokens, key=len, reverse=True)
        pattern = "|".join(re.escape(token) for token in sorted_tokens)
        return re.compile(pattern)

    # ---------------------------------------------------------
    # File Loading
    # ---------------------------------------------------------

    @classmethod
    def from_files(
        cls,
        vocab_filepath: str,
        merges_filepath: str,
        special_tokens: list[str] | None = None,
    ):
        """
        Construct a Tokenizer from serialized vocabulary and merges files.
        
        Args:
            vocab_filepath: Path to JSON file mapping token IDs to byte sequences
            merges_filepath: Path to text file with merge rules (one per line)
            special_tokens: Optional list of special token strings
            
        Returns:
            Tokenizer instance
        """
        # Load vocabulary: {token_id: bytes}
        with open(vocab_filepath, "r", encoding="utf-8") as f:
            vocab_data = json.load(f)

        vocab = {}
        for k, v in vocab_data.items():
            if isinstance(v, str):
                vocab[int(k)] = v.encode("utf-8")
            else:
                vocab[int(k)] = bytes(v)

        # Load merges: list of (bytes, bytes) pairs
        merges = []
        with open(merges_filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                
                parts = line.split()
                if len(parts) != 2:
                    continue
                    
                token1, token2 = parts
                bytes1 = token1.encode("utf-8")
                bytes2 = token2.encode("utf-8")
                merges.append((bytes1, bytes2))

        return cls(vocab, merges, special_tokens)

    # ---------------------------------------------------------
    # BPE Core
    # ---------------------------------------------------------

    def _bpe_encode_word(self, word_bytes: bytes) -> list[bytes]:
        """Apply BPE algorithm to a word"""
        # Check cache
        if word_bytes in self.cache:
            return self.cache[word_bytes]

        # Start with individual bytes
        word = [bytes([b]) for b in word_bytes]

        if len(word) <= 1:
            self.cache[word_bytes] = word
            return word

        # Iteratively merge pairs
        while len(word) > 1:
            # Find the pair with lowest rank
            best_pair = None
            best_rank = float("inf")
            best_index = -1

            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                rank = self.merge_ranks.get(pair)
                if rank is not None and rank < best_rank:
                    best_rank = rank
                    best_pair = pair
                    best_index = i

            # No more merges possible
            if best_pair is None:
                break

            # Merge the best pair
            new_word = []
            i = 0
            while i < len(word):
                if i == best_index:
                    new_word.append(word[i] + word[i + 1])
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word

        self.cache[word_bytes] = word
        return word

    # ---------------------------------------------------------
    # Encoding
    # ---------------------------------------------------------

    def encode(self, text: str) -> list[int]:
        """Encode text into token IDs"""
        return list(self._encode_generator(text))

    def _encode_generator(self, text: str) -> Iterator[int]:
        """Generator that yields token IDs for the given text"""
        if not text:
            return
        
        if self.special_pattern:
            yield from self._encode_with_special_tokens(text)
        else:
            yield from self._encode_chunk(text)

    def _encode_with_special_tokens(self, text: str) -> Iterator[int]:
        """Encode text handling special tokens"""
        last_end = 0
        
        for match in self.special_pattern.finditer(text):
            start, end = match.span()
            
            # Encode regular text before special token
            if start > last_end:
                yield from self._encode_chunk(text[last_end:start])
            
            # Add special token
            special_token = match.group()
            token_id = self.vocab_reverse.get(special_token.encode("utf-8"))
            if token_id is not None:
                yield token_id
            
            last_end = end

        # Encode remaining text
        if last_end < len(text):
            yield from self._encode_chunk(text[last_end:])

    def _encode_chunk(self, text: str) -> Iterator[int]:
        """Encode a chunk of text without special tokens"""
        for match in self.pat.finditer(text):
            word = match.group()
            if not word:
                continue
            
            word_bytes = word.encode("utf-8")
            bpe_tokens = self._bpe_encode_word(word_bytes)
            
            for token in bpe_tokens:
                token_id = self.vocab_reverse.get(token)
                if token_id is not None:
                    yield token_id

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """Encode an iterable of strings, yielding token IDs"""
        for text in iterable:
            yield from self._encode_generator(text)

    # ---------------------------------------------------------
    # Decoding
    # ---------------------------------------------------------

    def decode(self, ids: list[int]) -> str:
        """Decode token IDs back to text"""
        if not ids:
            return ""

        # Convert token IDs to bytes
        byte_chunks = []
        for token_id in ids:
            token = self.vocab.get(token_id)
            if token is not None:
                byte_chunks.append(token)

        # Decode bytes to string
        byte_sequence = b"".join(byte_chunks)
        return byte_sequence.decode("utf-8", errors="replace")



def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))


def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    # 1. 初始化基础词表 (0-255 字节)
    vocab = {i: bytes([i]) for i in range(256)}
    for i, st in enumerate(special_tokens):
        vocab[256 + i] = st.encode("utf-8")
    
    num_merges = vocab_size - len(vocab)
    merges = []

    # 2. 预分词并统计初始频率
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    word_pattern = re.compile(PAT)
    
    with open(input_path, "rb") as f:
        boundaries = find_chunk_boundaries(f, 8, special_tokens[0].encode("utf-8"))
        # 构建分割正则，把特殊 token 当作边界
        special_pattern = re.compile("|".join(re.escape(tok) for tok in special_tokens))
        # 使用list而不是tuple存储，更高效
        counts = {}
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            f.seek(start)
            chunk_text = f.read(end - start).decode("utf-8", errors="ignore")
            # 先按特殊 token 分割
            sub_chunks = special_pattern.split(chunk_text)
            # 分别对每个子块做预分词
            for sub_chunk in sub_chunks:
                for match in word_pattern.finditer(sub_chunk):
                    word = match.group()
                    if not word: continue
                    # 使用list替代tuple，方便后续修改
                    token_list = [bytes([b]) for b in word.encode("utf-8")]
                    token_tuple = tuple(token_list)
                    counts[token_tuple] = counts.get(token_tuple, 0) + 1

    # 3. BPE 迭代循环 - 平衡速度与正确性
    for merge_idx in range(num_merges):
        # 统计所有相邻pair的频率
        pair_counts = defaultdict(int)
        for word_tuple, freq in counts.items():
            for i in range(len(word_tuple) - 1):
                pair = (word_tuple[i], word_tuple[i+1])
                pair_counts[pair] += freq
        
        if not pair_counts:
            break
            
        # Tie-breaking: 频率最高；频率相同时，选字典序大的 pair
        best_pair = max(pair_counts.items(), key=lambda x: (x[1], x[0]))[0]
        # 记录合并规则
        merges.append(best_pair)
        new_token = best_pair[0] + best_pair[1]
        vocab[len(vocab)] = new_token
        # 只更新包含best_pair的words
        new_counts = {}
        for word_tuple, freq in counts.items():
            # 快速检查：如果word不包含best_pair的第一个元素，肯定不包含这个pair
            if best_pair[0] not in word_tuple:
                new_counts[word_tuple] = freq
                continue
            # 执行merge - 优化版本
            new_word = []
            i = 0
            merged = False
            while i < len(word_tuple):
                if i < len(word_tuple) - 1 and word_tuple[i] == best_pair[0] and word_tuple[i+1] == best_pair[1]:
                    new_word.append(new_token)
                    i += 2
                    merged = True
                else:
                    new_word.append(word_tuple[i])
                    i += 1

            if not merged:
                # 实际上不包含这个pair，直接保留原word
                new_counts[word_tuple] = freq
            else:
                new_word_tuple = tuple(new_word)
                new_counts[new_word_tuple] = new_counts.get(new_word_tuple, 0) + freq
        counts = new_counts
    return vocab, merges
