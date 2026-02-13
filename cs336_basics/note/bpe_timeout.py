import os
from typing import BinaryIO
from collections import Counter, defaultdict
from typing import Dict, List, Tuple
import regex as re
from multiprocessing import Pool, cpu_count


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
    
    # 添加特殊 Token (从 256 开始)
    for i, st in enumerate(special_tokens):
        vocab[256 + i] = st.encode("utf-8")
    
    num_merges = vocab_size - len(vocab)
    merges = []

    # 2. 预分词并统计初始频率
    counts = Counter()
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    word_pattern = re.compile(PAT)
    
    with open(input_path, "rb") as f:
        boundaries = find_chunk_boundaries(f, 8, special_tokens[0].encode("utf-8"))

        # 构建分割正则，把特殊 token 当作边界
        special_pattern = re.compile("|".join(re.escape(tok) for tok in special_tokens))

        counts = Counter()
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
                    token_tuple = tuple(bytes([b]) for b in word.encode("utf-8"))
                    counts[token_tuple] += 1

    # 3. BPE 迭代循环
    for _ in range(num_merges):
        pair_counts = Counter()
        for word_tuple, freq in counts.items():
            for i in range(len(word_tuple) - 1):
                pair = (word_tuple[i], word_tuple[i+1])
                pair_counts[pair] += freq
        
        if not pair_counts:
            break
            
        # Tie-breaking: 频率最高；频率相同时，选字典序大的 pair
        # Python 的 max 会根据 tuple (freq, pair_content) 进行比较
        best_pair = max(
            pair_counts.items(), 
            key=lambda x: (x[1], x[0])
        )[0]
        
        # 记录合并规则
        merges.append(best_pair)
        new_token = best_pair[0] + best_pair[1]
        vocab[len(vocab)] = new_token
        
        # 更新 counts 字典
        new_counts = Counter()
        for word_tuple, freq in counts.items():
            new_word_tuple = []
            i = 0
            while i < len(word_tuple):
                if i < len(word_tuple) - 1 and (word_tuple[i], word_tuple[i+1]) == best_pair:
                    new_word_tuple.append(new_token)
                    i += 2
                else:
                    new_word_tuple.append(word_tuple[i])
                    i += 1
            new_counts[tuple(new_word_tuple)] = freq
        counts = new_counts

    return vocab, merges