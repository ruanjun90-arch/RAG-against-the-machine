"""Split source files into chunks that keep their character offsets."""

import re
import ast


from src.models import Chunk


def chunk_markdown(
    content: str,
    file_path: str,
    max_chunk_size: int = 2000
) -> list[Chunk]:
    """Split Markdown (or plain text) along its headings.

    The text is cut before every heading of level 1 to 4. A section that
    is still too long is cut again before each line starting with "##",
    and any piece that remains too long is sliced into fixed-size pieces.

    Args:
        content: Full text of the file.
        file_path: Path stored in each chunk.
        max_chunk_size: Maximum number of characters per chunk.

    Returns:
        The chunks in order of appearance, with offsets into content.
    """
    chunks = re.split(r'\n(?=#{1,4} )', content)

    result = []
    offset = 0
    for chunk_text in chunks:
        start = content.index(chunk_text, offset)
        end = start + len(chunk_text)
        if len(chunk_text) <= max_chunk_size:
            result.append(Chunk(
                content=chunk_text,
                file_path=file_path,
                first_character_index=start,
                last_character_index=end
            ))
        else:
            re_cuts = re.split(r'\n(?=##)', chunk_text)
            for re_cut in re_cuts:
                start = content.index(re_cut, offset)
                end = start + len(re_cut)
                if len(re_cut) <= max_chunk_size:
                    result.append(Chunk(
                        content=re_cut,
                        file_path=file_path,
                        first_character_index=start,
                        last_character_index=end
                    ))
                else:
                    i = 0
                    while i < len(re_cut):
                        mini_chunk = re_cut[i:i + max_chunk_size]
                        result.append(Chunk(
                            content=mini_chunk,
                            file_path=file_path,
                            first_character_index=start + i,
                            last_character_index=start + i + len(mini_chunk)
                        ))
                        i += max_chunk_size
        offset = end
    return result


def chunk_python(
    content: str,
    file_path: str,
    max_chunk_size: int = 2000
) -> list[Chunk]:
    """Split Python source along its top-level statements.

    Each top-level statement becomes a chunk. A class that is too long is
    split into the statements of its body, and anything else that is too
    long is sliced into fixed-size pieces. Neighbouring chunks are then
    merged with merge_small_chunks. Source that does not parse is only
    sliced into fixed-size pieces.

    Args:
        content: Full text of the file.
        file_path: Path stored in each chunk.
        max_chunk_size: Maximum number of characters per chunk.

    Returns:
        The chunks in order of appearance, with offsets into content.
    """
    result = []
    try:
        tree = ast.parse(content)
    except SyntaxError:
        n = 0
        while n < len(content):
            mini_chunk = content[n: n + max_chunk_size]
            result.append(Chunk(
                content=mini_chunk,
                file_path=file_path,
                first_character_index=n,
                last_character_index=n + len(mini_chunk)
            ))
            n += max_chunk_size
        return result

    line_offset = [0]
    for i, char in enumerate(content):
        if char == "\n":
            line_offset.append(i + 1)
    line_offset.append(len(content))
    for node in tree.body:
        end_lineno = node.end_lineno
        if end_lineno is None:
            continue
        start = line_offset[node.lineno - 1]
        end = line_offset[end_lineno]
        chunk_text = content[start:end]
        if len(chunk_text) <= max_chunk_size:
            result.append(Chunk(
                content=chunk_text,
                file_path=file_path,
                first_character_index=start,
                last_character_index=end
            ))
        elif isinstance(node, ast.ClassDef):
            for sub_node in node.body:
                sub_end_lineno = sub_node.end_lineno
                if sub_end_lineno is None:
                    continue
                start = line_offset[sub_node.lineno - 1]
                end = line_offset[sub_end_lineno]
                sub_chunk = content[start:end]
                if len(sub_chunk) <= max_chunk_size:
                    result.append(Chunk(
                        content=sub_chunk,
                        file_path=file_path,
                        first_character_index=start,
                        last_character_index=end
                    ))
                else:
                    n = 0
                    while (n < len(sub_chunk)):
                        mini_chunk = sub_chunk[n:n + max_chunk_size]
                        result.append(Chunk(
                            content=mini_chunk,
                            file_path=file_path,
                            first_character_index=start + n,
                            last_character_index=start + n + len(mini_chunk)
                        ))
                        n += max_chunk_size
        else:
            n = 0
            while (n < len(chunk_text)):
                mini_chunk = chunk_text[n:n + max_chunk_size]
                result.append(Chunk(
                    content=mini_chunk,
                    file_path=file_path,
                    first_character_index=start + n,
                    last_character_index=start + n + len(mini_chunk)
                ))
                n += max_chunk_size
    return merge_small_chunks(result, content, max_chunk_size)


def merge_small_chunks(
    chunks: list[Chunk],
    content: str,
    max_chunk_size: int
) -> list[Chunk]:
    """Merge neighbouring chunks while the merged span fits the limit.

    Args:
        chunks: Chunks of one file, in order of appearance.
        content: Full text of that file.
        max_chunk_size: Maximum number of characters per chunk.

    Returns:
        A shorter list of larger chunks.
    """
    merged: list[Chunk] = []
    for chunk in chunks:
        if merged:
            last = merged[-1]
            start = last.first_character_index
            end = chunk.last_character_index
            if end - start <= max_chunk_size:
                merged[-1] = Chunk(
                    content=content[start:end],
                    file_path=chunk.file_path,
                    first_character_index=start,
                    last_character_index=end
                )
                continue
        merged.append(chunk)
    return merged


if __name__ == "__main__":
    test_content = (
        "# Installation\nShort section here.\n\n"
        "# Configuration\nAlso short.\n\n"
        "# Very Long Section\n" + "x" * 3000
    )

    result = chunk_markdown(test_content, "test.md", 2000)
    for chunk in result:
        print(f"[{chunk.first_character_index}:{chunk.last_character_index}] ({len(chunk.content)} chars)")
