from student.models import Chunk


import re
import ast


def chunk_markdown(
    content: str,
    file_path: str,
    max_chunk_size: int = 2000
) -> list[Chunk]:
    chunks = re.split(r'\n(?=# )', content)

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
    tree = ast.parse(content)

    result = []
    line_offset = [0]
    for i, char in enumerate(content):
        if char == "\n":
            line_offset.append(i + 1)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            start = line_offset[node.lineno - 1]
            end = line_offset[node.end_lineno]
            chunk_text = content[start:end]
            result.append(Chunk(
                content=chunk_text,
                file_path=file_path,
                first_character_index=start,
                last_character_index=end
            ))
        elif isinstance(node, ast.FunctionDef):
            start = line_offset[node.lineno - 1]
            end = line_offset[node.end_lineno]
            chunk_text = content[start:end]
            result.append(Chunk(
                content=chunk_text,
                file_path=file_path,
                first_character_index=start,
                last_character_index=end
            ))
    return result


if __name__ == "__main__":
    test_content = "# Installation\nShort section here.\n\n# Configuration\nAlso short.\n\n# Very Long Section\n" + "x" * 3000

    result = chunk_markdown(test_content, "test.md", 2000)
    for chunk in result:
        print(f"[{chunk.first_character_index}:{chunk.last_character_index}] ({len(chunk.content)} chars)")
