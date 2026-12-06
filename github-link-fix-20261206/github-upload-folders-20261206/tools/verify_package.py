"""Check publication files without importing JAX or loading pickle data."""
from pathlib import Path
import ast
import hashlib
import json
import re
import sys
from urllib.parse import unquote

DATA_ROOT = Path(__file__).resolve().parents[1]
ROOT = DATA_ROOT if (DATA_ROOT / 'SHA256SUMS').is_file() else DATA_ROOT.parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_sums(manifest, base):
    count = 0
    for line in manifest.read_text(encoding='utf-8').splitlines():
        expected, relative = line.split('  ', 1)
        path = (base / relative).resolve()
        if not path.is_relative_to(base.resolve()):
            raise ValueError('Checksum path escapes root: ' + relative)
        if not path.is_file() or digest(path) != expected:
            raise ValueError('Missing or changed file: ' + relative)
        count += 1
    return count


def check_links():
    count = 0
    for path in ROOT.rglob('*.md'):
        if '.git' in path.relative_to(ROOT).parts:
            continue
        content = path.read_text(encoding='utf-8')
        content = re.sub(r'```.*?```', '', content, flags=re.S)
        content = re.sub(r'\$\$.*?\$\$', '', content, flags=re.S)
        content = re.sub(r'\$[^\n$]+\$', '', content)
        content = re.sub(r'`[^`]+`', '', content)
        for target in re.findall(r'!?\[[^\]\n]*\]\(([^()\n]+)\)', content):
            if re.match(r'^[a-zA-Z][a-zA-Z0-9+.-]*:', target) or target.startswith('#'):
                continue
            target = unquote(target.split('#', 1)[0])
            if target and not (path.parent / target).exists():
                raise ValueError('Broken link in ' + str(path.relative_to(ROOT)) + ': ' + target)
            count += 1
    return count


def check_markdown_structure():
    documents = tables = math_blocks = 0
    for path in ROOT.rglob('*.md'):
        if '.git' in path.relative_to(ROOT).parts:
            continue
        documents += 1
        fence = None
        expression = []
        width = None
        for line_number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
            if line.startswith('```'):
                if fence is None:
                    fence = line[3:].strip()
                    expression = []
                else:
                    if fence == 'math':
                        math_blocks += 1
                        value = '\n'.join(expression)
                        if '<' in value or r'\operatorname' in value:
                            raise ValueError('Use GitHub-compatible math syntax in ' + str(path.relative_to(ROOT)))
                        depth = 0
                        for character in re.sub(r'\\[{}]', '', value):
                            if character == '{':
                                depth += 1
                            elif character == '}':
                                depth -= 1
                            if depth < 0:
                                raise ValueError('Unbalanced math braces in ' + str(path.relative_to(ROOT)))
                        if depth:
                            raise ValueError('Unbalanced math braces in ' + str(path.relative_to(ROOT)))
                    fence = None
                width = None
                continue
            if fence is not None:
                if fence == 'math':
                    expression.append(line)
                continue
            if line.lstrip().startswith('|'):
                count = len(re.split(r'(?<!\\)\|', line.strip().strip('|')))
                if width is None:
                    width = count
                    tables += 1
                elif count != width:
                    raise ValueError('Table column mismatch in ' + str(path.relative_to(ROOT)) + ':' + str(line_number))
            else:
                width = None
        if fence is not None:
            raise ValueError('Unclosed code fence in ' + str(path.relative_to(ROOT)))
    return documents, tables, math_blocks


def main():
    checksummed = check_sums(ROOT / 'SHA256SUMS', ROOT)
    inner = check_sums(DATA_ROOT / 'flow_code/SHA256SUMS', DATA_ROOT / 'flow_code')
    parsed = 0
    for path in ROOT.rglob('*.py'):
        if '.git' in path.relative_to(ROOT).parts:
            continue
        ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
        parsed += 1
    recorded = json.loads((DATA_ROOT / 'latest_Z8/run.json').read_text(encoding='utf-8'))['source_files']
    for name, expected in recorded.items():
        current = DATA_ROOT / 'flow_code/scripts' / name
        snapshot = DATA_ROOT / 'latest_Z8/code' / name
        if digest(current) != expected or digest(snapshot) != expected:
            raise ValueError('Recorded source mismatch: ' + name)
    links = check_links()
    documents, tables, math_blocks = check_markdown_structure()
    print(json.dumps(dict(passed=True, root_files_checked=checksummed,
        flow_files_checked=inner, python_files_parsed=parsed,
        recorded_training_sources_checked=len(recorded), local_markdown_links_checked=links,
        markdown_documents_checked=documents, markdown_tables_checked=tables, math_blocks_checked=math_blocks,
        pickle_loaded=False, scientific_training_or_convergence_test=False), indent=2))


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, SyntaxError) as error:
        print('VERIFICATION FAILED: ' + str(error), file=sys.stderr)
        raise SystemExit(1)
