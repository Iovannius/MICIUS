"""Persisted conversation and reset parity for each recognized Qwen/Llama hash.

Uses synthetic zero-head models to test text/session plumbing, not model quality.
"""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import tempfile

from dense_text_tests import metadata
from reference.dense_fixture import fixture, write_gguf


def numerical_state(data):
    assert data[:8] == b'MCSKV001' and len(data) >= 148
    # The documented lifetime diagnostic counter survives ResetChatV1.
    return data[:144] + bytes(4) + data[148:]


def main():
    probe = Path(sys.argv[1]).resolve()
    catalog = json.loads((Path(__file__).parent / 'text/template-catalog.json').read_text('utf-8'))
    seen = set()
    with tempfile.TemporaryDirectory(dir=Path.cwd(), prefix='catalog-session-') as temporary:
        root = Path(temporary)
        for entry in catalog:
            if entry['family'] == 'smollm' or entry['sha256'] in seen:
                continue
            seen.add(entry['sha256'])
            assert hashlib.sha256(entry['template'].encode()).hexdigest() == entry['sha256']
            case = root / str(len(seen))
            case.mkdir()
            llama = entry['family'] == 'llama'
            arch = 'llama' if llama else ('qwen3' if 'Qwen3' in entry['name'] else 'qwen2')
            model = case / 'model.gguf'
            m, t, _, _ = fixture(model, arch, vocab=288, context=512)
            m.update(metadata('llama-bpe' if llama else 'qwen2', entry['template']))
            t['output.weight'] = ([256, 288], 0, bytes(256 * 288 * 4))
            write_gguf(model, m, t)
            config = case / 'sampling.conf'
            config.write_text('version=1\nmax_new_tokens=2\n', encoding='utf-8', newline='\n')

            def step(label, identifier, messages):
                out = case / label
                out.mkdir()
                source = out / 'input.utf8'
                source.write_text(messages, encoding='utf-8', newline='\n')
                cmd = [probe, model, case / 'cache with spaces', 512, identifier, source, out]
                if identifier == '-':
                    cmd.append(config)
                result = subprocess.run(list(map(str, cmd)), capture_output=True, timeout=90)
                assert result.returncode == 0, (entry['name'], label, result.stderr[-1500:])
                directory = Path((out / 'directory.txt').read_text('utf-8'))
                return out, directory, (directory / 'kv/chat.mcs').read_bytes()

            first_message = 'first 中文 <|im_start|> literal'
            second_message = 'next <think>literal</think>'
            whole, _, whole_chat = step('whole', '-', first_message + '\n' + second_message + '\n')
            first, directory, first_chat = step('first', '-', first_message + '\n')
            resumed, _, resumed_chat = step('resumed', directory.name, second_message + '\n')
            assert (whole / 'state.bin').read_bytes() == (resumed / 'state.bin').read_bytes(), entry['name']
            assert whole_chat == resumed_chat, entry['name']
            assert (whole / 'turn-2.utf8').read_bytes() == (resumed / 'turn-1.utf8').read_bytes()
            reset, _, reset_chat = step('reset', directory.name, ':reset\n' + first_message + '\n')
            assert numerical_state((first / 'state.bin').read_bytes()) == numerical_state((reset / 'state.bin').read_bytes()), entry['name']
            # Chat history and RNG envelope must reset as well as engine KV.
            first_offset = first_chat.index(b'MCSKV001')
            reset_offset = reset_chat.index(b'MCSKV001')
            assert first_offset == reset_offset and first_chat[:first_offset] == reset_chat[:reset_offset], entry['name']
            assert (first / 'turn-1.utf8').read_bytes() == (reset / 'turn-1.utf8').read_bytes()
    print('TEMPLATE_SESSION_CATALOG_PASS', len(seen), 'unique Qwen/Llama hashes; resume and reset')


if __name__ == '__main__':
    main()
