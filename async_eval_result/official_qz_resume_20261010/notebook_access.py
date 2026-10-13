"""Use the owned development notebook when the local SSH forward is unavailable."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import time
import urllib.parse
import urllib.request
import uuid

import recovery_tools

sys.path.insert(0, str(Path(__file__).resolve().parent / 'transport-deps'))
import websocket

NOTEBOOK = '73f76e5e-a17a-418f-815d-1283a474607c'


def execute(code, timeout=90):
    info = recovery_tools.call('GetNotebook', {'notebook_id': NOTEBOOK}, service='notebook')
    assert info['status'] == 'RUNNING'
    assert info['project']['id'] == 'project-7e1061b9-ba1f-4cea-a850-9e0ec009aff9'
    access = recovery_tools.call('GetNotebookAccessUrl', {'notebook_id': NOTEBOOK}, service='notebook')
    url = urllib.parse.urlsplit(access['jupyter_url'])
    token = urllib.parse.parse_qs(url.query)['token'][0]
    base = urllib.parse.urlunsplit((url.scheme, url.netloc, url.path.rsplit('/', 1)[0], '', ''))
    headers = {'Authorization': 'token ' + token, 'Content-Type': 'application/json'}
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    def request(path, method='GET', data=None):
        body = json.dumps(data).encode() if data is not None else None
        response = opener.open(urllib.request.Request(base + path, data=body, headers=headers,
                                                     method=method), timeout=30)
        return json.load(response) if response.status != 204 else None
    kernel = request('/api/kernels', 'POST', {'name': 'python3'})
    kernel_id = kernel['id']
    socket = None
    try:
        address = base.replace('https://', 'wss://').replace('http://', 'ws://')
        address += f'/api/kernels/{kernel_id}/channels'
        socket = websocket.create_connection(address, header=['Authorization: token ' + token],
                                             origin=url.scheme + '://' + url.netloc, timeout=20)
        message_id = str(uuid.uuid4())
        session = str(uuid.uuid4())
        socket.send(json.dumps({'header': {'msg_id': message_id, 'session': session,
                               'username': 'evaluation-recovery', 'date': datetime.now(timezone.utc).isoformat(),
                               'msg_type': 'execute_request', 'version': '5.3'},
                               'parent_header': {}, 'metadata': {}, 'channel': 'shell',
                               'content': {'code': code, 'silent': False, 'store_history': False,
                                           'user_expressions': {}, 'allow_stdin': False, 'stop_on_error': True}}))
        result = []
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            socket.settimeout(min(20, max(1, deadline - time.monotonic())))
            try:
                message = json.loads(socket.recv())
            except websocket.WebSocketTimeoutException:
                continue
            if message.get('parent_header', {}).get('msg_id') != message_id:
                continue
            kind = message.get('msg_type') or message['header']['msg_type']
            content = message['content']
            if kind == 'stream':
                result.append(content['text'])
            elif kind in ('execute_result', 'display_data'):
                result.append(content.get('data', {}).get('text/plain', ''))
            elif kind == 'error':
                raise RuntimeError(content['ename'] + ': ' + content['evalue'])
            elif kind == 'status' and content['execution_state'] == 'idle':
                return ''.join(result)
        raise TimeoutError('Development notebook execution timed out')
    finally:
        if socket is not None:
            socket.close()
        request('/api/kernels/' + kernel_id, 'DELETE')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--code')
    parser.add_argument('--file', type=Path)
    parser.add_argument('--timeout', type=float, default=90)
    args = parser.parse_args()
    code = args.file.read_text() if args.file else args.code
    print(re.sub(r'https?://[^\s"\\]+', '[redacted-url]', execute(code, args.timeout)))
