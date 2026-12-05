import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { constants as fsConstants, existsSync, mkdirSync, mkdtempSync, readdirSync, rmSync, utimesSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { EventHub } from '../server/util.mjs';
import { createChatStore } from '../server/chat-store.mjs';

// Fork: the native-control/MCP, workspace search and agent-cleanup tests are left out (those parts are removed in this fork).
test('EventHub.send short-circuits before JSON serialization when 0 clients are connected', () => {
  const hub = new EventHub();
  let serialized = 0;
  const payload = {
    toJSON() {
      serialized++;
      return { ok: true };
    },
  };

  hub.send('monitor', payload);
  assert.equal(serialized, 0, 'zero-client hub must not serialize payloads');

  const chunks = [];
  const res = Object.assign(new EventEmitter(), {
    writableNeedDrain: false,
    writableLength: 0,
    writeHead() {},
    write(chunk) { chunks.push(String(chunk)); },
    destroy() {},
  });
  hub.add(res);
  assert.equal(hub.size, 1);

  hub.send('monitor', payload);
  assert.equal(serialized, 1, 'connected client receives serialized SSE event');
  assert.ok(chunks.some(c => c.includes('event: monitor')));

  res.emit('close');
  assert.equal(hub.size, 0);
  hub.send('monitor', payload);
  assert.equal(serialized, 1, 'serialization stops again once last client disconnects');
});


test('chatStore.remove(id) deletes matching conflicts/<id>.rev*.json files without touching other chats', async () => {
  const root = mkdtempSync(join(tmpdir(), 'strata-lw-chats-'));
  try {
    const store = createChatStore({ dir: root });
    await store.save('chat-alpha', JSON.stringify({ id: 'chat-alpha', title: 'Alpha', messages: ['v1'] }));
    await store.save('chat-alpha', JSON.stringify({ id: 'chat-alpha', title: 'Alpha', messages: ['v2'] }), { baseRev: 0 });
    await store.save('chat-alpha.rev9', JSON.stringify({ id: 'chat-alpha.rev9', title: 'Other', messages: ['v1'] }));
    await store.save('chat-alpha.rev9', JSON.stringify({ id: 'chat-alpha.rev9', title: 'Other', messages: ['v2'] }), { baseRev: 0 });

    const conflictsDir = join(root, 'chats', 'conflicts');
    assert.ok(existsSync(join(conflictsDir, 'chat-alpha.rev1.json')));
    assert.ok(existsSync(join(conflictsDir, 'chat-alpha.rev9.rev1.json')));

    await store.remove('chat-alpha');
    assert.equal(existsSync(join(conflictsDir, 'chat-alpha.rev1.json')), false, 'deleted chat conflict revisions removed');
    assert.equal(existsSync(join(conflictsDir, 'chat-alpha.rev9.rev1.json')), true, 'neighbor chat conflict preserved');
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});
