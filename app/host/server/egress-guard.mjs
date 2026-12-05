/**
 * Fork (2026-12-05, owner): the host itself reaches this computer only.
 *
 * The packaged app's host (STRATA_PACKAGED=1) has no reason to reach the internet: the page, the chat, the engine, Control and
 * the monitor all live on this computer; model downloads are Control's (strata_control/egress.py: Hugging Face only), and the
 * Cloudflare connector is never fetched in the app (acquisition.mjs). This guard makes that a rule instead of a reading of the
 * code: every outgoing TCP / TLS / UDP connection of this process (fetch, http, https, net, tls, dgram all end in these two
 * places) to an address that is not this computer is refused before any name lookup, and the refusal is logged once per host.
 *
 * It covers this process only. Connections made TO the host (the API, LAN sharing) are not outgoing and are untouched; the
 * programs it starts (Control, the engine, cloudflared) are other processes (Control has its own guard).
 *
 * Off: a source checkout and the tests (not packaged), or STRATA_HOST_EGRESS=open for a one-off diagnosis.
 */
import net from 'node:net';
import dgram from 'node:dgram';
import os from 'node:os';

let installed = false;
const reported = new Set();

/** Is `host` this computer: loopback names and addresses, or one of this computer's own interface addresses. */
export function isThisComputer(host) {
  if (host === undefined || host === null || host === '') return true;              // Node's default host is localhost
  const h = String(host).trim().toLowerCase().replace(/^\[|\]$/g, '');
  if (h === 'localhost' || h.endsWith('.localhost')) return true;
  if (h === '::1' || h === '0:0:0:0:0:0:0:1' || h === '::' || h === '0.0.0.0') return true;
  if (/^127\.\d{1,3}\.\d{1,3}\.\d{1,3}$/.test(h)) return true;
  if (h.startsWith('::ffff:') && /^127\./.test(h.slice(7))) return true;
  try {
    for (const list of Object.values(os.networkInterfaces())) {
      for (const a of list ?? []) if (String(a.address).toLowerCase() === h) return true;
    }
  } catch { /* no interface list: only loopback counts */ }
  return false;
}

function refusal(host, port) {
  const err = new Error(`StrataFork: the app does not connect to ${host}${port ? `:${port}` : ''} (this computer only)`);
  err.code = 'STRATA_EGRESS_REFUSED';
  const key = `${host}`;
  if (!reported.has(key)) {
    reported.add(key);
    try { process.stderr.write(`[strata] egress refused: ${host}${port ? `:${port}` : ''}\n`); } catch { /* no stderr */ }
  }
  return err;
}

/** The host and port a net.Socket#connect call names (options object, (port, host), or a pipe path). */
export function connectTarget(args) {
  const a = args[0];
  if (Array.isArray(a)) return connectTarget(a);                                     // internal normalized form
  if (a && typeof a === 'object') {
    if (a.path) return null;                                                         // a named pipe / unix socket: this computer
    return { host: a.host ?? a.hostname, port: a.port };
  }
  if (typeof a === 'string' && !/^\d+$/.test(a)) return null;                      // connect(path)
  return { host: typeof args[1] === 'string' ? args[1] : undefined, port: a };
}

export function shouldGuard(env = process.env) {
  return env.STRATA_PACKAGED === '1' && String(env.STRATA_HOST_EGRESS ?? '').toLowerCase() !== 'open';
}

/** Install the guard (once). `force` installs it whatever the environment says (the tests). */
export function installEgressGuard({ force = false, env = process.env } = {}) {
  if (installed || (!force && !shouldGuard(env))) return installed;
  installed = true;
  const connect = net.Socket.prototype.connect;
  net.Socket.prototype.connect = function guardedConnect(...args) {
    const target = connectTarget(args);
    if (target && !isThisComputer(target.host)) {
      const err = refusal(target.host, target.port);
      process.nextTick(() => this.destroy(err));
      return this;
    }
    return connect.apply(this, args);
  };
  const send = dgram.Socket.prototype.send;
  dgram.Socket.prototype.send = function guardedSend(...args) {
    // send(msg, [offset, length,] port, address, cb): the address is the first string after the message
    const address = args.slice(1).find(x => typeof x === 'string');
    if (address !== undefined && !isThisComputer(address)) {
      const err = refusal(address);
      const cb = args.find(x => typeof x === 'function');
      if (cb) process.nextTick(() => cb(err)); else process.nextTick(() => this.emit('error', err));
      return;
    }
    return send.apply(this, args);
  };
  const dconnect = dgram.Socket.prototype.connect;
  dgram.Socket.prototype.connect = function guardedDgramConnect(port, address, cb) {
    const host = typeof address === 'string' ? address : undefined;
    if (host !== undefined && !isThisComputer(host)) {
      const err = refusal(host, port);
      const done = typeof address === 'function' ? address : cb;
      if (done) process.nextTick(() => done(err)); else process.nextTick(() => this.emit('error', err));
      return;
    }
    return dconnect.apply(this, arguments);
  };
  return true;
}

installEgressGuard();
