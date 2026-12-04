#!/usr/bin/env node
/**
 * Records a real TARANG backend storyline run into frontend/public/demo-recording.json:
 *   normal -> acoustic noise (w_acoustic -> 0) -> 2nd fault (abstain) -> reconnect (HEALTHY + latency)
 *
 * Usage:
 *   node scripts/record_demo.mjs
 *   TARANG_BACKEND_URL=http://127.0.0.1:8000 node scripts/record_demo.mjs
 */

import { spawn } from 'node:child_process'
import fs from 'node:fs'
import net from 'node:net'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const REPO_ROOT = path.resolve(__dirname, '..')
const BACKEND_DIR = path.join(REPO_ROOT, 'backend')
const OUT_PATH = path.join(REPO_ROOT, 'frontend', 'public', 'demo-recording.json')
const SESSION_ID = 'tarang-demo-recorder'
const MAX_BYTES = 1_500_000

function findFreePort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer()
    srv.unref()
    srv.on('error', reject)
    srv.listen(0, '127.0.0.1', () => {
      const addr = srv.address()
      const port = typeof addr === 'object' && addr ? addr.port : 8000
      srv.close((err) => (err ? reject(err) : resolve(port)))
    })
  })
}

function resolvePythonBin() {
  const candidates = [
    path.join(BACKEND_DIR, '.venv', 'Scripts', 'python.exe'),
    path.join(BACKEND_DIR, '.venv', 'bin', 'python'),
    'python',
    'python3',
  ]
  for (const c of candidates) {
    if (c === 'python' || c === 'python3' || fs.existsSync(c)) return c
  }
  return 'python'
}

async function waitForHealth(baseUrl, timeoutMs = 30000) {
  const deadline = Date.now() + timeoutMs
  while (Date.now() < deadline) {
    try {
      const res = await fetch(`${baseUrl}/health`)
      if (res.ok) return await res.json()
    } catch {
      // keep polling until deadline
    }
    await new Promise((r) => setTimeout(r, 250))
  }
  throw new Error(`Timed out waiting for ${baseUrl}/health`)
}

async function apiJson(baseUrl, route, init = {}) {
  const res = await fetch(`${baseUrl}${route}`, {
    ...init,
    headers: {
      'Content-Type': 'application/json',
      'X-Session-Id': SESSION_ID,
      ...(init.headers ?? {}),
    },
  })
  if (!res.ok) {
    const txt = await res.text()
    throw new Error(`HTTP ${res.status} on ${route}: ${txt}`)
  }
  if (res.status === 204) return null
  return res.json()
}

function openWsCollector(wsBaseUrl) {
  return new Promise((resolve, reject) => {
    const ws = new WebSocket(`${wsBaseUrl}/ws/stream?session_id=${encodeURIComponent(SESSION_ID)}`)
    const queue = []
    let waiter = null
    let closed = false

    ws.onopen = () => resolve({
      nextFrame: (timeoutMs = 10000) => {
        if (queue.length > 0) return Promise.resolve(queue.shift())
        if (closed) return Promise.reject(new Error('WebSocket closed'))
        return new Promise((res, rej) => {
          const timer = setTimeout(() => {
            waiter = null
            rej(new Error('Timed out waiting for WebSocket StreamFrame'))
          }, timeoutMs)
          waiter = (frame) => {
            clearTimeout(timer)
            waiter = null
            res(frame)
          }
        })
      },
      close: () => {
        closed = true
        ws.close()
      },
    })

    ws.onmessage = (ev) => {
      const parsed = JSON.parse(String(ev.data))
      if (parsed && typeof parsed.seq === 'number' && Array.isArray(parsed.modalities)) {
        if (waiter) waiter(parsed)
        else queue.push(parsed)
      }
    }

    ws.onerror = (err) => reject(err instanceof Error ? err : new Error('WebSocket connection error'))
    ws.onclose = () => {
      closed = true
    }
  })
}

async function pushRecordedFrame(baseUrl, frames, rawFrame, storyStage) {
  const recoveryStatus = await apiJson(baseUrl, '/api/recovery/status')
  frames.push({
    ...rawFrame,
    recording: true,
    story_stage: storyStage,
    recovery_status: recoveryStatus,
  })
  return recoveryStatus
}

async function main() {
  let baseUrl = process.env.TARANG_BACKEND_URL?.replace(/\/$/, '') ?? ''
  let spawnedProc = null
  let tmpDir = null

  try {
    if (!baseUrl) {
      const port = await findFreePort()
      baseUrl = `http://127.0.0.1:${port}`
      tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'tarang-record-'))
      const dbPath = path.join(tmpDir, 'record.db').replace(/\\/g, '/')
      const pythonBin = resolvePythonBin()
      spawnedProc = spawn(
        pythonBin,
        ['-m', 'uvicorn', 'app.main:app', '--host', '127.0.0.1', '--port', String(port)],
        {
          cwd: BACKEND_DIR,
          env: {
            ...process.env,
            TARANG_ENV: 'development',
            REPLAY_SOURCE: 'dataset',
            DATABASE_URL: `sqlite:///${dbPath}`,
          },
          stdio: ['ignore', 'pipe', 'pipe'],
        },
      )
      spawnedProc.stderr?.on('data', () => {})
      spawnedProc.stdout?.on('data', () => {})
      await waitForHealth(baseUrl, 45000)
    } else {
      await waitForHealth(baseUrl, 15000)
    }

    const wsBaseUrl = baseUrl.replace(/^http/, 'ws')
    const [machines, runs, experiments] = await Promise.all([
      apiJson(baseUrl, '/api/machines'),
      apiJson(baseUrl, '/api/runs'),
      apiJson(baseUrl, '/api/experiments'),
    ])

    await apiJson(baseUrl, '/api/replay/start', {
      method: 'POST',
      body: JSON.stringify({ run_id: 'dataset3', speed: 2.0, loop: true }),
    })

    const collector = await openWsCollector(wsBaseUrl)
    const frames = []

    try {
      // 1. Normal healthy baseline frames
      for (let i = 0; i < 4; i += 1) {
        const frame = await collector.nextFrame()
        await pushRecordedFrame(baseUrl, frames, frame, 'normal')
      }

      // 2. Inject headline ACOUSTIC NOISE fault -> verify acoustic weight == 0 & FAILED
      await apiJson(baseUrl, '/api/failures', {
        method: 'POST',
        body: JSON.stringify({
          modality: 'acoustic',
          type: 'noise',
          severity: 1.0,
          start_s: 0,
          duration_s: 600,
          seed: 42,
        }),
      })
      const acoImmediate = await apiJson(baseUrl, '/api/replay/current')
      const acoMod = acoImmediate.modalities.find((m) => m.modality === 'acoustic')
      if (!acoMod || (acoMod.weight !== 0 && acoMod.recovery_phase !== 'failed')) {
        throw new Error(`Expected acoustic weight=0/failed after injection, got ${JSON.stringify(acoMod)}`)
      }
      await pushRecordedFrame(baseUrl, frames, acoImmediate, 'acoustic_noise')
      for (let i = 0; i < 3; i += 1) {
        const frame = await collector.nextFrame()
        await pushRecordedFrame(baseUrl, frames, frame, 'acoustic_noise')
      }

      // 3. Inject second physical fault (power stale) -> verify abstained === true
      await apiJson(baseUrl, '/api/failures', {
        method: 'POST',
        body: JSON.stringify({
          modality: 'power',
          type: 'stale',
          severity: 1.0,
          start_s: 0,
          duration_s: 600,
          seed: 42,
        }),
      })
      const secondImmediate = await apiJson(baseUrl, '/api/replay/current')
      if (!secondImmediate.trust?.abstained) {
        throw new Error('Expected trust.abstained === true after second fault')
      }
      await pushRecordedFrame(baseUrl, frames, secondImmediate, 'abstain_second_fault')
      for (let i = 0; i < 3; i += 1) {
        const frame = await collector.nextFrame()
        await pushRecordedFrame(baseUrl, frames, frame, 'abstain_second_fault')
      }

      // 4. Reconnect both failed modalities & track PROBATION -> RESTORING -> HEALTHY w/ latency_ms
      await apiJson(baseUrl, '/api/replay/speed', {
        method: 'POST',
        body: JSON.stringify({ speed: 8.0 }),
      })
      await apiJson(baseUrl, '/api/recovery/reconnect', {
        method: 'POST',
        body: JSON.stringify({ modality: 'acoustic' }),
      })
      await apiJson(baseUrl, '/api/recovery/reconnect', {
        method: 'POST',
        body: JSON.stringify({ modality: 'power' }),
      })

      let healthyWithLatency = false
      let lastRecStatus = []
      for (let step = 0; step < 40; step += 1) {
        const frame = await collector.nextFrame()
        const recStatus = await pushRecordedFrame(baseUrl, frames, frame, 'recovery')
        lastRecStatus = recStatus
        const physicalRec = recStatus.filter((r) => r.modality !== 'mtconnect')
        const allHealthy = physicalRec.every((r) => r.recovery_phase === 'healthy')
        const hasLatency = physicalRec.some(
          (r) => (r.modality === 'acoustic' || r.modality === 'power') && typeof r.latency_ms === 'number',
        )
        if (allHealthy && hasLatency) {
          healthyWithLatency = true
          for (let tail = 0; tail < 2; tail += 1) {
            const tailFrame = await collector.nextFrame()
            await pushRecordedFrame(baseUrl, frames, tailFrame, 'recovery')
          }
          break
        }
      }
      if (!healthyWithLatency) {
        throw new Error(
          `Timed out waiting for acoustic & power HEALTHY with latency_ms; last=${JSON.stringify(lastRecStatus)}`,
        )
      }
    } finally {
      collector.close()
    }

    const payload = {
      recording: true,
      label: 'Recorded demo session (offline)',
      recorded_at: new Date().toISOString(),
      run_id: frames[0]?.run_id ?? 'dataset16',
      machines,
      runs,
      experiments,
      frames,
    }

    fs.mkdirSync(path.dirname(OUT_PATH), { recursive: true })
    const serialized = JSON.stringify(payload)
    fs.writeFileSync(OUT_PATH, serialized, 'utf-8')
    const byteSize = Buffer.byteLength(serialized, 'utf-8')
    if (byteSize >= MAX_BYTES) {
      throw new Error(`Recorded bundle size ${byteSize} bytes exceeds limit ${MAX_BYTES}`)
    }
    console.log(
      `Recorded ${frames.length} real frames (${(byteSize / 1024).toFixed(1)} KB) -> ${OUT_PATH}`,
    )
  } finally {
    if (spawnedProc && !spawnedProc.killed) {
      await new Promise((resolveExit) => {
        const forceTimer = setTimeout(resolveExit, 3000)
        spawnedProc.once('exit', () => {
          clearTimeout(forceTimer)
          resolveExit()
        })
        spawnedProc.kill('SIGTERM')
      })
    }
    if (tmpDir) {
      try {
        fs.rmSync(tmpDir, { recursive: true, force: true })
      } catch {
        // Ignore locked SQLite cleanup delay on Windows
      }
    }
  }
}

main().catch((err) => {
  console.error(err)
  process.exit(1)
})
