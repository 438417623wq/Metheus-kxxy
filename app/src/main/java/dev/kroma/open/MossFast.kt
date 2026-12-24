package dev.kroma.open

import java.io.File
import java.io.IOException
import java.util.stream.IntStream

/** Host-side operations only. DSP sessions and their buffers stay on the image worker. */
internal object MossFast {
    // The input projection is dead once copied to the direct sequence buffer. Read the
    // result back into that same array. Reduce each row in the original order, then
    // combine RMS weighting and head modulation without another full-size tensor.
    fun head(x: FloatArray, norm: FloatArray, mod: FloatArray) {
        val d = norm.size
        require(d > 0 && x.size % d == 0 && mod.size == 2 * d)
        val rows = x.size / d
        val chunks = if (x.size < 262144) 1 else minOf(4, rows, Runtime.getRuntime().availableProcessors())
        fun process(chunk: Int) {
            for (r in chunk * rows / chunks until (chunk + 1) * rows / chunks) {
                val base = r * d
                var sum = 0.0
                for (c in 0 until d) { val v = x[base + c]; sum += v * v }
                val k = (1.0 / Math.sqrt(sum / d + 1e-6)).toFloat()
                for (c in 0 until d) {
                    x[base + c] = x[base + c] * k * norm[c] * (1f + mod[d + c]) + mod[c]
                }
            }
        }
        if (chunks == 1) process(0) else IntStream.range(0, chunks).parallel().forEach { process(it) }
    }

    // Adding a finite bias cannot turn a non-finite input into a finite result. Check
    // once, including overflow from the addition. Failure falls back to CPU projection.
    fun applyBias(x: FloatArray, bias: FloatArray?): Boolean {
        if (bias == null) return x.all { it.isFinite() }
        require(bias.isNotEmpty() && x.size % bias.size == 0)
        var i = 0
        while (i < x.size) for (b in bias) {
            val v = x[i] + b
            if (!v.isFinite()) return false
            x[i++] = v
        }
        return true
    }

    // Warm the filesystem cache only. Leave room for the encoder, VAE and drawing
    // engine; never pin pages or read an entire checkpoint. No extra DSP handle.
    fun budget(availableMb: Long): Long = ((availableMb - 5120).coerceIn(0, 1024) / 4) shl 20

    fun <T> duringEncoding(dir: File, adapters: List<File>, limit: Long, stop: () -> Boolean, encode: () -> T): T {
        if (limit <= 0 || stop()) return encode()
        val reader = kotlin.concurrent.thread(name = "moss-read-ahead", isDaemon = true) {
            try {
                android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_BACKGROUND)
                val bytes = warm(dir, adapters, limit) { Thread.currentThread().isInterrupted || stop() }
                Logs.add("moss: read ahead " + (bytes shr 20) + " MiB")
            } catch (_: RuntimeException) { /* Optional I/O must never crash the worker. */ }
        }
        return try { encode() } finally {
            reader.interrupt()
            // Do not hold generation up on a slow filesystem. No engine references
            // are shared; a pending read exits at the next 256 KiB boundary.
            reader.join(25)
        }
    }

    fun warm(dir: File, adapters: List<File>, limit: Long, stop: () -> Boolean): Long {
        if (limit <= 0 || stop()) return 0
        val buffer = ByteArray(256 * 1024)
        var total = 0L
        fun read(file: File, until: Long) {
            file.inputStream().use { input ->
                while (total < until && !stop()) {
                    val n = input.read(buffer, 0, minOf(buffer.size.toLong(), until - total).toInt())
                    if (n <= 0) break
                    total += n
                }
            }
        }
        try {
            // Opening K2 prepares adapters before it starts streaming block 0.
            for (adapter in adapters) {
                if (total >= limit / 2 || stop()) break
                for (file in adapter.listFiles().orEmpty()) {
                    if (total >= limit / 2 || stop()) break
                    if (file.name.startsWith("layers.") && file.name.endsWith(".f16")) read(file, limit / 2)
                }
            }
            for (block in 0 until 42) {
                if (total >= limit || stop()) break
                val file = File(dir, "weights_b$block.f16")
                if (!file.isFile) break
                read(file, limit)
            }
        } catch (_: IOException) { /* A prefetch miss must not fail the picture. */ }
        catch (_: SecurityException) { /* The engine will check required files itself. */ }
        return total
    }
}
