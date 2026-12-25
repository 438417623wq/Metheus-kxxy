package dev.kroma.open

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.PowerManager
import android.os.SystemClock
import org.json.JSONObject
import kotlin.concurrent.thread

/**
 * How a picture was made, for the viewer's information panel: the time it took and the battery's temperature over it
 * (at the start, at the end, the average). The battery is read every 2 seconds from the sticky battery intent: no
 * permission, and the NPU's own sensor is not readable on every phone. One run at a time: [start] at a picture's start,
 * [take] when it is delivered.
 */
object GenStats {
    @Volatile private var t0 = 0L
    @Volatile private var gen = 0
    private val temps = ArrayList<Float>()
    private var mossStart: Conditions? = null
    // Only the generation worker writes these values. No polling or log parsing.
    private var stages = JSONObject()
    fun now() = SystemClock.elapsedRealtime()
    fun record(stage: String, start: Long, tokens: Int? = null, end: Long = now(), tag: String? = null) {
        if (t0 == 0L) return
        stages.put(stage + "_ms", (end - start).coerceAtLeast(0L))
        if (tokens != null) stages.put("tokens", tokens)
        if (!tag.isNullOrEmpty()) stages.put(stage + "_tag", tag)
    }

    /** Store the exact cache decision and encoder measurements with this generation's image metadata. */
    internal fun recordText(key: String, cacheHit: Boolean, tokens: Int, info: TextEncodeInfo?) {
        if (t0 == 0L) return
        val item = JSONObject().put("cache_hit", cacheHit).put("tokens", tokens)
        info?.let {
            item.put("format", it.format)
                .put("backend", it.backend)
                .put("source", it.source)
                .put("encode_ms", it.elapsedMs.coerceAtLeast(0L))
                .put("batch_size", it.batchSize)
                .put("prefix_enabled", it.prefixEnabled)
            it.qte?.let { q ->
                item.put("qte", JSONObject()
                    .put("wait_us", q.waitMicros)
                    .put("total_us", q.totalMicros)
                    .put("resident_layers", q.residentLayers)
                    .put("bytes_read", q.bytesRead)
                    .put("weight_cache_hits", q.weightCacheHits)
                    .put("prefix_hit", q.prefixHit)
                    .put("prefix_used_tokens", q.prefixUsedTokens)
                    .put("prefix_saved_tokens", q.prefixSavedTokens))
            }
        }
        stages.put(key, item)
    }

    private fun battery(ctx: Context): Float? = runCatching {
        ctx.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, -1)
            ?.takeIf { it > 0 }?.let { it / 10f }
    }.getOrNull()

    private data class Conditions(val batteryC: Float?, val thermal: Int?, val availableMb: Long?)

    private fun conditions(ctx: Context, temp: Float?) = Conditions(temp,
        runCatching { ctx.getSystemService(PowerManager::class.java).currentThermalStatus }.getOrNull(),
        MossCore.availableMb().takeIf { it > 0 })

    fun start(ctx: Context, moss: Boolean = false) {
        val app = ctx.applicationContext
        val g = ++gen
        stages = JSONObject()
        t0 = now()
        val start = battery(app)
        mossStart = if (moss) conditions(app, start) else null
        synchronized(temps) { temps.clear(); start?.let { temps.add(it) } }
        thread(isDaemon = true, name = "genstats") {
            while (gen == g) {
                try { Thread.sleep(2000) } catch (_: InterruptedException) { return@thread }
                if (gen != g) break
                battery(app)?.let { synchronized(temps) { if (g == gen) temps.add(it) } }
            }
        }
    }

    /** The run ended without a picture delivered (a song, stopped, failed, refused): the sampling stops. */
    fun stop() { gen++; t0 = 0L; mossStart = null }

    /** The numbers so far, as the picture's "gen" entry; null when no run was started. The sampling stops. */
    fun take(ctx: Context): JSONObject? {
        if (t0 == 0L) return null
        gen++
        val elapsed = now() - t0
        val app = ctx.applicationContext
        val end = battery(app)
        mossStart?.let { before ->
            val after = conditions(app, end)
            // Keep both actual endpoints in one report line. A missing reading is not a zero.
            Logs.add("moss picture: elapsed_ms=$elapsed battery_c=${before.batteryC ?: "?"}->${after.batteryC ?: "?"}" +
                " thermal_status=${before.thermal ?: "?"}->${after.thermal ?: "?"}" +
                " available_mb=${before.availableMb ?: "?"}->${after.availableMb ?: "?"}")
            stages.put("thermal_start", before.thermal).put("thermal_end", after.thermal)
            stages.put("available_start_mb", before.availableMb).put("available_end_mb", after.availableMb)
        }
        mossStart = null
        val all = synchronized(temps) { ArrayList(temps).also { l -> end?.let { l.add(it) } } }
        return stages.apply {
            put("seconds", elapsed / 1000.0)
            if (all.isNotEmpty()) {
                put("battery_start_c", all.first().toDouble()); put("battery_end_c", all.last().toDouble())
                put("battery_avg_c", Math.round(all.average() * 10) / 10.0)
            }
        }.also { t0 = 0L }
    }
}
