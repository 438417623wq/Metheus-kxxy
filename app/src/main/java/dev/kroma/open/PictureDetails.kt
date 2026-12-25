package dev.kroma.open

import android.graphics.Color
import android.text.SpannableStringBuilder
import android.text.Spanned
import android.text.style.ForegroundColorSpan
import android.text.style.RelativeSizeSpan
import org.json.JSONObject
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/** MOSS uses Euler inside Turbo. Restore the selected pair when reusing settings. */
internal fun pictureSampler(m: JSONObject) = m.optString("distill_pair").takeIf {
    m.optString("model_id") == "moss" && it in setOf("turbo4", "turbo8")
} ?: m.optString("sampler")

/** Keep generation dimensions for reuse. Only the enlarged file gets this extra record. */
internal fun enlargedMeta(meta: String?, width: Int, height: Int, millis: Long): String? {
    if (meta == null) return null
    return runCatching {
        val m = JSONObject(meta)
        val previous = m.optJSONObject("upscale")?.optLong("ms", 0L) ?: 0L
        m.put("upscale", JSONObject().put("width", width).put("height", height).put("ms", previous + millis)).toString()
    }.getOrDefault(meta)
}

internal data class PictureDetails(val text: CharSequence, val prompt: String)

/** Read only fields actually saved with this image, never the current model or prompt. */
internal fun pictureDetails(meta: String?): PictureDetails {
    val empty = PictureDetails(tr(R.string.no_information_for_this_picture), "")
    val m = meta?.let { runCatching { JSONObject(it) }.getOrNull() } ?: return empty
    fun str(key: String) = (m.opt(key) as? String)?.takeIf { it.isNotBlank() }
    fun number(value: Double) = java.math.BigDecimal.valueOf(value).stripTrailingZeros().toPlainString()
    fun seconds(sec: Double) = String.format(Locale.US, "%.1fs", sec)
    val out = SpannableStringBuilder()
    val muted = 0xffbabac2.toInt()
    fun line(s: String, color: Int = Color.WHITE, size: Float = 1f) {
        if (s.isBlank()) return
        if (out.isNotEmpty()) out.append('\n')
        val start = out.length
        out.append(s)
        out.setSpan(ForegroundColorSpan(color), start, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
        if (size != 1f) out.setSpan(RelativeSizeSpan(size), start, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
    }
    str("model")?.let { model ->
        line(model.substringBefore(" (for "), size = 1.1f)
        if (" (for " in model) line("(for " + model.substringAfter(" (for "), muted)
    }
    str("finetune")?.let { line(tr(R.string.info_finetune_s).format(it)) }
    val w = m.optInt("width"); val h = m.optInt("height")
    val params = buildList {
        if (w > 0 && h > 0) add("$w×$h")
        if (m.optInt("steps") > 0) add(tr(R.string.info_d_steps).format(m.optInt("steps")))
        str("sampler")?.let { add(it) }
        str("scheduler")?.let { add(it) }
        m.optDouble("cfg").takeIf { it.isFinite() }?.let { add("CFG ${number(it)}") }
        m.optDouble("shift").takeIf { it.isFinite() }?.let { add("Shift ${number(it)}") }
    }
    line(params.joinToString(" · "))
    m.optJSONObject("upscale")?.let { u ->
        val uw = u.optInt("width"); val uh = u.optInt("height")
        if (uw > 0 && uh > 0) {
            val factor = if (w > 0 && h > 0 && uw % w == 0 && uw.toLong()*h == uh.toLong()*w) " ×${uw/w}" else ""
            val time = u.optLong("ms", -1).takeIf { it >= 0 }?.let { " · " + seconds(it/1000.0) }.orEmpty()
            line("${tr(R.string.details_zoom)}$factor  $uw×$uh$time")
        }
    }
    if (!m.isNull("seed")) line(tr(R.string.info_seed_d).format(m.optLong("seed")))
    val loras = m.optJSONArray("loras")
    if (loras != null && loras.length() > 0) {
        for (i in 0 until loras.length()) {
            val item = loras.optJSONObject(i) ?: continue
            val name = (item.opt("name") as? String)?.takeIf { it.isNotBlank() } ?: continue
            val weight = item.optDouble("pct").takeIf { it.isFinite() }?.let {
                java.math.BigDecimal.valueOf(it).movePointLeft(2).stripTrailingZeros().let { n -> n.setScale(maxOf(1, n.scale())).toPlainString() }
            }
            line("LoRA  $name" + (weight?.let { " $it" } ?: ""))
        }
    } else str("lora")?.let { line("LoRA  $it " + m.optString("lora_strength", "")) }
    val source = when (str("source")) {
        "ui" -> tr(R.string.details_ui)
        "tavern" -> tr(R.string.details_tavern)
        "chat" -> tr(R.string.chat)
        "api" -> "API"
        else -> null
    }
    line(listOfNotNull(str("distill_pair")?.let { tr(R.string.details_pair) + "  " + it },
        source?.let { tr(R.string.details_source) + "  " + it }).joinToString("     "))
    m.optJSONObject("gen")?.let { g ->
        val stages = buildList {
            fun stage(key: String, label: String, tagKey: String? = null) {
                g.optLong(key, -1).takeIf { it >= 0 }?.let {
                    val tag = tagKey?.let { tk -> g.optString(tk, "").takeIf { s -> s.isNotEmpty() } }
                    add("$label " + seconds(it/1000.0) + if (tag != null) " ($tag)" else "")
                }
            }
            stage("encode_ms", tr(R.string.details_encode))
            g.optInt("tokens", -1).takeIf { it >= 0 }?.let { add("$it tokens") }
            stage("refiner_ms", "Refiner"); stage("dit_ms", "DiT", "dit_tag"); stage("unet_ms", "UNet"); stage("vae_ms", "VAE")
        }
        val total = g.optDouble("seconds").takeIf { it.isFinite() && it >= 0 }?.let { tr(R.string.details_total) + " " + seconds(it) }
        val prefix = if (stages.isEmpty()) "" else tr(R.string.details_stages) + "  "
        line(prefix + (stages + listOfNotNull(total)).joinToString(" · "))
        fun textInfo(key: String, label: String) {
            val item = g.optJSONObject(key) ?: return
            val cache = if (item.optBoolean("cache_hit")) tr(R.string.details_cache_hit) else tr(R.string.details_cache_miss)
            val source = when (item.optString("source")) {
                "prewarm" -> tr(R.string.details_source_prewarm)
                "batch" -> tr(R.string.details_source_batch)
                "direct" -> tr(R.string.details_source_direct)
                "session" -> tr(R.string.details_source_session)
                else -> tr(R.string.details_source_unknown)
            }
            line("$label: ${tr(R.string.details_text_cache)} $cache · ${tr(R.string.details_source)} $source")
            val backend = when (item.optString("backend")) {
                "qte" -> tr(R.string.details_encoder_qte)
                "engine_fallback" -> tr(R.string.details_encoder_fallback)
                "engine" -> tr(R.string.details_encoder_engine)
                else -> null
            }
            val format = item.optString("format").takeIf { it.isNotBlank() }
            val ms = item.optLong("encode_ms", -1).takeIf { it >= 0 }
            val batch = item.optInt("batch_size", 1).takeIf { it > 1 }
            if (backend != null || format != null || ms != null) {
                val parts = buildList {
                    backend?.let(::add); format?.let(::add)
                    ms?.let { add(tr(R.string.details_origin_encode).format(seconds(it / 1000.0))) }
                    batch?.let { add(tr(R.string.details_batch_size).format(it)) }
                }
                line(tr(R.string.details_encoder) + "  " + parts.joinToString(" · "))
            }
            val q = item.optJSONObject("qte") ?: return
            if (item.optString("source") == "batch") {
                line(tr(R.string.details_prefix_batch))
            } else if (!item.optBoolean("prefix_enabled")) {
                line(tr(R.string.details_prefix_off))
            } else if (q.optBoolean("prefix_hit")) {
                line(tr(R.string.details_prefix_hit).format(q.optInt("prefix_used_tokens")))
            } else if (q.optInt("prefix_saved_tokens") > 0) {
                line(tr(R.string.details_prefix_saved).format(q.optInt("prefix_saved_tokens")))
            } else {
                line(tr(R.string.details_prefix_miss))
            }
            line(tr(R.string.details_qte_layers).format(
                q.optInt("resident_layers"), q.optInt("weight_cache_hits"),
                q.optLong("bytes_read") / (1024.0 * 1024.0), q.optLong("wait_us") / 1000.0
            ))
        }
        textInfo("moss_text", tr(R.string.details_positive_prompt))
        textInfo("moss_negative_text", tr(R.string.details_negative_prompt))
        val a = g.optDouble("battery_start_c"); val b = g.optDouble("battery_end_c"); val avg = g.optDouble("battery_avg_c")
        if (a.isFinite() && b.isFinite() && avg.isFinite()) line(tr(R.string.info_battery).format(a, b, b-a, avg))
    }
    m.optLong("generated_at").takeIf { it > 0 }?.let { line(SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US).format(Date(it)), muted) }
    fun section(id: Int, value: String?) {
        if (value == null) return
        if (out.isNotEmpty()) out.append('\n')
        line(tr(id), 0xffee987b.toInt())
        line(value, 0xffe9e9ed.toInt())
    }
    val prompt = str("prompt")
    val original = str("prompt_original")
    section(R.string.prompt, prompt)
    section(R.string.original, original?.takeUnless { it == prompt })
    section(R.string.fixed_prompt, str("fixed_prompt"))
    section(R.string.negative_prompt, str("negative"))
    return if (out.isEmpty()) empty else PictureDetails(out, prompt ?: original.orEmpty())
}
