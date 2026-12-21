package dev.kroma.open

import android.view.Gravity
import android.view.View
import android.widget.LinearLayout

internal fun MainActivity.residentSettings(): View {
    val options = ResidentOptions.read(prefs)
    var folded = prefs.getBoolean("resident_folded", false)
    val title = text("", 15f, true).apply {
        gravity = Gravity.CENTER_VERTICAL
        setPadding(px(14), 0, 0, 0)
        background = ripple(round(FIELD, 14)); isFocusable = true
    }
    val cache = toggle(tr(R.string.resident_cache), options.cache) { on ->
        prefs.edit().putBoolean(ResidentOptions.CACHE, on).apply()
        if (!on) Resident.clearText()
        on
    }
    val times = ResidentOptions.times
    val duration = dropdown(tr(R.string.resident_duration), times.map {
        if (it == 0) tr(R.string.resident_always) else tr(R.string.resident_minutes, it)
    }, times.indexOf(options.minutes)) { idx ->
        val minutes = times[idx]
        prefs.edit().putInt(ResidentOptions.MINUTES, minutes).apply()
        Resident.reschedule(minutes)
    }.first
    val info = note("", 13f)
    val release = button(tr(R.string.resident_release)) { Resident.release() }
    val body = stack(4, 9, arrayOf(note(tr(R.string.resident_hint), 12f), cache.view, duration, info, release))
    val refresh = object : Runnable {
        override fun run() {
            val state = Resident.state
            val label = when (state) {
                Resident.State.EMPTY -> R.string.resident_empty
                Resident.State.READY -> R.string.resident_ready
                Resident.State.TEXT -> R.string.resident_text_only
                Resident.State.WORKING -> R.string.resident_working
                Resident.State.RELEASING -> R.string.resident_pending
            }
            val id = Resident.model.ifEmpty { loraModel }
            val line = ModelKind.family(id) + "  ·  " + tr(label)
            info.text = line + "\n" + tr(R.string.free_memory, "%.1f GB".format(availMb() / 1024.0))
            release.isEnabled = state != Resident.State.EMPTY && state != Resident.State.RELEASING
            if (body.isAttachedToWindow && body.visibility == View.VISIBLE) body.postDelayed(this, 1000)
        }
    }
    body.addOnAttachStateChangeListener(object : View.OnAttachStateChangeListener {
        override fun onViewAttachedToWindow(v: View) { if (v.visibility == View.VISIBLE) refresh.run() }
        override fun onViewDetachedFromWindow(v: View) { v.removeCallbacks(refresh) }
    })
    fun render(on: Boolean) {
        title.text = (if (!on) "" else if (folded) "▸  " else "▾  ") + tr(R.string.resident_title)
        title.isEnabled = on
        title.stateDescription = tr(if (!on) R.string.kxxy_off else if (folded) R.string.kxxy_collapsed else R.string.kxxy_expanded)
        body.visibility = if (on && !folded) View.VISIBLE else View.GONE
        body.removeCallbacks(refresh)
        if (body.visibility == View.VISIBLE) refresh.run()
    }
    val master = toggle("", prefs.getBoolean(ResidentOptions.ON, false)) { on ->
        prefs.edit().putBoolean(ResidentOptions.ON, on).apply()
        if (on) { folded = false; prefs.edit().putBoolean("resident_folded", false).apply() }
        else Resident.release()
        render(on); on
    }.view.apply { contentDescription = tr(R.string.resident_title) }
    title.setOnClickListener {
        folded = !folded; prefs.edit().putBoolean("resident_folded", folded).apply(); render(master.isChecked)
    }
    val header = LinearLayout(this).apply {
        gravity = Gravity.CENTER_VERTICAL; background = round(FIELD, 14)
        addView(title, LinearLayout.LayoutParams(0, px(50), 1f)); addView(master)
    }
    render(master.isChecked)
    return stack(0, 0, arrayOf(header, body))
}
