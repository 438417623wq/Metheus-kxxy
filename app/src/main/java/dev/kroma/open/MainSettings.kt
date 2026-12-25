package dev.kroma.open

import kotlin.math.roundToInt
import android.app.Activity
import android.app.AlertDialog
import android.content.ContentValues
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Typeface
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.MediaStore
import android.text.InputType
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.view.WindowManager
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.CheckBox
import android.widget.EditText
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.ScrollView
import android.widget.SeekBar
import android.widget.Spinner
import android.widget.TextView
import androidx.core.content.FileProvider
import java.io.File
import kotlin.concurrent.thread
import dev.kroma.open.MainActivity.Job
import dev.kroma.open.MainActivity.Companion.PICK_GRAPH_IMAGE
import dev.kroma.open.MainActivity.Companion.PICK_IMG_START
import dev.kroma.open.MainActivity.Companion.PICK_LORA
import dev.kroma.open.MainActivity.Companion.PICK_MODEL
import dev.kroma.open.MainActivity.Companion.REPO_URL
import dev.kroma.open.MainActivity.Companion.modelName

/* MainActivity: settings, the extended mode panel, presets, the adult option and the bug report */

/** First start: every picture straight to the gallery, or each one looked at first and saved with Save. Settings changes it later. */
internal fun MainActivity.askSaveMode() {
    val opts = arrayOf(tr(R.string.pick_what_to_save_save_button),
                       tr(R.string.save_every_picture_automatically))
    AlertDialog.Builder(this).setTitle(tr(R.string.saving_pictures))
        .setItems(opts) { _, i -> prefs.edit().putBoolean("auto_save", i == 1).apply(); Logs.add("save mode chosen: ${if (i == 1) "auto" else "pick"}")
            status(tr(R.string.you_can_change_this_in_settings)) }
        .setCancelable(false).show()
}

// ---------------------------------------------------------------- settings
/**
 * Everything the app keeps besides the model packs, with its size, in one place: imported models, LoRAs, the LoRA-baked copies of
 * the engine's weights (made again when needed), unfinished downloads -- on the Models screen, under the packs.
 */
internal fun MainActivity.storageCard(): View {
    val list = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
    val head = note(tr(R.string.searching))
    fun size(f: File): Long = if (f.isFile) f.length() else (f.listFiles() ?: emptyArray()).sumOf { size(it) }
    fun gbs(b: Long) = if (b >= (1L shl 30)) "%.1f GB".format(b / 1073741824.0) else "${b shr 20} MB"
    fun ask(title: String, b: Long, what: () -> Unit) { AlertDialog.Builder(this).setTitle(tr(R.string.delete_from_this_phone, title))
        .setMessage(gbs(b)).setPositiveButton(tr(R.string.delete)) { _, _ -> Resident.release(); what() }.setNegativeButton(tr(R.string.cancel), null).show() }
    lateinit var fill: () -> Unit
    fun row(label: String, b: Long, onTap: () -> Unit) = TextView(this).apply {
        text = "$label\n${gbs(b)}"; textSize = 14f; setPadding(px(14), px(11), px(14), px(11)); setTextColor(INK); background = ripple(round(FIELD, 12), 12)
        setOnClickListener { if (!running) onTap() } }
    fill = {
        list.removeAllViews(); head.text = tr(R.string.searching)
        thread {
            // (section title, rows) gathered off the UI thread: sizing a 23 GB folder walks its files
            // each section goes under a group: a model's (its imported models, INT8 copy, LoRAs, prepared copies), then the pictures
            // and the unfinished files. A group folds with a tap on its title (kept): with many downloads the list had no end
            class Sec(val group: String, val title: String, val rows: List<Triple<String, Long, () -> Unit>>)
            val secs = ArrayList<Sec>()
            val customs = Custom.list(models.root).filter { !it.i8copy || Advanced.on }
            for (k in ModelKind.entries) { val custom = customs.filter { it.kind == k.id }.map { m ->
                val b = size(m.dir); val using = Advanced.custom(m.kind) == m.name
                Triple("${m.name}  ·  ${ModelKind.family(m.kind)}" + if (using) "  ·  " + tr(R.string.in_use_2) else "", b, {
                    AlertDialog.Builder(this).setTitle(m.name).setItems(arrayOf(
                        if (using) tr(R.string.use_the_built_in_model) else tr(R.string.use_this_model),
                        tr(R.string.delete))) { _, i ->
                        if (i == 0) {
                            val selected = if (using) "" else m.name
                            Advanced.setCustom(m.kind, selected)
                            if (m.kind == "moss" && Advanced.on && prefs.getString("model", "") == "moss") {
                                prefs.edit().putInt("steps", Advanced.mossDefaults(selected).steps).apply()
                            }
                            fill()
                        }
                        else ask(m.name, b) { if (using) Advanced.setCustom(m.kind, ""); m.dir.deleteRecursively(); Logs.add("model deleted"); fill() }
                    }.show(); Unit })
            }
            if (custom.isNotEmpty()) secs.add(Sec(k.id, tr(R.string.imported_models) + (if (!Advanced.on) "  ·  " + tr(R.string.used_in_extended_mode) else ""), custom)) }
            // the INT8 copies, a basic feature: their own section in any mode (use, back to the built-in one, delete)
            for (k in ModelKind.entries) { val i8 = Custom.list(models.root).filter { it.i8copy && it.kind == k.id }.map { m ->
                val b = size(m.dir); val using = Advanced.custom(m.kind) == m.name
                Triple("${ModelKind.family(m.kind)}  ·  INT8" + if (using) "  ·  " + tr(R.string.in_use_2) else "", b, {
                    AlertDialog.Builder(this).setTitle("${ModelKind.family(m.kind)}  ·  INT8").setItems(arrayOf(
                        if (using) tr(R.string.use_the_built_in_model) else tr(R.string.use_this_model),
                        tr(R.string.delete))) { _, i ->
                        if (i == 0) { Advanced.setCustom(m.kind, if (using) "" else m.name); fill() }
                        else ask(m.name, b) { if (using) Advanced.setCustom(m.kind, ""); m.dir.deleteRecursively(); Logs.add("model deleted"); fill() }
                    }.show(); Unit })
            }
            if (!Advanced.on && i8.isNotEmpty()) secs.add(Sec(k.id, "INT8", i8)) }
            for (k in ModelKind.entries.filter { it != ModelKind.YUE }) {
                val kind = k.id
                val ls = loras(kind).map { d -> val b = size(d)
                    Triple(d.name + if (loraList(kind).any { it.first == d.name }) "  ·  " + tr(R.string.in_use_2) else "", b,
                        { ask(d.name, b) { setLoraList(kind, loraList(kind).filterNot { it.first == d.name }); dropLoraCopies(kind, d); d.deleteRecursively(); Logs.add("lora deleted"); fill() } }) }
                if (ls.isNotEmpty()) secs.add(Sec(kind, "LoRA", ls))
            }
            // the LoRA-baked weights: beside the bundle's engine and beside each imported model's
            val bakedAt = ModelKind.entries.map { File(models.root, "${it.id}_bundle") to it.id } + Custom.list(models.root).map { it.dir to it.kind }
            for (k in ModelKind.entries) { val baked = bakedAt.filter { it.second == k.id }
                .flatMap { listOf(File(it.first, "engine_lora"), File(it.first, "engine_i8"), File(it.first, "engine_w4a8")) }.filter { it.isDirectory }.map { d -> val b = size(d)
                    Triple((d.parentFile?.name ?: "") + " (" + d.name + ")  ·  " + tr(R.string.lora_merged_into_the_weights_made), b,
                        { ask(d.parentFile?.name ?: "", b) { d.deleteRecursively(); Logs.add("baked lora deleted"); fill() } }) }
            // and the other copies a LoRA set leaves: Krea 2's text and outer parts rewritten with it (krea/*_lora.onnx, the text one
            // several GB), several LoRAs merged into one folder (lora/<model>/.merged), SDXL's runtime blobs (in the cache). Each is
            // made again when it is needed
            fun extra(kind: String): List<Triple<String, Long, () -> Unit>> {
                val fs = ArrayList<Pair<String, List<File>>>()
                if (kind == "krea") File(models.root, "krea").listFiles { f -> f.name.contains("_lora.onnx") || f.name.endsWith("_lora.tag") }?.toList()
                    ?.takeIf { l -> l.any { it.name.contains(".onnx") } }?.let { fs.add("krea  ·  " + tr(R.string.lora_merged_into_the_weights_made) to it) }
                File(models.root, "lora/$kind/.merged").takeIf { it.isDirectory }?.let { fs.add("LoRA ×N  ·  " + tr(R.string.lora_merged_into_the_weights_made) to listOf(it)) }
                if (kind == "sdxl") File(cacheDir, "sdxl_lora").takeIf { it.isDirectory }?.let { fs.add("sdxl  ·  " + tr(R.string.lora_merged_into_the_weights_made) to listOf(it)) }
                // the engine's runtime LoRA blob, the last set only (Klein 9B shares Klein's, so it is listed once)
                if (kind != "klein9") loraBlobDir(kind).takeIf { it.isDirectory }?.let { fs.add("LoRA blob  ·  " + tr(R.string.lora_merged_into_the_weights_made) to listOf(it)) }
                return fs.map { (label, l) -> val b = l.sumOf { size(it) }
                    Triple(label, b, { ask(label, b) { l.forEach { it.deleteRecursively() }; Logs.add("lora copy deleted: $label"); fill() } }) }
            }
            val all = baked + extra(k.id)
            if (all.isNotEmpty()) secs.add(Sec(k.id, tr(R.string.prepared_copies), all)) }
            // the pictures kept in the app: those already in the gallery or a file, and those not saved anywhere yet
            val done = Pictures.saved(this); val (savedPics, newPics) = Pictures.all(this).partition { it.name in done }
            val pics = listOf(savedPics to R.string.pictures_saved_elsewhere, newPics to R.string.pictures_not_saved).filter { it.first.isNotEmpty() }.map { (fs, label) ->
                val b = fs.sumOf { it.length() }
                Triple(tr(label) + "  ·  " + tr(R.string.d_items).format(fs.size), b, { ask(tr(label), b) {
                    Pictures.delete(this, fs); val gone = fs.toSet()
                    synchronized(pending) { pending.removeAll(gone) }; shots.removeAll { it.first in gone }; shotAt = shots.size - 1
                    if (lastFile in gone) { lastFile = null; lastBitmap = null; lastMeta = null; img.setImageBitmap(null) }
                    Logs.add("pictures deleted: ${fs.size}"); buttons(); fill() } })
            }
            if (pics.isNotEmpty()) secs.add(Sec("pics", tr(R.string.pictures_in_the_app), pics))
            // only what the app itself left: the .part of a file the model list names, its own download folder, conversions it marked
            val parts = models.offered().flatMap { p -> models.filesOf(p.id, chip!!) }.map { File(models.root, it.path + ".part") }.filter { it.isFile }.distinct()
            val left = listOfNotNull(File(Custom.root(models.root), ".download").takeIf { it.isDirectory }) + parts + Custom.unfinished(models.root)
            val lb = left.sumOf { size(it) }
            if (lb > 0) secs.add(Sec("left", tr(R.string.unfinished_downloads_and_conversions),
                listOf(Triple(tr(R.string.d_items).format(left.size), lb, { ask(tr(R.string.unfinished_files), lb) { left.forEach { it.deleteRecursively() }; Logs.add("unfinished deleted"); fill() } }))))
            val free = android.os.StatFs(models.root.absolutePath).availableBytes
            runOnUiThread {
                head.text = tr(R.string.free_on_this_phone_s).format(gbs(free)) +
                    if (secs.isEmpty()) "\n" + tr(R.string.nothing_besides_the_model_packs) else ""
                val folded = prefs.getStringSet("store_folded", null)?.toSet() ?: emptySet()
                // the groups in the order the sections came (models first), each a title line with its count and size that folds it
                for (g in secs.map { it.group }.distinct()) {
                    val gs = secs.filter { it.group == g }
                    val n = gs.sumOf { it.rows.size }; val gb = gs.sumOf { s -> s.rows.sumOf { it.second } }
                    val name = ModelKind.of(g)?.family ?: gs.first().title
                    val body = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; visibility = if (g in folded) View.GONE else View.VISIBLE }
                    val title = text("", 14.5f, true).apply { setPadding(px(4), px(14), px(4), px(4))
                        fun look() { text = (if (body.visibility == View.VISIBLE) "\u25BE  " else "\u25B8  ") + "$name  ·  " + tr(R.string.d_items).format(n) + "  ·  " + gbs(gb) }
                        look()
                        setOnClickListener { val open = body.visibility != View.VISIBLE; body.visibility = if (open) View.VISIBLE else View.GONE; look()
                            val f = prefs.getStringSet("store_folded", null)?.toMutableSet() ?: mutableSetOf(); if (open) f.remove(g) else f.add(g)
                            prefs.edit().putStringSet("store_folded", f).apply() } }
                    list.addView(title)
                    for (s in gs) {
                        // a model group names each kind of file in it; a group of one kind (pictures, unfinished) needs no second title
                        if (ModelKind.of(g) != null) body.addView(note(s.title, 12f).apply { setPadding(px(4), px(8), 0, px(2)) })
                        for ((l, b, tap) in s.rows) body.addView(row(l, b, tap), LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply { topMargin = px(6) })
                    }
                    list.addView(body)
                }
            }
        }
    }
    fill()
    // the INT8 copy of a downloaded model: a basic feature (half the size, faster), so here and not in the extended settings
    return card(note(tr(R.string.imported_models_loras_and_other_files)), head, list,
        note(tr(R.string.tap_an_item_to_use_or)),
        button(tr(R.string.int8_copy_of_a_downloaded_model)) { if (!running) pickI8Source() })
}

internal fun MainActivity.settings() {
    var dlg: AlertDialog? = null
    // turning it on for the first time asks first (birth year and a confirmation): the switch stays off until that is done
    lateinit var adult: Toggle
    adult = toggle(tr(R.string.opt_adult), prefs.getBoolean("adult", false)) { want ->
        if (!want || prefs.getBoolean("adult_checked", false)) { prefs.edit().putBoolean("adult", want).apply(); Logs.add("adult setting $want"); releaseBlurred(); want }
        else { adultDialog { adult.set(true); releaseBlurred() }; false }
    }
    // off by default: a picture is looked at first and saved with the Save button
    val auto = toggle(tr(R.string.opt_auto_save), prefs.getBoolean("auto_save", false)) { prefs.edit().putBoolean("auto_save", it).apply(); it }
    // where pictures wait (Pictures): kept in the app, the newest N of them, or temporary (gone when the app next starts)
    lateinit var maxRow: View
    val picKeep = toggle(tr(R.string.opt_keep_pictures), Pictures.kept(this)) { on ->
        if (running) return@toggle !on
        Pictures.setKept(this, on); reloadPictures(); runCatching { img.setImageBitmap(lastBitmap) }; buttons()
        maxRow.visibility = if (on) View.VISIBLE else View.GONE; Logs.add("keep pictures $on"); on }
    // how many: a slider 10..200 with the number beside it, which can be typed. Older pictures are deleted when it goes down, so the
    // count is taken when the slider is let go or the typing is done (Done, leaving the box, closing Settings), not on every step
    fun applyMax(n: Int) { if (running) return; val v = n.coerceIn(Pictures.MIN, Pictures.MAX); if (v == Pictures.max(this)) return
        prefs.edit().putInt("pic_max", v).apply(); Pictures.trim(this); reloadPictures(); runCatching { img.setImageBitmap(lastBitmap) }; buttons(); Logs.add("keep newest $v") }
    lateinit var maxEt: EditText
    val maxSb = SeekBar(this).apply { max = Pictures.MAX - Pictures.MIN; progress = Pictures.max(this@settings).coerceIn(Pictures.MIN, Pictures.MAX) - Pictures.MIN
        progressTintList = android.content.res.ColorStateList.valueOf(ACCENT); thumbTintList = android.content.res.ColorStateList.valueOf(ACCENT)
        setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(b: SeekBar?, v: Int, user: Boolean) { if (user) maxEt.setText("${v + Pictures.MIN}") }
            override fun onStartTrackingTouch(b: SeekBar?) {}
            override fun onStopTrackingTouch(b: SeekBar?) { applyMax((b?.progress ?: 0) + Pictures.MIN) } }) }
    fun commitMax() { val v = maxEt.text.toString().toIntOrNull()?.coerceIn(Pictures.MIN, Pictures.MAX) ?: Pictures.max(this)
        if (maxEt.text.toString() != "$v") maxEt.setText("$v"); maxSb.progress = v - Pictures.MIN; applyMax(v) }
    maxEt = field(EditText(this).apply { setText("${Pictures.max(this@settings).coerceIn(Pictures.MIN, Pictures.MAX)}"); inputType = InputType.TYPE_CLASS_NUMBER; setSingleLine(); gravity = Gravity.CENTER
        imeOptions = android.view.inputmethod.EditorInfo.IME_ACTION_DONE
        setOnEditorActionListener { _, _, _ -> commitMax(); false }; setOnFocusChangeListener { _, f -> if (!f) commitMax() } })
    maxRow = column(note(tr(R.string.keep_newest_pictures), 12f), LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL
        addView(maxSb, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
        addView(maxEt, LinearLayout.LayoutParams(px(84), ViewGroup.LayoutParams.WRAP_CONTENT).apply { marginStart = px(8) }) })
        .apply { visibility = if (Pictures.kept(this@settings)) View.VISIBLE else View.GONE }
    // on by default: a Korean, Japanese, Chinese or Russian prompt goes to the model in English (PLaMo). Off, it goes as written
    // (MOSS, Klein and Z-Image read it through their Qwen encoders); the translate button above the prompt still works
    val autoTr = toggle(tr(R.string.opt_auto_translate), prefs.getBoolean("auto_translate", true)) { prefs.edit().putBoolean("auto_translate", it).apply(); Logs.add("auto translation $it"); it }
    // no battery limit: some phones (Xiaomi's HyperOS among them) stop a background app even with its foreground service, and their
    // per-app "no restrictions" setting is hard to find; this asks the system for it directly. Off: the system's list, to put it back
    val batt = toggle(tr(R.string.opt_battery_free), batteryFree()) { want ->
        if (want) askBatteryFree() else runCatching { startActivity(Intent(android.provider.Settings.ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS)) }
        want
    }
    // the local picture API (LocalApi, ApiService): off by default. Other apps on this phone (SillyTavern) ask for pictures at
    // 127.0.0.1:8081; "the network too" opens it to every device on the same Wi-Fi, so turning that on asks first
    lateinit var lan: Toggle; lateinit var portRow: View
    val apiHint = note("", 12f)
    fun apiText() { apiHint.text = tr(R.string.tavern_hint, LocalApi.portOf(prefs)) }
    apiText()
    // the port: 8081 unless another app (Local Dream) holds it. Taken on Done, leaving the box or closing Settings; the API restarts on it
    lateinit var portEt: EditText
    fun commitPort() { val v = portEt.text.toString().toIntOrNull()?.takeIf { it in 1024..65535 } ?: LocalApi.portOf(prefs)
        if (portEt.text.toString() != "$v") portEt.setText("$v")
        if (v == LocalApi.portOf(prefs)) return
        prefs.edit().putInt("api_port", v).apply(); Logs.add("local API port $v"); apiText(); if (prefs.getBoolean("api_on", false)) ApiService.start(this) }
    portEt = field(EditText(this).apply { setText("${LocalApi.portOf(prefs)}"); inputType = InputType.TYPE_CLASS_NUMBER; setSingleLine(); gravity = Gravity.CENTER
        imeOptions = android.view.inputmethod.EditorInfo.IME_ACTION_DONE
        setOnEditorActionListener { _, _, _ -> commitPort(); false }; setOnFocusChangeListener { _, f -> if (!f) commitPort() } })
    portRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL
        addView(note(tr(R.string.opt_local_api_port), 12f), LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
        addView(portEt, LinearLayout.LayoutParams(px(100), ViewGroup.LayoutParams.WRAP_CONTENT).apply { marginStart = px(8) })
        visibility = if (prefs.getBoolean("api_on", false)) View.VISIBLE else View.GONE }
    lan = toggle(tr(R.string.opt_local_api_lan), prefs.getBoolean("api_lan", false)) { want ->
        fun set(v: Boolean) { prefs.edit().putBoolean("api_lan", v).apply(); Logs.add("local API network $v"); if (prefs.getBoolean("api_on", false)) ApiService.start(this) }
        if (!want) { set(false); false }
        else { AlertDialog.Builder(this).setMessage(tr(R.string.local_api_lan_warn))
                .setPositiveButton(tr(R.string.opt_local_api_lan)) { _, _ -> set(true); lan.set(true) }.setNegativeButton(tr(R.string.cancel), null).show(); false }
    }
    var apiFolded = prefs.getBoolean("tavern_folded", false)
    val apiTitle = text("", 15f, true).apply {
        gravity = Gravity.CENTER_VERTICAL; setPadding(px(14), 0, 0, 0)
        background = ripple(round(FIELD, 14)); isFocusable = true
    }
    val online = note("", 12f)
    val updateServer = object : Runnable {
        override fun run() {
            if (dlg?.isShowing != true) return
            online.text = if (LocalApi.on) tr(R.string.tavern_online, LocalApi.port) else tr(R.string.tavern_offline)
            apiHint.postDelayed(this, 1500)
        }
    }
    val boost = toggle(tr(R.string.tavern_acceleration), prefs.getBoolean("tavern_acceleration", false)) { on ->
        prefs.edit().putBoolean("tavern_acceleration", on).apply(); on
    }.view.apply {
        val states = arrayOf(intArrayOf(android.R.attr.state_checked), intArrayOf())
        thumbTintList = android.content.res.ColorStateList(states, intArrayOf(Color.rgb(255,174,48), Look.switchOff))
        trackTintList = android.content.res.ColorStateList(states, intArrayOf(0x80ffae30.toInt(), Look.trackOff))
    }
    val details = stack(4, 8, arrayOf(online, boost, note(tr(R.string.tavern_acceleration_hint), 12f), portRow, lan.view, apiHint))
    fun updateTavern(on: Boolean) {
        apiHint.removeCallbacks(updateServer)
        apiTitle.text = (if (!on) "" else if (apiFolded) "▸  " else "▾  ") + tr(R.string.tavern_title)
        apiTitle.isEnabled = on
        apiTitle.stateDescription = tr(if (!on) R.string.kxxy_off else if (apiFolded) R.string.kxxy_collapsed else R.string.kxxy_expanded)
        portRow.visibility = View.VISIBLE
        details.visibility = if (on && !apiFolded) View.VISIBLE else View.GONE
        if (on && !apiFolded) apiHint.post(updateServer)
    }
    fun enableTavern(on: Boolean) {
        prefs.edit().putBoolean("api_on", on).apply()
        if (on) ApiService.start(this) else ApiService.stop(this)
        updateTavern(on)
    }
    val api = toggle("", prefs.getBoolean("api_on", false)) { on -> enableTavern(on); on }
    api.view.contentDescription = tr(R.string.tavern_title)
    val stopTavern: () -> Unit = { if (api.view.isChecked) { api.set(false); enableTavern(false) } }
    apiTitle.setOnClickListener {
        apiFolded = !apiFolded; prefs.edit().putBoolean("tavern_folded", apiFolded).apply(); updateTavern(true)
    }
    val apiHeader = LinearLayout(this).apply {
        gravity = Gravity.CENTER_VERTICAL; background = round(FIELD, 14)
        addView(apiTitle, LinearLayout.LayoutParams(0, px(50), 1f)); addView(api.view)
    }
    val tavern = stack(0, 0, arrayOf(apiHeader, details))
    updateTavern(api.view.isChecked)

    // language: the phone's, or one picked here. The screen is rebuilt at once; not while something is running.
    // (no "system" chip: the first screen always picks one, and a phone language the app lacks fell back to English anyway)
    val langs = listOf("en", "ko", "zh", "zh-TW", "ja", "ru", "es", "pt-BR", "de", "fr")
    val (langRow, _) = chips(listOf("English", "한국어", "简体中文", "繁體中文", "日本語", "Русский", "Español", "Português", "Deutsch", "Français"), langs.indexOf(Lang.now()).coerceAtLeast(0), quiet = true, perRow = 4, textSp = 11.5f) { i ->   // "Português" was cut at 14 sp and 12.5 sp, four a row (8 Gen 2)
        if (running || langs[i] == Lang.code) return@chips
        Lang.set(this, langs[i]); Logs.add("language ${langs[i].ifEmpty { "system" }}"); dlg?.dismiss(); route()
    }
    // dark or light: the platform theme changes with it, so the activity is made again (not while something is running)
    val light = toggle(tr(R.string.opt_light), Look.light) { want ->
        if (running) Look.light
        else { Look.set(this, want); Logs.add("light look $want"); dlg?.dismiss(); recreate(); want }
    }
    // the stack spaces its children itself, so the edition without the setting leaves it out of the list rather than out of the view
    // the advanced mode: switching it rebuilds the main screen, so the badge appears or goes at once
    val adv = toggle(tr(R.string.opt_extended), Advanced.on) { want ->
        if (running) Advanced.on
        else {
            val moss = prefs.getString("model", "") == "moss"
            val previous = if (moss) Custom.engineDir(models.root, "moss") else null
            Advanced.on = want
            if (moss) {
                val active = Custom.engineDir(models.root, "moss")
                if (active != previous) {
                    Resident.release()
                    val steps = Advanced.mossDefaults(active?.parentFile?.name.orEmpty()).steps
                    prefs.edit().putInt("steps", steps).apply()
                }
            }
            Logs.add("advanced mode $want"); dlg?.dismiss(); route(); want
        }
    }
    // the diagnosis log in Settings, not in the extended mode: anyone whose pictures come out broken should be able to turn it on
    // its name, and under it in small print what it is for
    val diag = toggle(tr(R.string.opt_diag), Advanced.diagLog) { Advanced.diagLog = it; it }
    diag.view.text = android.text.SpannableStringBuilder(tr(R.string.opt_diag)).apply {
        val at = length; append("\n").append(tr(R.string.opt_diag_hint))
        setSpan(android.text.style.RelativeSizeSpan(0.8f), at, length, android.text.Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
        setSpan(android.text.style.ForegroundColorSpan(MUTED), at, length, android.text.Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
    }
    // the switch and "send the log" together at the foot: they are used one after the other
    // in groups: the look and the mode (extended mode was at the foot, under everything it changes) and the models; how a picture is
    // made; then where pictures go, the kept pictures' count last (it belongs to the switch above it); then the notices and the log
    // the switches together, then the two screens they lead to side by side (a lone Models button among the switches looked lost)
    val box = column(*listOfNotNull(note(tr(R.string.language)), langRow, light.view, adv.view, kxxySettings(tavern, stopTavern),
        autoTr.view, adult.view.takeIf { BuildConfig.ADULT_OPTION }, batt.view,
        auto.view, picKeep.view, maxRow,
        LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL
            listOf(button(tr(R.string.models)) { if (!running) { dlg?.dismiss(); setup() } }, button(tr(R.string.license_and_notices)) { notices() }).forEachIndexed { i, b ->
                b.setPadding(px(8), px(8), px(8), px(8)); b.fitOneLine(15f)
                addView(b, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply { if (i > 0) marginStart = px(10) }) } },
        note(tr(R.string.when_something_is_wrong)), diag.view,
        button(tr(R.string.send_the_log)) { bugReport() },
    ).toTypedArray())
    // the app's version small and grey beside the title, to quote in a report (on the same baseline as "Settings")
    val title = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL
        addView(text(tr(R.string.settings), 20f, true))
        addView(note("${tr(R.string.app_name)} ${BuildConfig.VERSION_NAME}", 12f).apply { setPadding((8 * resources.displayMetrics.density).toInt(), 0, 0, 0) }) }
    dlg = AlertDialog.Builder(this).setView(ScrollView(this).apply { addView(column(title, box).apply { setBackgroundColor(BG) }) }).setPositiveButton("OK", null)
        .setOnDismissListener { apiHint.removeCallbacks(updateServer); if (Pictures.kept(this)) commitMax(); commitPort() }.show()
    // the system's grey strip under the buttons in the app's own colour
    dlg?.window?.setBackgroundDrawable(round(BG, 20))
    dlg?.getButton(AlertDialog.BUTTON_POSITIVE)?.setTextColor(ACCENT)
}

/** Keep custom controls together and update the result row without rebuilding the prompt editor. */
internal fun MainActivity.kxxySettings(tavern: View, stopTavern: () -> Unit): View {
    val options = kxxy()
    val available = chip?.let { models.has("upscale", it) } == true
    val fixed = toggle(tr(R.string.kxxy_fixed), options.fixed && available) { on ->
        prefs.edit().putBoolean(Kxxy.FIXED, on).apply()
        refreshKxxy?.invoke()
        on
    }.view
    val original = toggle(tr(R.string.kxxy_keep), options.keepOriginal) { on ->
        prefs.edit().putBoolean(Kxxy.KEEP_ORIGINAL, on).apply()
        on
    }.view
    fixed.isEnabled = available
    original.isEnabled = available
    val hint = note(tr(if (available) R.string.kxxy_hint else R.string.kxxy_missing), 12f)
    val details = toggle(tr(R.string.kxxy_details), prefs.getBoolean(Kxxy.DETAILS, false)) { on ->
        prefs.edit().putBoolean(Kxxy.DETAILS, on).apply()
        on
    }.view
    val chat = toggle(tr(R.string.chat), prefs.getBoolean(Kxxy.CHAT, false)) { on ->
        prefs.edit().putBoolean(Kxxy.CHAT, on).apply(); if (!on) ChatRuntime.release()
        refreshChatEntry?.invoke()
        on
    }.view
    val optimization = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL; background = round(FIELD, 14)
        setPadding(px(14), px(11), px(14), px(11))
        addView(text(tr(R.string.kxxy_optimization_title), 14f, true))
        addView(note(tr(R.string.kxxy_optimization_hint), 12f))
        val v81Fast = toggle(tr(R.string.kxxy_moss_v81_fast), prefs.getBoolean(Kxxy.MOSS_V81_FAST, true)) { on ->
            prefs.edit().putBoolean(Kxxy.MOSS_V81_FAST, on).apply()
            MossCore.allowV81Fast = on
            if (!on) MossCore.clearCalibrationCache()
            Resident.mossModeChanged()
            on
        }.view
        val v81Vae = toggle(tr(R.string.kxxy_moss_v81_vae), prefs.getBoolean(Kxxy.MOSS_V81_VAE, true)) { on ->
            prefs.edit().putBoolean(Kxxy.MOSS_V81_VAE, on).apply()
            MossCore.allowV81Vae = on
            if (!on) MossCore.vdecDrop()
            on
        }.view
        val v81Cache = toggle(tr(R.string.kxxy_moss_v81_cache), prefs.getBoolean(Kxxy.MOSS_V81_CACHE, true)) { on ->
            prefs.edit().putBoolean(Kxxy.MOSS_V81_CACHE, on).apply()
            MossCore.allowV81Cache = on
            if (!on) MossCore.clearCalibrationCache()
            on
        }.view
        fun syncV81Children(fusionReady: Boolean) {
            v81Fast.isEnabled = fusionReady
            v81Vae.isEnabled = fusionReady
            v81Cache.isEnabled = fusionReady
        }
        val fusion = toggle(tr(R.string.kxxy_moss_v81), prefs.getBoolean(Kxxy.MOSS_V81, false)) { on ->
            prefs.edit().putBoolean(Kxxy.MOSS_V81, on).apply()
            syncV81Children(on)
            if (!on) MossCore.vdecDrop()
            Resident.mossModeChanged()
            on
        }.view
        val core = toggle(tr(R.string.kxxy_moss_core), prefs.getBoolean(Kxxy.MOSS_CORE, false)) { on ->
            prefs.edit().putBoolean(Kxxy.MOSS_CORE, on).apply()
            fusion.isEnabled = on
            syncV81Children(on && fusion.isChecked)
            Resident.mossModeChanged()
            on
        }.view
        val native = toggle(tr(R.string.kxxy_moss_native), prefs.getBoolean(Kxxy.MOSS_NATIVE, false)) { on ->
            prefs.edit().putBoolean(Kxxy.MOSS_NATIVE, on).apply()
            core.isEnabled = on
            fusion.isEnabled = on && core.isChecked
            syncV81Children(fusion.isEnabled && fusion.isChecked)
            Resident.mossModeChanged()
            on
        }.view.apply { isEnabled = prefs.getBoolean(Kxxy.MOSS_FAST, true) }
        addView(toggle(tr(R.string.kxxy_moss_fast), prefs.getBoolean(Kxxy.MOSS_FAST, true)) { on ->
            prefs.edit().putBoolean(Kxxy.MOSS_FAST, on).apply()
            native.isEnabled = on
            core.isEnabled = on && native.isChecked
            fusion.isEnabled = core.isEnabled && core.isChecked
            syncV81Children(fusion.isEnabled && fusion.isChecked)
            Resident.mossModeChanged()
            on
        }.view)
        addView(note(tr(R.string.kxxy_moss_fast_hint), 12f))
        addView(native)
        addView(note(tr(R.string.kxxy_moss_native_hint), 12f))
        core.isEnabled = native.isEnabled && native.isChecked
        addView(core)
        addView(note(tr(R.string.kxxy_moss_core_hint), 12f))
        fusion.isEnabled = core.isEnabled && core.isChecked
        addView(fusion)
        addView(note(tr(R.string.kxxy_moss_v81_hint), 12f))
        syncV81Children(fusion.isEnabled && fusion.isChecked)
        addView(v81Fast)
        addView(note(tr(R.string.kxxy_moss_v81_fast_hint), 12f))
        addView(v81Vae)
        addView(note(tr(R.string.kxxy_moss_v81_vae_hint), 12f))
        addView(v81Cache)
        addView(note(tr(R.string.kxxy_moss_v81_cache_hint), 12f))
        addView(note(tr(R.string.kxxy_moss_v81_auto_hint), 12f))
        addView(toggle(tr(R.string.kxxy_moss_eco_power), prefs.getBoolean(Kxxy.MOSS_ECO_POWER, false)) { on ->
            prefs.edit().putBoolean(Kxxy.MOSS_ECO_POWER, on).apply()
            MossCore.setEcoPower(on)
            MossQte.setEcoPower(on)
            on
        }.view)
        addView(note(tr(R.string.kxxy_moss_eco_power_hint), 12f))
        addView(toggle(tr(R.string.kxxy_moss_auto_bake), prefs.getBoolean(Kxxy.MOSS_AUTO_BAKE, false)) { on ->
            prefs.edit().putBoolean(Kxxy.MOSS_AUTO_BAKE, on).apply()
            Resident.mossModeChanged()
            on
        }.view)
        addView(note(tr(R.string.kxxy_moss_auto_bake_hint), 12f))
        lateinit var int8Switch: Toggle
        lateinit var w4a8Switch: Toggle
        int8Switch = toggle(tr(R.string.kxxy_moss_int8), prefs.getBoolean(Kxxy.MOSS_INT8, false)) { on ->
            prefs.edit().putBoolean(Kxxy.MOSS_INT8, on).apply()
            if (on && prefs.getBoolean(Kxxy.MOSS_W4A8, false)) {
                prefs.edit().putBoolean(Kxxy.MOSS_W4A8, false).apply()
                w4a8Switch.set(false)
            }
            Resident.mossModeChanged()
            on
        }
        w4a8Switch = toggle(tr(R.string.kxxy_moss_w4a8), prefs.getBoolean(Kxxy.MOSS_W4A8, false)) { on ->
            prefs.edit().putBoolean(Kxxy.MOSS_W4A8, on).apply()
            if (on && prefs.getBoolean(Kxxy.MOSS_INT8, false)) {
                prefs.edit().putBoolean(Kxxy.MOSS_INT8, false).apply()
                int8Switch.set(false)
            }
            Resident.mossModeChanged()
            on
        }
        addView(int8Switch.view)
        addView(note(tr(R.string.kxxy_moss_int8_hint), 12f))
        addView(w4a8Switch.view)
        addView(note(tr(R.string.kxxy_moss_w4a8_hint), 12f))
        addView(toggle(tr(R.string.kxxy_moss_full_res), prefs.getBoolean(Kxxy.MOSS_FULL_RES, true)) { on ->
            prefs.edit().putBoolean(Kxxy.MOSS_FULL_RES, on).apply()
            Resident.mossModeChanged()
            on
        }.view)
        addView(note(tr(R.string.kxxy_moss_full_res_hint), 12f))
        addView(toggle(tr(R.string.kxxy_moss_teacache), prefs.getBoolean(Kxxy.MOSS_TEACACHE, false)) { on ->
            prefs.edit().putBoolean(Kxxy.MOSS_TEACACHE, on).apply()
            on
        }.view)
        addView(note(tr(R.string.kxxy_moss_teacache_hint), 12f))
        addView(toggle(tr(R.string.kxxy_moss_coarse_step), prefs.getBoolean(Kxxy.MOSS_COARSE_STEP, false)) { on ->
            prefs.edit().putBoolean(Kxxy.MOSS_COARSE_STEP, on).apply()
            on
        }.view)
        addView(note(tr(R.string.kxxy_moss_coarse_step_hint), 12f))
        val qtePrefix = toggle(tr(R.string.kxxy_moss_qte_prefix), prefs.getBoolean(Kxxy.MOSS_QTE_PREFIX, true)) { on ->
            prefs.edit().putBoolean(Kxxy.MOSS_QTE_PREFIX, on).apply()
            on
        }.view.apply { isEnabled = prefs.getBoolean(Kxxy.MOSS_QTE, true) }
        val qteBatch = toggle(tr(R.string.kxxy_moss_qte_batch), prefs.getBoolean(Kxxy.MOSS_QTE_BATCH, true)) { on ->
            prefs.edit().putBoolean(Kxxy.MOSS_QTE_BATCH, on).apply()
            on
        }.view.apply { isEnabled = prefs.getBoolean(Kxxy.MOSS_QTE, true) }
        val qteRefineCache = toggle(tr(R.string.kxxy_moss_qte_refine_cache), prefs.getBoolean(Kxxy.MOSS_QTE_REFINE_CACHE, true)) { on ->
            prefs.edit().putBoolean(Kxxy.MOSS_QTE_REFINE_CACHE, on).apply()
            if (!on) Resident.submit { MossQte.trimResident() }
            on
        }.view
        val qteRefine = toggle(tr(R.string.kxxy_moss_qte_refine), prefs.getBoolean(Kxxy.MOSS_QTE_REFINE, true)) { on ->
            prefs.edit().putBoolean(Kxxy.MOSS_QTE_REFINE, on).apply()
            qteRefineCache.isEnabled = on
            on
        }.view.apply { isEnabled = prefs.getBoolean(Kxxy.MOSS_QTE, true) }
        val qteW5 = toggle(tr(R.string.kxxy_moss_qte_w5a8), prefs.getBoolean(Kxxy.MOSS_QTE_W5A8, false)) { on ->
            prefs.edit().putBoolean(Kxxy.MOSS_QTE_W5A8, on).apply()
            Resident.releaseQte()
            on
        }.view.apply { isEnabled = prefs.getBoolean(Kxxy.MOSS_QTE, true) }
        qteRefineCache.isEnabled = qteRefine.isEnabled && qteRefine.isChecked
        addView(toggle(tr(R.string.kxxy_moss_qte), prefs.getBoolean(Kxxy.MOSS_QTE, true)) { on ->
            prefs.edit().putBoolean(Kxxy.MOSS_QTE, on).apply()
            qtePrefix.isEnabled = on
            qteBatch.isEnabled = on
            qteRefine.isEnabled = on
            qteW5.isEnabled = on
            qteRefineCache.isEnabled = on && qteRefine.isChecked
            if (!on) Resident.releaseQte()
            on
        }.view)
        addView(note(tr(R.string.kxxy_moss_qte_hint), 12f))
        addView(toggle(tr(R.string.kxxy_moss_qte_q4), prefs.getBoolean(Kxxy.MOSS_QTE_Q4, false)) { on ->
            prefs.edit().putBoolean(Kxxy.MOSS_QTE_Q4, on).apply()
            Resident.releaseQte()
            on
        }.view)
        addView(note(tr(R.string.kxxy_moss_qte_q4_hint), 12f))
        addView(qteW5)
        addView(note(tr(R.string.kxxy_moss_qte_w5a8_hint), 12f))
        addView(qtePrefix)
        addView(note(tr(R.string.kxxy_moss_qte_prefix_hint), 12f))
        addView(qteBatch)
        addView(note(tr(R.string.kxxy_moss_qte_batch_hint), 12f))
        addView(qteRefine)
        addView(note(tr(R.string.kxxy_moss_qte_refine_hint), 12f))
        addView(qteRefineCache)
        addView(note(tr(R.string.kxxy_moss_qte_refine_cache_hint), 12f))
        addView(toggle(tr(R.string.kxxy_moss_pipeline), prefs.getBoolean(Kxxy.MOSS_PIPELINE, true)) { on ->
            prefs.edit().putBoolean(Kxxy.MOSS_PIPELINE, on).apply()
            on
        }.view)
        addView(note(tr(R.string.kxxy_moss_pipeline_hint), 12f))
        addView(toggle(tr(R.string.kxxy_moss_partial_unmap), prefs.getBoolean(Kxxy.MOSS_PARTIAL_UNMAP, true)) { on ->
            prefs.edit().putBoolean(Kxxy.MOSS_PARTIAL_UNMAP, on).apply()
            on
        }.view)
        addView(note(tr(R.string.kxxy_moss_partial_unmap_hint), 12f))
        addView(toggle(tr(R.string.kxxy_moss_preencode), prefs.getBoolean(Kxxy.MOSS_PREENCODE, false)) { on ->
            prefs.edit().putBoolean(Kxxy.MOSS_PREENCODE, on).apply()
            if (!on) MossPrewarm.cancel()
            on
        }.view)
        addView(note(tr(R.string.kxxy_moss_preencode_hint), 12f))
        addView(toggle(tr(R.string.kxxy_moss_turbo_ui), prefs.getBoolean(Kxxy.MOSS_TURBO_UI, false)) { on ->
            prefs.edit().putBoolean(Kxxy.MOSS_TURBO_UI, on).apply()
            on
        }.view)
        addView(note(tr(R.string.kxxy_moss_turbo_ui_hint), 12f))
        addView(note(tr(R.string.kxxy_moss_builtin_note), 12f))
    }
    val panel = card(fixed, original, hint, details, note(tr(R.string.kxxy_details_hint), 12f), residentSettings(), optimization,
        chat, note(tr(R.string.chat_hint), 12f), tavern)
    val title = text("", 15f, true).apply {
        gravity = Gravity.CENTER_VERTICAL; setPadding(px(16), 0, px(6), 0)
        background = ripple(round(FIELD, 14)); isFocusable = true
    }
    var folded = prefs.getBoolean(Kxxy.FOLDED, false)
    fun render(enabled: Boolean) {
        panel.visibility = if (enabled && !folded) View.VISIBLE else View.GONE
        title.text = (if (!enabled) "" else if (folded) "▸  " else "▾  ") + tr(R.string.kxxy_title)
        title.isEnabled = enabled
        title.stateDescription = tr(if (!enabled) R.string.kxxy_off else if (folded) R.string.kxxy_collapsed else R.string.kxxy_expanded)
    }
    title.setOnClickListener {
        folded = !folded; prefs.edit().putBoolean(Kxxy.FOLDED, folded).apply(); render(true)
    }
    val master = toggle("", options.enabled) { on ->
        prefs.edit().putBoolean(Kxxy.ENABLED, on).apply()
        if (!on) { Resident.release(); ChatRuntime.release(); stopTavern() }
        render(on); refreshKxxy?.invoke(); refreshChatEntry?.invoke()
        on
    }.view.apply { contentDescription = tr(R.string.kxxy_title) }
    val header = LinearLayout(this).apply {
        gravity = Gravity.CENTER_VERTICAL; background = round(FIELD, 14)
        addView(title, LinearLayout.LayoutParams(0, px(50), 1f)); addView(master)
    }
    render(options.enabled)
    return stack(0, 0, arrayOf(header, panel))
}

/**
 * Presets (kept in the app's preferences as JSON, "presets"): everything on screen in one -- the model, steps, ratio, count, the
 * model's LoRAs and strengths, the prompt and the negative, and in extended mode the fine-tune and the sampler settings. A tap
 * applies one (what it has: the older settings-only and prompt-only presets are kept and apply their part), a long press
 * deletes it, the last line saves what is on screen under a name.
 */
internal fun MainActivity.presets(promptEt: EditText) {
    val key = "presets"
    // the two earlier lists, merged in once
    if (!prefs.contains(key)) {
        val merged = org.json.JSONArray()
        for (k in listOf("presets_settings", "presets_prompt")) runCatching { org.json.JSONArray(prefs.getString(k, "[]")) }.getOrNull()?.let { a -> for (i in 0 until a.length()) merged.put(a.get(i)) }
        prefs.edit().putString(key, merged.toString()).apply()
    }
    val arr = runCatching { org.json.JSONArray(prefs.getString(key, "[]")) }.getOrDefault(org.json.JSONArray())
    val names = (0 until arr.length()).map { arr.getJSONObject(it).optString("name") }
    var dlg: AlertDialog? = null
    val box = column()
    fun LinearLayout.put(v: View) = addView(v, LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply { topMargin = px(8) })
    names.forEachIndexed { i, n -> box.put(button(n) {
        val o = arr.getJSONObject(i); dlg?.dismiss()
        val e = prefs.edit()
        val pkey = promptKey(o.optString("model", prefs.getString("model", "") ?: ""))
        if (o.has("prompt")) e.putString(pkey, o.optString("prompt")) else e.putString(pkey, promptEt.text.toString())
        if (o.has("negative") && Advanced.on) Advanced.negative = o.optString("negative")
        if (o.has("model")) {
            val m = o.optString("model")
            // the size sliders' saved size would win over the preset's ratio (curSize): cleared, so the ratio's own size is taken
            e.putString("model", m).putInt("steps", o.optInt("steps", 8)).putString("ratio_name", o.optString("ratio", "2:3")).putInt("count", o.optInt("count", 1))
                .remove("size_w").remove("size_h").remove("lock_r")
            o.optJSONArray("loras")?.let { arr2 -> setLoraList(m, (0 until arr2.length()).map { i2 -> arr2.getJSONObject(i2).let { j2 -> j2.getString("name") to j2.optInt("pct", 100) } }) }
                ?: o.optString("lora").takeIf { it.isNotEmpty() }?.let { setLoraList(m, listOf(it to o.optInt("lora_pct", 100))) }
            if (Advanced.on && o.has("finetune")) Advanced.setCustom(m, o.optString("finetune"))
            if (Advanced.on && m == "anima") o.optJSONObject("sampling")?.let { t ->
                Advanced.sampler = t.optString("sampler", Advanced.sampler); Advanced.scheduler = t.optString("scheduler", Advanced.scheduler)
                Advanced.cfg = t.optDouble("cfg", Advanced.cfg.toDouble()).toFloat(); Advanced.shift = t.optDouble("shift", Advanced.shift.toDouble()).toFloat() }
        }
        e.apply(); Logs.add("preset applied"); route()
    }.apply { setOnLongClickListener {
        AlertDialog.Builder(this@presets).setTitle(tr(R.string.delete_from_this_phone, n)).setPositiveButton(tr(R.string.delete)) { _, _ ->
            arr.remove(i); prefs.edit().putString(key, arr.toString()).apply(); dlg?.dismiss(); presets(promptEt) }.setNegativeButton(tr(R.string.cancel), null).show(); true } }) }
    if (names.isEmpty()) box.put(note(tr(R.string.none_saved_yet)))
    box.put(button(tr(R.string.read_from_a_picture)) { dlg?.dismiss(); pickPictureSettings() })
    box.put(primary(tr(R.string.save_the_current_one)) {
        val nameEt = field(EditText(this).apply { hint = tr(R.string.name); setSingleLine() })
        AlertDialog.Builder(this).setView(column(nameEt)).setPositiveButton("OK") { _, _ ->
            val n = nameEt.text.toString().trim().ifEmpty { "${names.size + 1}" }
            val m = prefs.getString("model", "anima")!!
            val o = org.json.JSONObject().put("name", n)
            o.put("prompt", promptEt.text.toString()).put("negative", if (Advanced.on) Advanced.negative else "")
            o.put("model", m).put("steps", prefs.getInt("steps", 8)).put("ratio", prefs.getString("ratio_name", "2:3")).put("count", prefs.getInt("count", 1))
            o.put("loras", org.json.JSONArray().also { arr2 -> loraList(m).forEach { (n2, p2) -> arr2.put(org.json.JSONObject().put("name", n2).put("pct", p2)) } })
            if (Advanced.on) o.put("finetune", Advanced.custom(m))
            if (Advanced.on && m == "anima") o.put("sampling", org.json.JSONObject()
                .put("sampler", Advanced.sampler).put("scheduler", Advanced.scheduler).put("cfg", Advanced.cfg.toDouble()).put("shift", Advanced.shift.toDouble()))
            arr.put(o); prefs.edit().putString(key, arr.toString()).apply(); Logs.add("preset saved"); dlg?.dismiss(); presets(promptEt)
        }.setNegativeButton(tr(R.string.cancel), null).show()
    })
    dlg = AlertDialog.Builder(this).setTitle(tr(R.string.presets)).setView(ScrollView(this).apply { addView(box) }).show()
    dlg.window?.setBackgroundDrawable(round(CARD, 20))
}

/** the system's file picker for a Kroma PNG; its settings come back through onActivityResult (PICK_META) */
internal fun MainActivity.pickPictureSettings() =
    startActivityForResult(Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType("image/png"), MainActivity.PICK_META)

/** Extended mode: the negative prompt under the prompt (used when CFG is above 1, which the extended settings set). */
internal fun MainActivity.negativeBox() = field(EditText(this).apply { negEt = this
    hint = tr(R.string.negative_prompt_used_when_cfg_1)
    setText(Advanced.negative); minLines = 2
    addTextChangedListener(object : android.text.TextWatcher {
        override fun afterTextChanged(e: android.text.Editable?) { Advanced.negative = e?.toString() ?: "" }
        override fun beforeTextChanged(a: CharSequence?, b: Int, c: Int, d: Int) {}
        override fun onTextChanged(a: CharSequence?, b: Int, c: Int, d: Int) {} }) })

/** The extended settings as a column; [rebuild] redraws whatever holds it (after a reset). */
internal fun MainActivity.extendedPanel(rebuild: () -> Unit): LinearLayout {
    Advanced.kind = Advanced.kindOf(loraModel)
    val samplers = Advanced.samplers()
    // as lists that open from one row each: chips filled the screen once there were more than a few
    val samplerRow = dropdown(tr(R.string.adv_sampler), samplers.map { samplerLabel(it) }, samplers.indexOf(Advanced.sampler), samplers.map { Advanced.samplerHint(it) }) { Advanced.sampler = samplers[it] }.first
    val scheds = Advanced.schedulers()
    val schedRow = dropdown(tr(R.string.adv_scheduler), scheds.map { Advanced.schedLabel(it) }, scheds.indexOf(Advanced.scheduler)) { Advanced.scheduler = scheds[it] }.first
    // a slider with a label that shows its value: v = from + step * position
    fun slider(label: (Float) -> String, from: Float, step: Float, count: Int, now: Float, save: (Float) -> Unit): Pair<TextView, SeekBar> {
        val tv = note(label(now))
        val sb = SeekBar(this).apply { max = count; progress = ((now - from) / step).roundToInt().coerceIn(0, count)
            progressTintList = android.content.res.ColorStateList.valueOf(ACCENT); thumbTintList = android.content.res.ColorStateList.valueOf(ACCENT)
            setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(b: SeekBar?, v: Int, u: Boolean) { val f = from + step * v; tv.text = label(f); save(f) }
                override fun onStartTrackingTouch(b: SeekBar?) {}
                override fun onStopTrackingTouch(b: SeekBar?) {} }) }
        return tv to sb
    }
    val (shiftTv, shiftSb) = slider({ tr(R.string.adv_shift, "%.1f".format(it)) }, 1f, 0.5f, 18, Advanced.shift) { Advanced.shift = it }
    val (cfgTv, cfgSb) = slider({ tr(R.string.adv_cfg, "%.1f".format(it)) }, 1f, 0.5f, 18, Advanced.cfg) { Advanced.cfg = it }
    // side by side, each under its own value
    fun half(tv: TextView, sb: SeekBar) = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; tv.setPadding(px(14), 0, 0, px(6)); addView(tv); addView(sb) }
    val heatBtn = toggle(tr(R.string.opt_temps), Advanced.showHeat) { Advanced.showHeat = it; if (!running) route(); it }.view
    val stopBtn = toggle(tr(R.string.opt_stop_block), Advanced.stopBlock) { Advanced.stopBlock = it; it }.view
    val graphBtn = toggle(tr(R.string.opt_node_graph), Advanced.nodeGraph) { want -> if (running) Advanced.nodeGraph else { Advanced.nodeGraph = want; route(); want } }.view.apply { if (!NODE_GRAPH) visibility = View.GONE }
    // YuE2 makes songs and Z-Image Turbo pictures with their own fixed sampling: nothing here applies to them
    if (loraModel == "yue" || loraModel == "zimage")
        return column(note(tr(R.string.this_model_samples_in_its_own)),
            graphBtn, heatBtn, stopBtn)
    val ownLoop = loraModel == "klein" || loraModel == "klein9" || loraModel == "sdxl"
    return column(*listOfNotNull(note(tr(R.string.adv_help)),
        when (loraModel) {
            "moss" -> note(tr(R.string.these_apply_to_moss_image_turbo))
            "krea" -> note(tr(R.string.these_apply_to_krea_2_the))
            "klein", "klein9", "zimage", "sdxl" -> null          // no per-model line: the Anima wording would be wrong for them
            else -> note(tr(R.string.these_apply_to_anima_a_turbo))
        },
        // Klein and SDXL run their own sampling loops: only CFG and the negative apply to them
        *(if (ownLoop) arrayOf<View>(half(cfgTv, cfgSb)) else arrayOf(samplerRow, schedRow, row(half(shiftTv, shiftSb), half(cfgTv, cfgSb)))),
        // the turbo line is Anima's own: under another model it read as if that model were made for 1 too
        note(tr(R.string.adv_cfg_help) + if (loraModel == "anima") " " + tr(R.string.adv_cfg_anima) else ""), graphBtn, heatBtn, stopBtn,
        button(tr(R.string.adv_reset)) {
            Advanced.resetSampling()
            rebuild()
        }).toTypedArray())
}

/**
 * Extended mode: a handle at the foot of the main screen -- a tab with a chevron on a hairline -- that opens and closes the
 * extended settings in place (the state is kept).
 */
internal fun MainActivity.extendedDrawer(): View {
    val holder = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }        // no padding of its own: the handle sits right under the buttons
    fun fill() {
        holder.removeAllViews()
        val open = prefs.getBoolean("ext_open", false)
        extRefill = { fill() }
        val handle = object : View(this) {
            val line = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply { color = MUTED; strokeWidth = px(1).toFloat(); style = android.graphics.Paint.Style.STROKE }
            val tab = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply { color = CARD }
            val chev = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply { color = ACCENT; strokeWidth = px(2).toFloat(); style = android.graphics.Paint.Style.STROKE
                strokeCap = android.graphics.Paint.Cap.ROUND; strokeJoin = android.graphics.Paint.Join.ROUND }
            override fun onDraw(c: android.graphics.Canvas) {
                val w = width.toFloat(); val h = height.toFloat(); val cx = w / 2; val base = h - px(1); val top = px(2).toFloat()
                val half = px(46).toFloat(); val slope = px(14).toFloat()
                val path = android.graphics.Path().apply { moveTo(cx - half - slope, base); lineTo(cx - half, top); lineTo(cx + half, top); lineTo(cx + half + slope, base); close() }
                c.drawPath(path, tab)
                c.drawLine(0f, base, cx - half - slope, base, line); c.drawLine(cx + half + slope, base, w, base, line)
                c.drawLine(cx - half - slope, base, cx - half, top, line); c.drawLine(cx - half, top, cx + half, top, line); c.drawLine(cx + half, top, cx + half + slope, base, line)
                val my = (top + base) / 2; val dx = px(9).toFloat(); val dy = px(4).toFloat() * (if (open) 1 else -1)
                c.drawLine(cx - dx, my - dy, cx, my + dy, chev); c.drawLine(cx, my + dy, cx + dx, my - dy, chev)
            }
        }.apply { contentDescription = tr(R.string.advanced_settings); isClickable = true
            setOnClickListener { prefs.edit().putBoolean("ext_open", !open).apply(); fill()
                if (!open) holder.post { generateSequence(holder.parent) { (it as? View)?.parent }.filterIsInstance<ScrollView>().firstOrNull()?.smoothScrollBy(0, px(360)) } } }
        holder.addView(handle, LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, px(26)))
        if (open) holder.addView(extendedPanel { fill() }.apply { setPadding(0, px(14), 0, 0) })
    }
    fill()
    return holder
}

/** Birth year + "I am an adult" + one confirmation, before flagged pictures are shown and saved. */
internal fun MainActivity.adultDialog(done: () -> Unit) {
    val adultAge = if (java.util.Locale.getDefault().country == "KR") 19 else 18
    val yearEt = EditText(this).apply { hint = tr(R.string.year_of_birth); inputType = InputType.TYPE_CLASS_NUMBER; setSingleLine() }
    val chk = check(tr(R.string.i_am_an_adult))
    val msg = text("", 13f)
    val d = AlertDialog.Builder(this).setTitle(tr(R.string.show_adult_content))
        .setView(column(field(yearEt), chk, msg)).setPositiveButton(tr(R.string.next), null).setNegativeButton(tr(R.string.cancel), null).create()
    d.setOnShowListener {
        d.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener {
            val y = yearEt.text.toString().toIntOrNull()
            val now = java.util.Calendar.getInstance().get(java.util.Calendar.YEAR)
            when {
                y == null || y < 1900 || y > now -> msg.text = tr(R.string.enter_your_year_of_birth)
                now - y < adultAge -> msg.text = tr(R.string.this_is_available_to_adults)
                !chk.isChecked -> msg.text = tr(R.string.tick_i_am_an_adult)
                else -> { d.dismiss()
                    AlertDialog.Builder(this).setTitle(tr(R.string.confirm))
                        .setMessage(tr(R.string.pictures_the_classifier_rates_as))
                        .setPositiveButton(tr(R.string.turn_on)) { _, _ -> prefs.edit().putBoolean("adult", true).putBoolean("adult_checked", true).apply(); Logs.add("adult setting true"); done() }
                        .setNegativeButton(tr(R.string.cancel), null).show() }
            }
        }
    }
    d.show()
}

internal fun MainActivity.bugReport() {
    val f = Logs.report(this, models.root)
    val uri = FileProvider.getUriForFile(this, "$packageName.share", f)
    startActivity(Intent.createChooser(Intent(Intent.ACTION_SEND).setType("text/plain").putExtra(Intent.EXTRA_STREAM, uri)
        .putExtra(Intent.EXTRA_SUBJECT, "${tr(R.string.app_name)} log").addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION), tr(R.string.send_the_log)))
}

/** a sampler's name on screen */
internal fun samplerLabel(n: String) = when (n) {
    "turbo8" -> tr(R.string.turbo_8_steps)
    "turbo4" -> tr(R.string.turbo_4_steps)
    "er_sde" -> "ER-SDE"; "euler" -> "Euler"; "euler_ancestral" -> "Euler a"; "dpmpp_2m" -> "DPM++ 2M"
    "dpmpp_2m_sde" -> "DPM++ 2M SDE"; "res_multistep" -> "Res multistep"; "uni_pc" -> "UniPC"; else -> n
}

/**
 * A Kroma picture's settings (PngMeta's JSON) back on the screen: the model, the prompt (as written, before a translation), the
 * negative, the seed, the steps, the size, the LoRAs and the sampling. A picture saved before model_id was written
 * is matched by its model's name.
 */
internal fun MainActivity.applyPictureMeta(text: String) {
    val o = runCatching { org.json.JSONObject(text) }.getOrNull() ?: return
    val name = o.optString("model")
    val m = o.optString("model_id").ifEmpty { when {
        name.startsWith("Anima") -> "anima"; name.startsWith("Krea") -> "krea"; name.contains("Klein 9B") -> "klein9"; name.contains("Klein") -> "klein"
        name.startsWith("SDXL") -> "sdxl"; name.startsWith("MOSS") -> "moss"; else -> "" } }
    val e = prefs.edit(); val got = ArrayList<String>()
    if (m.isNotEmpty()) { e.putString("model", m); got.add(m) }
    // a fixed prompt in the picture: back into that model's box, and out of the prompt (it would go in twice otherwise)
    val fx = o.optString("fixed_prompt")
    if (fx.isNotEmpty() && m.isNotEmpty()) { e.putString("fixed_prompt_$m", fx); got.add("fixed prompt") }
    (o.optString("prompt_original").ifEmpty { o.optString("prompt") }).let { p -> if (fx.isNotEmpty() && p.startsWith(fx)) p.removePrefix(fx).removePrefix(",").trim() else p }
        .takeIf { it.isNotEmpty() }?.let { e.putString("prompt", it); got.add("prompt") }
    if (o.has("steps")) { e.putInt("steps", o.optInt("steps")); got.add("steps") }
    if (o.has("width") && o.has("height")) { e.putInt("size_w", o.optInt("width")).putInt("size_h", o.optInt("height")).remove("lock_r"); got.add("${o.optInt("width")}x${o.optInt("height")}") }
    e.apply()
    if (m.isNotEmpty()) o.optJSONArray("loras")?.let { a -> setLoraList(m, (0 until a.length()).map { i -> a.getJSONObject(i).let { j -> j.getString("name") to j.optInt("pct", 100) } }); got.add("LoRA") }
        ?: o.optString("lora").takeIf { it.isNotEmpty() && m.isNotEmpty() }?.let { setLoraList(m, listOf(it to (o.optDouble("lora_strength", 100.0)).toInt())); got.add("LoRA") }
    // the sampling where the extended settings are on (they are what it is read from there)
    if (Advanced.on && m in setOf("klein", "klein9", "moss") && o.optString("finetune").let { f -> f.isNotEmpty() && Custom.list(models.root, m).any { it.name == f } }) Advanced.setCustom(m, o.optString("finetune"))
    if (Advanced.on && m in setOf("anima", "krea", "moss", "klein", "klein9", "sdxl")) { val was = Advanced.kind; Advanced.kind = m
        try { pictureSampler(o).takeIf { it.isNotEmpty() }?.let { Advanced.sampler = it }; o.optString("scheduler").takeIf { it.isNotEmpty() }?.let { Advanced.scheduler = it }
              if (o.has("cfg")) Advanced.cfg = o.optDouble("cfg").toFloat(); if (o.has("shift")) Advanced.shift = o.optDouble("shift").toFloat()
              if (o.has("negative")) Advanced.negative = o.optString("negative") } finally { Advanced.kind = was } }
    if (o.has("seed")) { pendingSeed = o.optLong("seed"); got.add("seed ${o.optLong("seed")}") }
    Logs.add("picture settings read: " + got.joinToString())
    route()
    status(tr(R.string.settings_read_from_the_picture_s).format(got.joinToString(", ")))
}

/** the system lets this app run in the background without its battery limit */
internal fun MainActivity.batteryFree(): Boolean = getSystemService(android.os.PowerManager::class.java).isIgnoringBatteryOptimizations(packageName)
/** the system's own "allow without battery limit?" question; where a phone has no such screen, the app's settings page */
internal fun MainActivity.askBatteryFree() {
    Logs.add("asked for no battery limit")
    runCatching { startActivity(Intent(android.provider.Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS, android.net.Uri.parse("package:$packageName"))) }
        .onFailure { runCatching { startActivity(Intent(android.provider.Settings.ACTION_APPLICATION_DETAILS_SETTINGS, android.net.Uri.parse("package:$packageName"))) } }
}
/** before a long job (several pictures, a download): once, when the limit is still on, why it matters and the question */
internal fun MainActivity.offerBatteryFree() {
    if (batteryFree() || prefs.getBoolean("battery_offered", false)) return
    prefs.edit().putBoolean("battery_offered", true).apply()
    runOnUiThread { AlertDialog.Builder(this).setMessage(tr(R.string.battery_free_ask))
        .setPositiveButton(android.R.string.ok) { _, _ -> askBatteryFree() }.setNegativeButton(tr(R.string.cancel), null).show() }
}
