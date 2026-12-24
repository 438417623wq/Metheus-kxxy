package dev.kroma.open

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Intent
import android.graphics.Color
import android.net.Uri
import android.text.InputType
import android.text.method.LinkMovementMethod
import android.view.Gravity
import android.view.KeyEvent
import android.view.View
import android.view.WindowManager
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import androidx.core.graphics.drawable.RoundedBitmapDrawableFactory
import androidx.core.view.OneShotPreDrawListener
import android.text.TextWatcher
import android.text.Editable
import android.os.SystemClock
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.UUID
import java.util.concurrent.TimeUnit
import kotlin.concurrent.thread
import kotlin.math.roundToInt
import android.widget.LinearLayout.LayoutParams as LP

internal class ChatScreen(host: MainActivity) : ChatGlass(host) {
    companion object {
        const val PICK = 8140
        const val PICK_AVATAR = 8141
        private const val ROOM = "chat_room"
        private const val MODEL = "chat_model"
    }
    var avatarCallback: ((Uri) -> Unit)? = null

    private val prefs = host.prefs
    private val history = ChatHistory(host)
    private val window = dialog()
    private val root = FrameLayout(host)
    private var bodySp = prefs.getInt("chat_body_sp",14).coerceIn(13,18)
    private val composer = editor("发消息…", 4).apply {
        textSize = bodySp.toFloat(); includeFontPadding = false; minHeight = dp(42); padded(this,6,5)
    }
    private val threadView = col()
    private val scroller = ScrollView(host).apply { isFillViewport = true; addView(threadView) }
    private val line = row()
    private val status = label("", 12, muted).apply { padded(this, 8, 3); visibility = View.GONE; maxLines = 2 }
    private val footer = col()
    private val messageBar = row().apply { visibility = View.GONE }
    private var selection: Selection<Long>? = null
    private var deleteDialog: android.app.Dialog? = null
    private var deleting = false
    private val refBar = row()
    private val avatarBox = FrameLayout(host)
    private lateinit var topName: TextView
    private lateinit var topSub: TextView
    private var room: Room = loadRoom()
    private var model: ChatModel? = ChatFiles.list(host).firstOrNull { it.id == prefs.getString(MODEL, null) }
    private var conn: Connection? = null
    private var role: Role = Role(id = ChatHistory.BUILTIN_ROLE, builtin = true)
    private var persona: Persona? = null
    private var scene: Scene? = null
    private var messages = emptyList<ChatMessage>()
    private var pageIndex = 0
    private var operation: ChatRun? = null
    private var settingsUi: ChatSettingsUi? = null
    private var imageTask: LocalApi.Task? = null
    private var cloudCall: ChatCall? = null
    private var cloudImageCall: ChatCall? = null
    private var cloudImageRunning = false
    private var closed = false
    private var stopping = false
    private var warming: Boolean? = null
    private var polishing = false
    private var ratio = prefs.getInt("chat_ratio", 0).coerceIn(0, host.RATIOS.size)
    private var refImage: File? = null
    private var dockOverlay: View? = null
    private var progressCard: View? = null
    private var progressText: TextView? = null
    private var avatarShown = "\u0000"
    private var lastStreamPaint = 0L
    private var streamRaw: StringBuilder? = null
    private var streamThinkRaw: StringBuilder? = null
    private var streamText: TextView? = null
    private var streamThink: TextView? = null
    private var streamFold: TextView? = null

    private var markers = ChatMarkers.read(prefs.getString(ChatMarkers.KEY,null))
    private val marked get() = room.drawMode == ChatDrawRules.PROMPT
    private val ratios = listOf("自适应","1:1","3:4","4:3","9:16","16:9")
    private var displayRatio = prefs.getInt("chat_display_ratio",0).coerceIn(ratios.indices)

    private fun markerSheet() {
        if (!available()) return
        val current = markers
        sheet("提示词生图设置") { d ->
            val open = field("开始标记",current.open)
            val close = field("结束标记",current.close)
            for (box in listOf(open,close)) { box.contentDescription = box.hint; box.setSingleLine() }
            place(caption("开始标记和结束标记可以相同，按原文匹配，区分大小写。"),top=8)
            place(row().apply {
                place(label("开始标记",13,muted),0,wrap,1f)
                place(label("结束标记",13,muted),0,wrap,1f,gap=6)
            },top=12)
            place(row().apply { place(open,0,wrap,1f); place(close,0,wrap,1f,gap=6) },top=4)
            val pairs = listOf("【" to "】","@@" to "@@","abc" to "abc","<pic>" to "</pic>","<local_img>" to "</local_img>")
            for (group in pairs.chunked(3)) place(row().apply {
                for ((a,b) in group) place(chip(if(a=="【") "【 】" else a) { open.setText(a); close.setText(b) },0,wrap,1f,gap=3)
            },top=5)
            val preview = label("",13).apply { background=glass(15); padded(this,12,10) }
            place(preview,top=10)
            fun config() = current.copy(open=open.text.toString(),close=close.text.toString())
            fun update() {
                val c = config()
                val example = c.open + "月光下的湖边木屋" + c.close
                val match = c.parse(example)
                preview.text = when {
                    !c.valid() -> "请填写两端标记，每端 1 到 64 个字符。"
                    match.hits.isEmpty() -> "这组标记无法配对，请换一组。"
                    else -> example + "\n✓ 已识别 1 组提示词 · " + match.hits.first().prompt
                }
            }
            val watcher=object : TextWatcher {
                override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) {}
                override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) {}
                override fun afterTextChanged(s: Editable?) { update() }
            }
            open.addTextChangedListener(watcher); close.addTextChangedListener(watcher); update()
            fun toggle(title: String, value: Boolean) = glassSwitch(title,value) {}.also { place(it) }
            place(label("识别来源",14,ink,true),top=15)
            val mine = toggle("识别我的消息",current.mine)
            val ai = toggle("识别 AI 回复",current.assistant)
            val inject = toggle("自动注入生图指令",current.inject)
            place(label("生成设置",14,ink,true),top=12)
            val confirm = toggle("生图前确认",current.confirm)
            val optimize = toggle("自动优化提示词",current.optimize)
            place(caption("开启后优先使用本地对话模型优化。没有本地模型时沿用原文。"))
            val hide = toggle("隐藏提示词标记和描述",current.hide)
            val dedup = toggle("同一条消息内去重",current.dedup)
            var limit = current.limit
            val count = label(limit.toString(),15,ink,true).apply { gravity=Gravity.CENTER }
            place(row().apply {
                place(label("单条最多生成",14),0,wrap,1f)
                place(chip("−") { limit=(limit-1).coerceAtLeast(1); count.text=limit.toString() },dp(44))
                place(count,dp(38))
                place(chip("＋") { limit=(limit+1).coerceAtMost(9); count.text=limit.toString() },dp(44))
            },top=6)
            place(label("AI 生图指令",14,ink,true),top=16)
            val rule = field("输入自定义指令",current.instruction,multiline=true)
            place(row().apply {
                for ((name,template) in ChatMarkers.presets) place(chip(name) { rule.setText(template) }.apply {
                    textSize=12f; padded(this,3,6)
                },0,wrap,1f,gap=3)
            },top=7)
            place(rule,top=7)
            place(caption("{{开始标记}} 和 {{结束标记}} 会自动替换。设置仅在提示词模式下生效，所有会话共用。"),top=8)
            place(action("保存并启用提示词生图",true) {
                val c = config()
                if (!c.valid() || c.parse(c.open+"月光下的湖边木屋"+c.close).hits.isEmpty()) {
                    toast("请检查开始和结束标记"); return@action
                }
                markers = c.copy(mine=mine.isChecked,assistant=ai.isChecked,inject=inject.isChecked,
                    confirm=confirm.isChecked,optimize=optimize.isChecked,hide=hide.isChecked,dedup=dedup.isChecked,
                    limit=limit,instruction=rule.text.toString().trim().ifEmpty { ChatMarkers.presets.first().second })
                prefs.edit().putString(ChatMarkers.KEY,markers.encode()).apply()
                d.dismiss(); setDrawMode(ChatDrawRules.PROMPT)
            },top=15)
        }
    }

    private fun displaySheet() {
        sheet("图片比例") { d ->
            place(caption("只改变聊天图片的显示比例。自适应显示完整图片，固定比例居中裁切，轻点可看原图。不会更改生图尺寸或保存的文件。"),top=10)
            val preview = ImageView(host).apply { background=android.graphics.drawable.GradientDrawable().apply { cornerRadius=dp(12).toFloat(); setColor(0x01808080) }; clipToOutline=true }
            val sample = messages.asReversed().firstNotNullOfOrNull { m ->
                val slots = ChatInline.active(ChatHistory.metaOf(m)).optJSONArray("slots")
                val name = m.image.ifEmpty { slots?.let { list -> (0 until list.length()).firstNotNullOfOrNull { list.optJSONObject(it)?.optString("file")?.takeIf(String::isNotBlank) } }.orEmpty() }
                name.takeIf { it.isNotEmpty() }?.let { File(Pictures.dir(host),it).takeIf(File::isFile) }
            }
            if (sample != null) { place(preview,dp(180),dp(120),top=14,align=Gravity.CENTER_HORIZONTAL); thumbnails(preview,sample) }
            var index = displayRatio
            val buttons = mutableListOf<TextView>()
            fun select(i: Int) {
                index=i
                buttons.forEachIndexed { n,b -> b.text = (if (i==n) "✓ " else "") + ratios[n]; b.background=glass(17,i==n); b.setTextColor(if(i==n) Color.WHITE else ink) }
                if (sample != null) {
                    val (w,h)=ratioSize(i) ?: (3 to 2)
                    val scale=minOf(dp(218).toDouble()/w,dp(148).toDouble()/h)
                    preview.scaleType=if(i==0) ImageView.ScaleType.FIT_CENTER else ImageView.ScaleType.CENTER_CROP
                    preview.layoutParams=preview.layoutParams.apply { width=(w*scale).roundToInt(); height=(h*scale).roundToInt() }
                }
            }
            for (rowIndices in ratios.indices.chunked(3)) place(row().apply {
                for (i in rowIndices) {
                    val b=chip(ratios[i]) { select(i) }.apply { contentDescription=ratios[i]; minHeight=dp(44); padded(this,3,6) }
                    buttons.add(b); place(b,0,wrap,1f,gap=4)
                }
            },top=10)
            select(index)
            place(action("完成",true) {
                displayRatio=index; prefs.edit().putInt("chat_display_ratio",index).apply(); d.dismiss(); load(pageIndex)
            },top=14)
        }
    }
    private fun ratioSize(i: Int): Pair<Int,Int>? = if(i==0) null else ratios[i].split(':').let { it[0].toInt() to it[1].toInt() }

    private fun compactChip(description: String, tap: () -> Unit) = label("",12,ink,true).apply {
        single(this); gravity=Gravity.CENTER; padded(this,7,3); minHeight=dp(32)
        isFocusable=true; contentDescription=description; setOnClickListener { tap() }
    }
    private val dockChip = compactChip("配置", ::toggleDock)
    private val modeChip = compactChip("画图模式", ::drawModeSheet)
    private val polish = icon(Glyph.WAND,"优化提示词") { polishPrompt() }.apply { background=null }

    private val codeBgColor get() = if (Look.light) 0x22000000 else 0x33ffffff
    private val linkColor get() = if (Look.light) 0xff2a56d6.toInt() else 0xff9fc0ff.toInt()

    val busy get() = deleting || operation != null || imageTask != null || cloudCall != null || cloudImageRunning
    private val alive get() = !closed && !host.isDestroyed && !host.isFinishing
    private fun toast(text: String) { if (alive) Toast.makeText(host, text, Toast.LENGTH_LONG).show() }
    private fun available(): Boolean {
        if (!busy && !host.running && !host.exporting && host.apiTask == null) return true
        toast("请等待当前任务结束，或先停止任务")
        return false
    }
    private fun showIf(view: View, show: Boolean) { view.visibility = if (show) View.VISIBLE else View.GONE }

    private fun loadRoom(): Room {
        val id = prefs.getString(ROOM, null) ?: ChatHistory.newRoom()
        val existing = history.room(id)
        val mode = history.kv("draw_mode", ChatDrawRules.OFF).takeIf { ChatDrawRules.valid(it) } ?: ChatDrawRules.OFF
        return existing ?: Room(id, "新对话", System.currentTimeMillis(), roleId = ChatHistory.BUILTIN_ROLE, drawMode = mode)
    }

    private fun bind() {
        role = history.role(room.roleId) ?: history.role(ChatHistory.BUILTIN_ROLE) ?: Role(id = ChatHistory.BUILTIN_ROLE, name = "小元", builtin = true)
        persona = when (room.personaId) { "none" -> null; "" -> history.defaultPersona(); else -> history.persona(room.personaId) }
        scene = when (room.sceneId) { "none" -> null; "" -> history.scene(role.sceneId); else -> history.scene(room.sceneId) }
        conn = history.connection(room.connId)?.takeIf { it.enabled && ConnKind.isChat(it.kind) }
        if (conn != null && model == null) model = ChatFiles.list(host).firstOrNull { it.id == prefs.getString(MODEL, null) }
    }

    private fun updateRoom(change: (Room) -> Room) {
        val next = change(history.room(room.id) ?: room).copy(time = System.currentTimeMillis())
        room = next
        history.saveRoom(next)
        prefs.edit().putString(ROOM, next.id).apply()
        bind(); refresh(); load(pageIndex)
    }

    fun open() {
        if (!host.chatEnabled() || host.chatWindow != null) return
        host.chatWindow = this
        bind()
        root.addView(backdrop(), FrameLayout.LayoutParams(full, full))
        buildTopBar()
        buildFooter()
        val box = col().apply {
            padded(this, 10, 4)
            place(topBar)
            place(messageBar)
            place(scroller, full, 0, 1f, top = 3)
            place(status, top = 2)
            place(footer, top = 4)
        }
        root.addView(box, FrameLayout.LayoutParams(full, full))
        window.setOnCancelListener { close() }
        window.setOnKeyListener { _, key, event ->
            if (key != KeyEvent.KEYCODE_BACK) false else {
                if (event.action == KeyEvent.ACTION_UP) {
                    when {
                        dockOverlay != null -> closeDock()
                        selection != null -> endSelection()
                        else -> leave()
                    }
                }
                true
            }
        }
        window.setCancelable(false)
        display(window, root)
        refresh(); load(); autoWarm()
    }

    private val topBar = row()
    private fun buildTopBar() {
        topName = label(role.name, 17, bold = true).apply {
            single(this); contentDescription = "当前角色"
            setOnClickListener { roleMenu() }
        }
        topSub = label("", 11, muted).apply { single(this) }
        topBar.place(icon(Glyph.BACK, "返回首页") { leave() }, dp(44), dp(44))
        topBar.place(avatarBox, dp(32), dp(32), gap = 6)
        topBar.place(col().apply {
            place(topName); place(topSub, top = 1)
        }, 0, wrap, 1f, gap = 8)
        topBar.place(icon(Glyph.MENU, "会话列表") { drawer() }, dp(44), dp(44))
        topBar.place(icon(Glyph.MORE, "更多") { moreMenu() }, dp(44), dp(44), gap = 4)
    }

    private fun showAvatar() {
        if (avatarShown == role.avatar) return
        avatarShown = role.avatar
        avatarBox.removeAllViews()
        val bmp = role.avatar.takeIf { it.isNotBlank() }?.let { runCatching { android.graphics.BitmapFactory.decodeFile(it) }.getOrNull() }
        if (bmp != null) {
            val d = RoundedBitmapDrawableFactory.create(host.resources, bmp).apply { isCircular = true }
            avatarBox.addView(ImageView(host).apply { setImageDrawable(d); scaleType = ImageView.ScaleType.CENTER_CROP; contentDescription = role.name },
                FrameLayout.LayoutParams(full, full))
        } else {
            avatarBox.addView(orb(32), FrameLayout.LayoutParams(dp(32), dp(32), Gravity.CENTER))
        }
    }

    private fun leave() {
        if (busy) { toast("请先停止当前任务，或等待完成后返回"); return }
        closeDock(); close()
    }
    fun close() {
        if (closed) return
        deleteDialog?.dismiss()
        closed = true; avatarCallback = null; settingsUi?.close(); connectionsUi?.close(); stop(); overlay?.dismiss(); window.dismiss(); history.close(); loader.shutdownNow()
        if (host.chatWindow === this) host.chatWindow = null
    }
    private fun stop() {
        if (stopping) return
        stopping = true
        pendingStop?.let { save -> pendingStop=null; save() }
        if (activeSlot != null) { slots.clear(); restoreAfter=null }
        operation?.stop()
        cloudCall?.cancel(); cloudImageCall?.cancel()
        if (warming == true) { host.stopRequested = true; Engine.abort(true); Resident.release() }
        if (warming == false) ChatRuntime.release()
        imageTask?.let { t -> if (host.apiTask === t && host.running) { host.stopRequested = true; Engine.abort(true) } }
        if (alive) { status.text = "正在停止…"; refresh() }
    }

    // ------------------------------------------------------------------ engine labels & footer
    private fun hasEngine() = conn != null || model != null
    private fun engineSummary(): String = when {
        conn != null -> "云端 · " + ConnKind.label(conn!!.kind) + " · " + conn!!.model
        model != null -> "本地对话 · " + model!!.title
        else -> "未配置模型"
    }
    private fun directDraw() = history.kv("chat_direct_draw", "1") != "0"
    private fun cloudTarget() = room.imageTarget == "cloud" || room.imageTarget == "role" && role.imgTarget == "cloud"
    private fun imageConnection(): Connection? {
        val id = history.kv("image_conn_" + room.id)
        val available = history.connections().filter { ConnKind.isImage(it.kind) && it.enabled && it.model.isNotBlank() }
        return if (id.isBlank()) available.firstOrNull() else available.firstOrNull { it.id == id }
    }
    private var connectionsUi: ChatConnUi? = null
    private fun cloudModels() {
        if (!available()) return
        val ui = ChatConnUi(host, history, { c ->
            if (ConnKind.isImage(c.kind)) cloudTarget() && imageConnection()?.id == c.id else conn?.id == c.id
        }, ::manage) { selected ->
            when {
                selected == null -> { bind(); refresh(); load(pageIndex) }
                ConnKind.isImage(selected.kind) -> {
                    history.setKv("image_conn_" + room.id, selected.id)
                    updateRoom { it.copy(imageTarget = "cloud") }
                    toast("当前会话生图已切换至 " + selected.model)
                }
                else -> { chooseCloud(selected); toast("当前会话对话已切换至 " + selected.model) }
            }
        }
        connectionsUi = ui; ui.open()
    }

    private fun buildFooter() {
        footer.place(row().apply {
            background = glass(19); padded(this,5,0)
            place(dockChip,wrap)
            place(label("·",12,muted),wrap)
            place(modeChip,wrap)
            place(View(host).apply { setBackgroundColor(0x407781a2) },dp(1),dp(16),gap=2)
            place(polish,dp(40),dp(32))
        },wrap,align=Gravity.START)
        footer.place(refBar, top = 5)
        line.background = glass(24); padded(line, 6, 3)
        line.place(composer, 0, wrap, 1f, gap = 3)
        footer.place(line, top = 3)
    }

    private fun refreshRef() {
        refBar.removeAllViews()
        val f = refImage
        if (f == null) { refBar.visibility = View.GONE; return }
        refBar.visibility = View.VISIBLE
        refBar.place(label("参考图：" + f.name.take(24) + " ›", 12, muted, true).apply { single(this) }, 0, wrap, 1f)
        refBar.place(label("移除", 12, muted, true).apply {
            padded(this, 8, 4); setOnClickListener { refImage = null; refreshRef() }
        }, wrap)
    }

    private fun refresh() {
        if (::topName.isInitialized) { topName.text = role.name; topSub.text = engineSummary() }
        showAvatar()
        dockChip.text = if (conn!=null) "● 云端 ▾" else if (model!=null) "● 本地 ▾" else "● 配置 ▾"
        modeChip.text = "画图 " + ChatDrawRules.modeLabel(room.drawMode) + " ▾"
        polish.isEnabled = !busy
        composer.hint = when {
            marked && markers.mine -> "聊天或输入 " + markers.open.take(14) + "描述" + markers.close.take(14)
            marked || room.drawMode == ChatDrawRules.OFF -> "和${role.name}聊聊…"
            else -> "和${role.name}聊聊，或直接说画什么…"
        }
        if (line.childCount > 1) line.removeViewAt(1)
        line.place(if (busy) icon(Glyph.STOP, "停止", true) { stop() } else icon(Glyph.SEND, "发送", true) { send() }, dp(44), dp(44), gap = 3)
        showIf(status, busy && streamText == null)
        if (busy) window.window?.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        else window.window?.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        refreshRef()
    }

    // ------------------------------------------------------------------ dock
    private fun toggleDock() { if (dockOverlay != null) closeDock() else if (available()) openDock() }
    private fun closeDock() { dockOverlay?.let { root.removeView(it) }; dockOverlay = null }
    private fun openDock() {
        closeDock()
        val dim = FrameLayout(host).apply { setOnClickListener { closeDock() } }
        val panel = col().apply {
            isClickable = true
            background = glass(26, sheet = true)
            padded(this, 14, 12)
            place(row().apply {
                place(label("配置 · 当前会话", 16, ink, true), 0, wrap, 1f)
                place(action("收起") { closeDock() }, wrap)
            })
            buildDock(this)
        }
        val scroll = ScrollView(host).apply { addView(panel, FrameLayout.LayoutParams(full, wrap)) }
        val bottom = if (footer.height > 0) footer.height + dp(10) else dp(150)
        dim.addView(scroll, FrameLayout.LayoutParams(full, wrap, Gravity.BOTTOM or Gravity.START).apply {
            bottomMargin = bottom; leftMargin = dp(12); rightMargin = dp(12)
        })
        root.addView(dim, FrameLayout.LayoutParams(full, full))
        dockOverlay = dim
    }

    private fun buildDock(panel: LinearLayout) {
        fun rebuild() { closeDock(); openDock() }
        panel.place(label("对话模型", 13, muted, true), top = 12)
        val locals = ChatFiles.list(host)
        if (locals.isEmpty()) panel.place(label("还没有导入本地 GGUF 模型", 13, muted), top = 6)
        for (m in locals) {
            val active = conn == null && model?.id == m.id
            val state = when {
                warming == false && !active -> ""
                active && ready(false) -> "已就绪 ✓"
                active && warming == false -> "预热中…"
                active -> "未加载"
                else -> "未加载"
            }
            panel.place(row().apply {
                place(col().apply {
                    place(label((if (active) "● " else "○ ") + m.title, 14, ink, true).apply { single(this) })
                    place(label(listOf("本地",m.size,state).filter { it.isNotBlank() }.joinToString(" · "),12,
                        if (state.startsWith("已就绪")) readyColor else muted),top=3)
                },0,wrap,1f)
                place(tuningIcon(m),dp(44),dp(44),gap=4)
                place(deleteIcon(m,::rebuild),dp(44),dp(44),gap=4)
            }.apply {
                padded(this, 8, 9); background = host.ripple(glass(18), 18); isFocusable = true
                setOnClickListener { chooseModel(m); rebuild() }
            }, top = 5)
        }
        val chats = history.connections().filter { ConnKind.isChat(it.kind) && it.enabled }
        for (c in chats) {
            val active = conn?.id == c.id
            panel.place(row().apply {
                place(label((if (active) "● " else "○ ") + "云端 " + c.name.ifBlank { c.model }, 14), 0, wrap, 1f)
                place(label(ConnKind.label(c.kind), 12, muted), wrap, gap = 8)
            }.apply {
                padded(this, 8, 9); background = host.ripple(glass(18), 18); isFocusable = true
                setOnClickListener { chooseCloud(c); rebuild() }
            }, top = 5)
        }
        if (chats.isEmpty()) panel.place(action("＋ 添加云端连接") { closeDock(); cloudModels() }, top = 6)

        panel.place(label("自动画图", 13, muted, true), top = 14)
        panel.place(row().apply {
            for (mode in ChatDrawRules.modes) {
                place(chip((if (room.drawMode == mode) "● " else "") + ChatDrawRules.modeLabel(mode)) { setDrawMode(mode); rebuild() }.apply { padded(this,2,6); textSize=12f }, 0, wrap, 1f, gap = 4)
            }
        }, full, top = 6)
        panel.place(action("提示词生图设置") { closeDock(); markerSheet() },top=7)
        panel.place(action("优化提示词") { closeDock(); polishPrompt() },top=5)
        if (!marked) {
            panel.place(glassSwitch("出图前确认（默认关）", room.confirmDraw) { on -> updateRoom { it.copy(confirmDraw = on) } }, top = 8)
            panel.place(glassSwitch("无文字模型时直接画", directDraw()) { on -> history.setKv("chat_direct_draw", if (on) "1" else "0") }, top = 2)
        } else panel.place(caption("只识别 " + markers.open + "画面描述" + markers.close),top=6)
        panel.place(label("出图目标", 13, muted, true), top = 10)
        panel.place(row().apply {
            for ((value, labelText) in listOf("role" to "跟随角色", "local" to "本地", "cloud" to "云端")) {
                place(chip((if (room.imageTarget == value) "● " else "") + labelText) { updateRoom { it.copy(imageTarget = value) }; rebuild() }, 0, wrap, 1f, gap = 4)
            }
        }, full, top = 6)
        if (cloudTarget()) panel.place(action("云端生图 · " + (imageConnection()?.model ?: "选择模型")) { closeDock(); cloudModels() }, top = 8)
        val styleText = if (role.imgPrefix.isBlank()) "跟随角色（未设置画风前缀）" else role.imgPrefix.take(28)
        val sizeText = if (role.imgW > 0 && role.imgH > 0) "${role.imgW} × ${role.imgH}" else "跟随当前设置"
        panel.place(label("画风：$styleText   ·   尺寸：$sizeText", 12, muted), top = 8)
        panel.place(row().apply {
            place(action("模型管理 ›") { closeDock(); manage() }, 0, wrap, 1f)
            place(action("连接管理 ›") { closeDock(); cloudModels() }, 0, wrap, 1f, gap = 6)
            place(action("会话设置 ›") { closeDock(); sessionSheet() }, 0, wrap, 1f, gap = 6)
        }, full, top = 12)
    }

    private fun chooseModel(m: ChatModel?) {
        val changed = m?.id != model?.id
        model = m; prefs.edit().putString(MODEL, m?.id).apply()
        if (changed) ChatRuntime.release()
        if (room.connId.isNotEmpty()) updateRoom { it.copy(connId = "") } else { refresh(); load(pageIndex) }
    }
    private fun chooseCloud(c: Connection) { updateRoom { it.copy(connId = c.id) } }
    private fun setDrawMode(mode: String) {
        history.setKv("draw_mode", mode)
        updateRoom { it.copy(drawMode = mode) }
    }

    private fun drawModeSheet() {
        if (!available()) return
        sheet("自动画图") { d ->
            for (mode in ChatDrawRules.modes) {
                val hint = when (mode) {
                    ChatDrawRules.OFF -> "纯聊天，不自动出图"
                    ChatDrawRules.PROMPT -> "只识别成对的自定义标记"
                    ChatDrawRules.SMART -> "模型 <pic> 或你说「画一张…」时自动出图"
                    else -> "每条 AI 回复后都配一张图"
                }
                place(action((if (room.drawMode == mode) "✓  " else "    ") + ChatDrawRules.modeLabel(mode) + " — " + hint, room.drawMode == mode) {
                    setDrawMode(mode); d.dismiss()
                }.apply { contentDescription = "模式" + ChatDrawRules.modeLabel(mode) }, top = if (mode == ChatDrawRules.OFF) 12 else 8)
            }
            place(action("提示词生图设置") { d.dismiss(); markerSheet() },top=10)
            if (!marked) {
                place(glassSwitch("出图前确认", room.confirmDraw) { on -> updateRoom { it.copy(confirmDraw = on) } }, top = 10)
                place(glassSwitch("无文字模型时直接画", directDraw()) { on -> history.setKv("chat_direct_draw", if (on) "1" else "0") }, top = 2)
            }
            place(label("出图目标", 13, muted, true), top = 8)
            place(row().apply {
                for ((value, labelText) in listOf("role" to "跟随角色", "local" to "本地", "cloud" to "云端")) {
                    place(chip((if (room.imageTarget == value) "● " else "") + labelText) {
                        updateRoom { it.copy(imageTarget = value) }; d.dismiss(); drawModeSheet()
                    }, 0, wrap, 1f, gap = 4)
                }
            }, full, top = 6)
        }
    }

    // ------------------------------------------------------------------ thread
    private fun latest() { OneShotPreDrawListener.add(scroller) { scroller.scrollTo(0, threadView.height) } }
    private fun date(ms: Long) = SimpleDateFormat("MM-dd  HH:mm", Locale.getDefault()).format(Date(ms))

    private var pendingStop: (() -> Unit)? = null
    private var streamMeter: TextView? = null
    private var meter = ReplyMeter(0)
    private var prefix = ""
    private fun streamBody(text: String, partial: Boolean): String = when {
        !marked -> ChatMarkdown.stripPics(text,streaming=partial)
        markers.assistant && markers.hide -> markers.parse(text).visible(text,partial)
        else -> text
    }
    private fun clearStream() {
        streamMeter=null; pendingStop=null; prefix=""
        streamRaw = null; streamThinkRaw = null; streamText = null; streamThink = null; streamFold = null
    }

    private inner class Selection<T>(private val ids: Set<T>, bar: LinearLayout, cancel: () -> Unit, remove: (Set<T>) -> Unit) {
        private val chosen = mutableSetOf<T>()
        private val marks = mutableMapOf<T,TextView>()
        private val count = label("",14,ink,true).apply { gravity=Gravity.CENTER }
        private val all = action("全选") {
            if (chosen.size == ids.size) chosen.clear() else chosen.addAll(ids)
            update()
            for ((id,mark) in marks) paint(id,mark)
        }
        private val delete = action("删除") { if (chosen.isNotEmpty()) remove(chosen.toSet()) }.apply { setTextColor(danger) }
        init {
            fun compact(button: TextView) = button.apply { padded(this,8,7); minWidth=dp(44) }
            bar.removeAllViews()
            bar.place(compact(action("取消",click=cancel)),wrap)
            bar.place(count,0,wrap,1f)
            bar.place(compact(all),wrap)
            bar.place(compact(delete),wrap,gap=5)
            update()
        }
        fun toggle(id: T) {
            if (id !in ids) return
            if (!chosen.add(id)) chosen.remove(id)
            update()
            marks[id]?.let { paint(id,it) }
        }
        fun clearViews() = marks.clear()
        fun bind(id: T, mark: TextView) {
            marks[id]=mark
            paint(id,mark)
        }
        private fun paint(id: T, mark: TextView) {
            val on = id in chosen
            mark.text=if (on) "✓" else ""
            mark.background=glass(14,on)
            mark.isSelected=on
            (mark.parent as? View)?.apply {
                isSelected=on
                stateDescription=if (on) "已选中" else "未选中"
                background=if (on) android.graphics.drawable.GradientDrawable().apply {
                    cornerRadius=dp(17).toFloat(); setColor(0x266378fc)
                    setStroke(dp(1),0x886378fc.toInt())
                } else null
            }
        }
        private fun update() {
            count.text="已选 ${chosen.size}"
            all.text=if (chosen.size==ids.size) "取消全选" else "全选"
            delete.isEnabled=chosen.isNotEmpty(); delete.alpha=if (delete.isEnabled) 1f else .4f
        }
    }

    private fun checkMark() = label("",16,Color.WHITE,true).apply { gravity=Gravity.CENTER }

    private fun startSelection(first: Long? = null) {
        if (!available()) return
        val ids=history.messageIds(room.id)
        if (ids.isEmpty()) return
        composer.clearFocus()
        window.window?.insetsController?.hide(android.view.WindowInsets.Type.ime())
        selection=Selection(ids,messageBar,{ endSelection() },::deleteMessages).also { if (first!=null) it.toggle(first) }
        showIf(messageBar,true); showIf(topBar,false); showIf(footer,false)
        load(pageIndex,keepPosition=true,anchor=first)
    }

    private fun endSelection(deleted: Boolean=false) {
        selection=null; messageBar.removeAllViews()
        showIf(messageBar,false); showIf(topBar,true); showIf(footer,true)
        load(if (deleted) 0 else pageIndex,keepPosition=!deleted)
    }

    private fun deleteMessages(ids: Set<Long>) {
        val target=room.id
        confirmDelete("删除 ${ids.size} 条消息？",
            "仅删除当前会话选中的消息，包含各版本回答及随文配图。会话设置和图片文件会保留。删除后无法恢复。", {
            history.deleteMessages(target,ids)
        }) {
            overlay?.dismiss()
            room=history.room(target) ?: room
            endSelection(deleted=true)
            toast("已删除 ${ids.size} 条消息")
        }
    }

    private fun load(page: Int = 0, replacing: Long? = null, keepPosition: Boolean = false, anchor: Long? = null) {
        val previousY=scroller.scrollY
        selection?.clearViews()
        val batch = history.messages(room.id, 25, page * 24)
        if (batch.isEmpty() && page>0) return load()
        pageIndex = page
        messages = batch.takeLast(24)
        revision++
        clearStream(); progressCard = null; progressText = null
        threadView.removeAllViews(); threadView.gravity = if (messages.isEmpty()) Gravity.CENTER else Gravity.TOP
        padded(threadView, 2, 5)
        if (batch.size > 24) threadView.place(action("查看更早的消息") { if (!busy) load(page + 1) }, wrap, align = Gravity.CENTER_HORIZONTAL)
        if (messages.isEmpty()) {
            if (role.firstMes.isNotBlank()) {
                threadView.gravity = Gravity.TOP
                val bubble = messageText().apply {
                    text = ChatMarkdown.render(role.firstMes, ink, muted, codeBgColor, linkColor)
                }
                threadView.place(bubble, wrap, top = 7, align = Gravity.START)
            } else {
                threadView.place(orb(52), dp(52), dp(52), align = Gravity.CENTER_HORIZONTAL)
                fun centered(s: String, size: Int, bold: Boolean) = label(s, size, if (bold) ink else muted, bold).apply { gravity = Gravity.CENTER }
                threadView.place(centered(if (marked) "提示词生图" else if (!hasEngine()) "先配置对话模型" else "想聊点什么？", 19, true), top = 12)
                threadView.place(centered(when {
                    marked && !markers.mine -> "我的消息不触发生图，可在画图设置中开启识别。"
                    marked -> "仅识别完整标记，例如 " + markers.open + "湖边的木屋" + markers.close
                    !hasEngine() -> "导入本地 GGUF 模型，或在左下角配置里添加云端连接\n打开画图后，发送消息即可自动出图"
                    room.drawMode == ChatDrawRules.OFF -> "点左下角 ● 可切换本地/云端模型\n「画图」设为智能后，说「画一张…」会自动配图"
                    else -> "发送消息或画面描述；说「画一张…」或模型输出 <pic> 会自动出图"
                }, 13, false), top = 8)
                if (!hasEngine()) threadView.place(action("选择或导入本地模型", true) { models() }, wrap, top = 22, align = Gravity.CENTER_HORIZONTAL)
            }
        } else {
            threadView.place(label(date(messages.first().time), 11, muted), wrap, top = 2, align = Gravity.CENTER_HORIZONTAL)
            messages.filterNot { it.id == replacing }.forEach { showMessage(it) }
        }
        if (page > 0) threadView.place(action("返回最新消息") { if (!busy) load() }, wrap, top = 12, align = Gravity.CENTER_HORIZONTAL)
        refreshRef()
        if (keepPosition) OneShotPreDrawListener.add(scroller) {
            val item=anchor?.let { threadView.findViewWithTag<View>(it) }
            val y=when {
                item==null -> previousY
                item.bottom<=previousY -> item.top
                item.top>=previousY+scroller.height -> item.top - dp(12)
                else -> previousY
            }
            scroller.scrollTo(0,y)
        } else latest()
    }

    // Match the opening line, live stream and saved messages so text never reflows on completion.
    private fun messageText(mine: Boolean = false) = TextView(host).apply {
        val usable = (host.resources.displayMetrics.widthPixels - dp(24)).coerceAtLeast(dp(100))
        maxWidth = minOf(dp(640), if (mine) (usable * .84f).toInt() else usable)
        textSize = bodySp.toFloat(); includeFontPadding = false; setLineSpacing(dp(2).toFloat(),1f)
        setTextColor(if (mine) Color.WHITE else ink)
        padded(this, if (mine) 12 else 10, 8); background = glass(17,mine,tail=true)
    }

    private fun smallAction(s: String, click: () -> Unit) = label(s, 12, muted, true).apply {
        gravity = Gravity.CENTER; padded(this, 8, 3); minHeight = dp(30)
        background = host.ripple(glass(16), 16); isFocusable = true; setOnClickListener { click() }
    }

    private fun showMessage(m: ChatMessage) {
        val active = selection
        if (active == null) { renderMessage(m,threadView); return }
        // Group the whole turn, including inline pictures, under a single selectable parent.
        val content = col().apply {
            importantForAccessibility=View.IMPORTANT_FOR_ACCESSIBILITY_NO_HIDE_DESCENDANTS
            descendantFocusability=android.view.ViewGroup.FOCUS_BLOCK_DESCENDANTS
        }
        renderMessage(m,content)
        if (content.childCount==0) content.place(caption("空消息"))
        val mark=checkMark()
        val item=object : LinearLayout(host) {
            override fun onInterceptTouchEvent(ev: android.view.MotionEvent) = true
        }.apply {
            orientation=LinearLayout.HORIZONTAL; gravity=Gravity.CENTER_VERTICAL; minimumHeight=dp(48)
            tag=m.id; isFocusable=true; contentDescription=if (m.image.isNotEmpty()) "图片消息" else m.text.take(80)
            setOnClickListener { active.toggle(m.id) }
            place(mark,dp(26),dp(26),gap=3)
            place(content,0,wrap,1f,gap=6)
        }
        active.bind(m.id,mark)
        threadView.place(item,top=4)
    }

    private fun renderMessage(m: ChatMessage, threadView: LinearLayout) {
        val mine = m.role == "user"
        if (m.image.isNotEmpty()) {
            picture(threadView,m); return
        }
        val meta = ChatHistory.metaOf(m)
        if (!mine) {
            val thinking = meta.optString("thinking")
            if (thinking.isNotBlank()) {
                val thinkView = label(thinking, 13, muted).apply {
                    setTextIsSelectable(true); padded(this, 12, 8); background = glass(18); visibility = View.GONE
                    maxWidth = (host.resources.displayMetrics.widthPixels * .81f).toInt()
                }
                val fold = label("▸ 思考过程", 13, muted, true).apply {
                    padded(this, 10, 7); contentDescription = "思考过程"
                    setOnClickListener {
                        val show = thinkView.visibility != View.VISIBLE
                        thinkView.visibility = if (show) View.VISIBLE else View.GONE
                        text = if (show) "▾ 思考过程" else "▸ 思考过程"
                    }
                }
                threadView.place(fold, wrap, top = 7, align = Gravity.START)
                threadView.place(thinkView, wrap, top = 2, align = Gravity.START)
            }
        }
        val data = ChatInline.active(meta)
        val stopped = data.optBoolean("stopped")
        val inline = data.optJSONArray("slots")
        fun paragraph(visible: String) {
            if (visible.isBlank()) return
            val bubble = messageText(mine).apply {
                setTextIsSelectable(true)
                if (mine) { setTextColor(Color.WHITE); text = visible }
                else {
                    setTextColor(ink); text = ChatMarkdown.render(visible, ink, muted, codeBgColor, linkColor)
                    movementMethod = LinkMovementMethod.getInstance()
                }
                setOnLongClickListener { if (!busy) messageMenu(m); true }
            }
            threadView.place(bubble, wrap, top = if (mine) 10 else 8, align = if (mine) Gravity.END else Gravity.START)
        }
        if (inline != null) {
            var p = 0
            for (idx in 0 until inline.length()) {
                val slot = inline.getJSONObject(idx)
                val a=slot.optInt("from"); val b=slot.optInt("to")
                if (a !in p..m.text.length || b !in a..m.text.length) continue
                paragraph(m.text.substring(p,if (data.optBoolean("hide")) a else b).trim())
                p=b
                val key=Slot(m.id,meta.optInt("active",-1),idx)
                val name=slot.optString("file")
                val description=slot.optString("prompt")
                if (slot.optBoolean("removed")) continue
                if (name.isNotEmpty()) picture(threadView,m.copy(role="assistant",text=description,image=name,details=slot.optString("details")),key)
                else if (key!=activeSlot && !slots.contains(key)) {
                    threadView.place(action("配图未完成 · 轻点重试") {
                        if (available()) enqueue(listOf(key),true)
                    }.apply {
                        setOnLongClickListener { if (available()) slotOptions(key,description); true }
                    },wrap,top=6)
                }
            }
            paragraph(m.text.substring(p).trim())
        } else paragraph(if (mine || data.optBoolean("literal")) data.optString("preview",m.text) else ChatMarkdown.stripPics(m.text))
        val stats=data.optString("stats")
        if (selection!=null) return
        if (!mine && (stats.isNotBlank() || stopped)) {
            threadView.place(label(listOfNotNull(stats.takeIf { it.isNotBlank() },if(stopped) "已停止" else null).joinToString("  ·  "),11,muted),wrap,top=4,gap=7)
        }
        val vs = meta.optJSONArray("variants") ?: JSONArray()
        if (stopped && !mine) threadView.place(smallAction("▷  继续生成") { if (available()) continueReply(m) }.apply { contentDescription="继续生成" },wrap,top=5)
        if (!mine && (inline==null || ChatInline.text(m.text,data).isNotBlank() || vs.length()>1) && (stopped || messages.lastOrNull()?.id == m.id || vs.length() > 1)) {
            val idx = meta.optInt("active", (vs.length() - 1).coerceAtLeast(0))
            threadView.place(row().apply {
                place(smallAction("重新生成") { if (available()) regenerate(m) },wrap)
                if (vs.length() > 1) {
                    place(smallAction("‹") { switchVariant(m, idx - 1) }, wrap, gap = 2)
                    place(label("${idx + 1}/${vs.length()}", 12, muted), wrap, gap = 2)
                    place(smallAction("›") { switchVariant(m, idx + 1) }, wrap, gap = 2)
                }
                if (m.text.isNotBlank()) place(smallAction("复制") { copyText(data.optString("preview",ChatInline.text(m.text,data))) },wrap,gap=4)
            }, wrap, top = 4, align = Gravity.START)
        }
    }

    private fun beginStream(initial: String) {
        clearStream()
        meter = ReplyMeter(SystemClock.elapsedRealtime()); lastStreamPaint=0L
        prefix=initial
        streamRaw = StringBuilder(); streamThinkRaw = StringBuilder()

        threadView.gravity = Gravity.TOP
        val fold = label("▸ 思考过程", 13, muted, true).apply { visibility = View.GONE; padded(this, 10, 7) }
        val think = label("", 13, muted).apply {
            visibility = View.GONE; padded(this, 12, 8); background = glass(18)
            maxWidth = (host.resources.displayMetrics.widthPixels * .81f).toInt()
        }
        val bubble = messageText().apply { text = streamBody(initial,true).ifEmpty { "正在回复…" } }
        threadView.place(fold, wrap, top = 6, align = Gravity.START)
        threadView.place(think, wrap, top = 2, align = Gravity.START)
        threadView.place(bubble, wrap, top = 8, align = Gravity.START)
        fold.setOnClickListener {
            val show = think.visibility != View.VISIBLE
            think.visibility = if (show) View.VISIBLE else View.GONE
            fold.text = if (show) "▾ 思考过程" else "▸ 思考过程"
        }
        streamFold = fold; streamThink = think; streamText = bubble
        streamMeter=label("",11,muted).also { threadView.place(it,wrap,top=3,gap=7) }
        latest()
    }

    private fun updateStream(thinkingDelta: String, textDelta: String, force: Boolean = false) {
        meter.received(SystemClock.elapsedRealtime())
        streamThinkRaw?.append(thinkingDelta)
        streamRaw?.append(textDelta)
        paintStream(force)
    }
    private fun setStreamFull(piece: String) {
        meter.received(SystemClock.elapsedRealtime())
        streamRaw?.setLength(0); streamRaw?.append(piece)
        paintStream(false)
    }
    private fun paintStream(force: Boolean) {
        val now = android.os.SystemClock.elapsedRealtime()
        if (!force && now - lastStreamPaint < 70) return
        lastStreamPaint = now
        val bubble = streamText ?: return
        val raw = streamRaw?.toString().orEmpty()
        val thDelta = streamThinkRaw?.toString().orEmpty()
        val (inThink, visible) = ChatMarkdown.thinkingAndText(raw)
        val allThink = listOf(thDelta.trim(), inThink.trim()).filter { it.isNotEmpty() }.joinToString("\n")
        val follow = !scroller.canScrollVertically(1)
        val body=streamBody(visible,true)
        bubble.text = ChatMarkdown.render(if(prefix.isEmpty()) body else streamBody(prefix+visible,true), ink, muted, codeBgColor, linkColor)
        streamMeter?.text=meter.format(body,now,operation?.outputTokens ?: cloudCall?.outputTokens ?: 0)
        val fold = streamFold; val think = streamThink
        if (fold != null && think != null && allThink.isNotEmpty()) {
            fold.visibility = View.VISIBLE; think.visibility = View.VISIBLE
            think.text = allThink; fold.text = "▾ 思考过程"
        }
        if (fold != null && allThink.isEmpty()) fold.visibility = View.GONE
        if (follow) latest()
    }

    private fun copyText(text: String) {
        runCatching {
            host.getSystemService(ClipboardManager::class.java)?.setPrimaryClip(ClipData.newPlainText("message", text))
            toast("已复制")
        }
    }

    private fun messageMenu(m: ChatMessage) {
        if (!available()) return
        val mine = m.role == "user"
        sheet(if (m.image.isNotEmpty()) "图片" else "消息") { d ->
            place(caption(date(m.time) + if (mine) "" else " · "+role.name),top=6)
            if (m.image.isEmpty()) place(action("复制") { copyText(ChatInline.text(m.text,ChatInline.active(ChatHistory.metaOf(m)))); d.dismiss() }, top = 12)
            if (mine && m.image.isEmpty()) place(action("编辑并重发") { d.dismiss(); editResend(m) }, top = 8)
            if (!mine && m.image.isEmpty()) place(action("重新生成") { d.dismiss(); regenerate(m) }, top = 8)
            if (m.image.isNotEmpty() && m.text.isNotBlank()) place(action("复制描述") { copyText(m.text); d.dismiss() }, top = 12)
            place(action("多选") { d.dismiss(); startSelection(m.id) },top=8)
            place(action("删除") { deleteMessages(setOf(m.id)) }.apply { setTextColor(danger) },top=8)
        }
    }


    private fun editResend(m: ChatMessage) {
        if (!available()) return
        sheet("编辑并重发") { d ->
            val input = editor("修改消息", 6).apply { background = glass(17); padded(this, 12, 9); setText(m.text); setSelection(text.length) }
            place(input, top = 12)
            place(caption("回复成功后会新建分支，原会话及后续消息都会保留。"), top = 10)
            place(action("保存并重新生成", true) {
                val text = input.text.toString().trim()
                if (text.isBlank()) { input.error = "内容不能为空"; return@action }
                bind()
                if (marked && markers.mine && markers.parse(text).hits.isNotEmpty()) {
                    d.dismiss(); sendMarked(text,m); return@action
                }
                if (!hasEngine()) { input.error = "请先选择对话模型"; return@action }
                d.dismiss()
                reply(history.allMessages(room.id).filter { it.id < m.id }, text, edited = m)
            }, top = 14)
            if (!ChatHistory.metaOf(m).has("slots")) place(action("仅保存修改") {
                if (input.text.isBlank()) { input.error = "内容不能为空"; return@action }
                history.updateMessage(m.id, input.text.toString().trim(), ""); d.dismiss(); load()
            }, top = 8)
        }
    }

    // ------------------------------------------------------------------ send / regenerate
    private fun appendUser(text: String): Boolean {
        if (history.room(room.id) == null) history.saveRoom(room.copy(time = System.currentTimeMillis()))
        val id = runCatching { history.add(room.id, ChatMessage("user", text)) }.getOrNull()
        if (id == null) { toast("未能保存对话，请检查手机剩余空间"); return false }
        prefs.edit().putString(ROOM, room.id).apply()
        load()
        return true
    }

    private fun send() {
        if (!available()) return
        closeDock()
        val input = composer.text.toString().trim()
        if (input.isBlank()) { toast("请先输入消息"); return }
        bind()
        if (marked && markers.mine && sendMarked(input)) return
        val drawActive = !marked && room.drawMode != ChatDrawRules.OFF
        if (!hasEngine()) {
            if (drawActive && directDraw()) {
                if (!appendUser(input)) return
                composer.setText("")
                if (room.confirmDraw) confirm(input) else startAutoDraw(input)
                return
            }
            return models()
        }
        var before = history.allMessages(room.id)
        if (before.isEmpty() && role.firstMes.isNotBlank()) {
            history.add(room.id, ChatMessage("assistant", role.firstMes))
            before = history.allMessages(room.id)
        }
        if (!appendUser(input)) return
        composer.setText("")
        reply(before, input)
    }

    private fun continueReply(m: ChatMessage) {
        if (!hasEngine()) return models()
        if (m.text.isBlank()) return regenerate(m)
        val prior=history.allMessages(room.id).filter { it.id <= m.id }
        reply(prior,"从刚才中断的位置继续回答，只写后续内容，不要重复已有文字。",regenOf=m,continuing=true)
    }

    private fun reply(before: List<ChatMessage>, input: String, regenOf: ChatMessage? = null, edited: ChatMessage? = null,
                      continuing: Boolean = false) {
        bind()
        load(replacing=if(continuing) regenOf?.id else null)
        val prior=if(continuing) regenOf?.text.orEmpty() else ""
        val previousThought=if(continuing && regenOf!=null) ChatHistory.metaOf(regenOf).optString("thinking") else ""
        beginStream(prior)
        val cloud = conn
        val local = model
        fun finish(body: String, thought: String, stopped: Boolean, count: Int, speed: Double) {
            val text=prior+body
            val thinking=listOf(previousThought,thought).filter { it.isNotBlank() }.joinToString("\n")
            val stats=meter.format(streamBody(body,false),SystemClock.elapsedRealtime(),count,speed)
            onReplyDone(regenOf,edited,text,thinking,input,cloud?.model ?: local?.title.orEmpty(),
                cloud?.name?.ifBlank { cloud.model }.orEmpty(),stats,stopped,continuing)
        }
        pendingStop = {
            val (reason,body)=ChatMarkdown.thinkingAndText(streamRaw?.toString().orEmpty())
            val thought=listOf(streamThinkRaw?.toString().orEmpty(),reason).filter { it.isNotBlank() }.joinToString("\n")
            if (body.isNotBlank() || thought.isNotBlank() || (regenOf==null && edited==null)) finish(body,thought,true,operation?.outputTokens ?: cloudCall?.outputTokens ?: 0,0.0)
            else if(alive) load()
        }
        if (cloud != null) {
            cloudReply(cloud, before, input, { th, tx -> updateStream(th, tx) }) { text, thinking, error, count ->
                if(error != null) { if(error!="已停止") toast(error); load(); refresh() }
                else {
                    val (th,body)=ChatMarkdown.thinkingAndText(text)
                    finish(body,listOf(thinking,th).filter { it.isNotBlank() }.joinToString("\n"),false,count,0.0)
                }
            }
        } else {
            val m = local ?: run { clearStream(); load(); models(); return }
            val keep = ChatSettings.read(host,m.id).keep
            val sys = ChatContext.systemPrompt(role, persona, scene, input, room.drawMode,markers=markers)
            work("正在本地回复…", { run ->
                run.complete(host, m, before, input, keep = keep, system = sys, stream = { piece ->
                    host.runOnUiThread {
                        if (alive && operation === run && !stopping && piece.isNotEmpty()) setStreamFull(piece)
                    }
                }) to run.thought
            }, recover = { if (!continuing && composer.text.isBlank()) { composer.setText(input); composer.setSelection(input.length) } }) { text ->
                val rep=ChatRuntime.reports[m.id]
                finish(text.first,text.second,false,rep?.output ?: 0,rep?.speed ?: 0.0)
            }
        }
    }

    private fun regenerate(m: ChatMessage) {
        if (!available()) return
        bind()
        val all = history.allMessages(room.id)
        val userIdx = all.indexOfLast { it.role == "user" && it.image.isEmpty() && it.id < m.id }
        if (userIdx < 0) { toast("找不到对应的用户消息"); return }
        val input = all[userIdx].text
        val before = all.subList(0, userIdx).toList()
        reply(before, input, regenOf = m)
    }

    private fun friendly(t: Throwable): String = t.message?.takeIf { it.isNotBlank() } ?: t.javaClass.simpleName

    private fun cloudReply(cloud: Connection, before: List<ChatMessage>, input: String,
                           onDelta: (String, String) -> Unit, onFinish: (String, String, String?, Int) -> Unit) {
        val call = ChatCall(); cloudCall = call; stopping = false; refresh()
        val sys = ChatContext.systemPrompt(role, persona, scene, input, room.drawMode, markers=markers)
        val hist = ChatContext.cloudHistory(before, sys, input, cloud, room.ctxOverride)
        thread(name = "chat-cloud", isDaemon = true) {
            val reasoning = StringBuilder()
            val result = runCatching {
                ChatApi.stream(cloud, sys, hist, input, room.temp ?: cloud.temperature, cloud.maxTokens, call) { th, tx ->
                    reasoning.append(th)
                    if (th.isEmpty() && tx.isEmpty()) return@stream
                    host.runOnUiThread {
                        if (alive && cloudCall === call && !stopping) onDelta(th, tx)
                    }
                }
            }
            host.runOnUiThread {
                if (cloudCall === call) cloudCall = null
                if (!alive) return@runOnUiThread
                if (stopping || call.cancelled) { stopping = false; refresh(); onFinish("", "", "已停止",0); return@runOnUiThread }
                result.fold(
                    { text -> refresh(); onFinish(text, reasoning.toString(), null,call.outputTokens) },
                    { err -> refresh(); onFinish("", "", if (err is ChatCancelled) "已停止" else friendly(err),0) })
            }
        }
    }

    private fun onReplyDone(regenOf: ChatMessage?, edited: ChatMessage?, raw: String, thinking: String, input: String,
                            modelTag: String, connTag: String, stats: String, stopped: Boolean, continuing: Boolean) {
        clearStream()
        val match = if (marked && markers.assistant) markers.parse(raw) else null
        val tagged = match?.hits?.isNotEmpty()==true
        val text = if (marked) raw else ChatMarkdown.stripPics(raw).trim()
        if (!stopped && text.isBlank() && thinking.isBlank() && ChatMarkdown.extractPics(raw).isEmpty()) {
            toast("模型没有返回内容")
            if (alive) { refresh(); load() }; return
        }
        val v=JSONObject().put("text",text).put("thinking",thinking).put("time",System.currentTimeMillis())
            .put("model",modelTag).put("conn",connTag).put("stopped",stopped).put("literal",marked)
        if (text.isNotBlank() && (!tagged || !markers.hide || match.visible(text).isNotBlank()))
            v.put("stats",(if (continuing) "续写 · " else "")+stats)
        if (tagged) {
            if (stopped) v.put("preview",if(markers.hide) match.visible(text) else text)
            else v.put("slots",match.slots()).put("hide",markers.hide)
        }
        val meta=regenOf?.let(ChatHistory::metaOf) ?: JSONObject()
        val variants=meta.optJSONArray("variants") ?: JSONArray()
        if (regenOf!=null && variants.length()==0) variants.put(JSONObject().put("text",regenOf.text)
            .put("thinking",meta.optString("thinking")).put("time",regenOf.time))
        variants.put(v)
        meta.put("active",variants.length()-1).put("thinking",thinking).put("variants",variants)
        val answer=ChatMessage("assistant",text,meta=meta.toString())
        val id=runCatching {
            when {
                regenOf!=null -> { history.updateMessage(regenOf.id,text,answer.meta); regenOf.id }
                edited!=null -> {
                    room=history.branch(room,edited,input,answer); bind()
                    toast("已创建分支，原对话已保留")
                    history.messages(room.id,1).last().id
                }
                else -> history.add(room.id,answer)
            }
        }.getOrElse { toast("回答未能保存，请检查剩余存储空间"); return }
        prefs.edit().putString(ROOM,room.id).apply()
        if (!alive) return
        refresh(); load()
        if (stopped) return
        if (marked) {
            if (tagged) queueMatch(id,variants.length()-1,match)
            return
        }
        val prompts = ChatDrawRules.promptsFor(room.drawMode, input, raw)
        if (prompts.isNotEmpty()) {
            if (room.confirmDraw) confirm(prompts.first()) else startAutoDraw(prompts.first())
        }
    }

    private fun switchVariant(m: ChatMessage, index: Int) {
        if (!available()) return
        val cur = history.allMessages(room.id).firstOrNull { it.id == m.id } ?: return
        val meta = ChatHistory.metaOf(cur)
        val arr = meta.optJSONArray("variants") ?: return
        if (arr.length() <= 1) return
        val i = ((index % arr.length()) + arr.length()) % arr.length()
        val v = arr.optJSONObject(i) ?: return
        meta.put("active", i); meta.put("thinking", v.optString("thinking"))
        history.updateMessage(cur.id, v.optString("text"), meta.toString())
        load()
    }

    // Only sending and explicit retries can enqueue work. Reading history never launches a job.
    private data class Slot(val message: Long, val variant: Int, val index: Int)
    private val slots = ArrayDeque<Slot>()
    private var activeSlot: Slot? = null
    private var restoreAfter: String? = null

    private fun sendMarked(text: String, edited: ChatMessage? = null): Boolean {
        val found=markers.parse(text)
        if (found.hits.isEmpty()) return false
        val meta=JSONObject().put("slots",found.slots()).put("hide",markers.hide).toString()
        val id=runCatching {
            if (edited!=null) {
                room=history.branch(room,edited,text,null,meta); bind()
                history.messages(room.id,1).last().id
            } else {
                if (history.room(room.id)==null) history.saveRoom(room)
                history.add(room.id,ChatMessage("user",text,meta=meta))
            }
        }.getOrElse { toast("保存失败，请检查存储空间"); return true }
        prefs.edit().putString(ROOM,room.id).apply()
        if (edited==null) composer.setText("")
        load(); queueMatch(id,-1,found)
        return true
    }
    private fun queueMatch(id: Long, variant: Int, match: ChatMarkers.Match) {
        if (match.skipped>0) toast("已跳过重复或超出上限的 ${match.skipped} 组提示词")
        enqueue(match.positions().map { Slot(id,variant,it) },markers.confirm)
    }
    private fun slotData(meta: JSONObject,key: Slot): JSONObject? {
        if (meta.optInt("active",-1)!=key.variant) return null
        return ChatInline.active(meta).optJSONArray("slots")?.optJSONObject(key.index)
    }
    private fun editSlot(key: Slot, change: (JSONObject)->Unit): Boolean = runCatching {
        val message=history.message(room.id,key.message) ?: return false
        val meta=ChatHistory.metaOf(message)
        val data=slotData(meta,key) ?: return false
        change(data)
        history.updateMessage(message.id,message.text,meta.toString()); true
    }.getOrElse { toast("配图记录写入失败，请检查存储空间"); false }

    private fun removeSlot(key: Slot) {
        editSlot(key) { it.put("removed",true); it.remove("file") }
        val m=history.message(room.id,key.message) ?: return
        val meta=ChatHistory.metaOf(m)
        val data=ChatInline.active(meta)
        val entries=data.optJSONArray("slots") ?: return
        if ((0 until entries.length()).all { entries.getJSONObject(it).optBoolean("removed") } &&
            ChatInline.text(m.text,data).isBlank() && (meta.optJSONArray("variants")?.length() ?: 0)<=1) history.deleteMessage(m.id)
    }

    private fun slotOptions(key: Slot,prompt: String) {
        sheet("未完成的配图") { d ->
            place(label(prompt).apply { setTextIsSelectable(true) },top=10)
            place(action("复制描述") { copyText(prompt); d.dismiss() },top=8)
            place(action("多选") { d.dismiss(); startSelection(key.message) },top=8)
            place(action("移除配图") { removeSlot(key); d.dismiss(); load(pageIndex) },top=8)
        }
    }
    private fun enqueue(keys: List<Slot>, confirm: Boolean) {
        if (keys.isEmpty() || !available()) return
        fun launch() { slots.clear(); slots.addAll(keys); nextSlot() }
        if (!confirm) return launch()
        sheet("确认生图") { d ->
            place(caption("将按顺序生成 ${keys.size} 张图片 · "+if (cloudTarget()) "云端" else "本地"),top=8)
            val edits=keys.map { key ->
                val meta=history.message(room.id,key.message)?.let(ChatHistory::metaOf)
                val prompt=meta?.let { slotData(it,key)?.optString("prompt") }.orEmpty()
                field("画面描述",prompt,multiline=true).also { place(it,top=8) }
            }
            place(action("确认生成",true) {
                if (!available()) return@action
                for (input in edits) if (input.text.isBlank()) { input.error="描述不能为空"; return@action }
                for ((i,key) in keys.withIndex()) if (!editSlot(key) { it.put("prompt",edits[i].text.toString().trim()) }) return@action
                d.dismiss(); launch()
            },top=12)
            place(action("取消") { d.dismiss() },top=6)
        }
    }
    private fun nextSlot() {
        if (!alive) return
        val key=slots.removeFirstOrNull()
        activeSlot=key
        if (key==null) {
            val restore=restoreAfter; restoreAfter=null
            refresh(); load()
            if (restore!=null && model?.id==restore && !ready(false)) root.post {
                if (alive && !busy && !host.running && host.apiTask==null && model?.id==restore) warm(false)
            }
            return
        }
        val entry=history.message(room.id,key.message)?.let { slotData(ChatHistory.metaOf(it),key) }
        if (entry==null || entry.has("file") || entry.optBoolean("removed")) { nextSlot(); return }
        val prompt=entry.optString("prompt")
        load()
        fun draw(text: String) {
            if (!startAutoDraw(text)) { slots.clear(); finishSlot(key,null,false) }
        }
        val m=model
        if (markers.optimize && m!=null) {
            val keep=ChatSettings.read(host,m.id).keep
            polishing=true
            work("正在优化配图描述…",{ run -> run.complete(host,m,emptyList(),prompt,draw=true,keep=keep) },
                recover={ slots.clear(); finishSlot(key,null,false) }) { improved -> draw(improved.ifBlank { prompt }) }
        } else draw(prompt)
    }
    private fun finishSlot(key: Slot, result: ChatMessage?, cancelled: Boolean) {
        if (activeSlot!=key) return
        if (!cancelled && result!=null) editSlot(key) {
            it.put("file",result.image).put("details",result.details).put("prompt",result.text)
        }
        if (cancelled) { slots.clear(); restoreAfter=null }
        activeSlot=null; stopping=false
        nextSlot()
    }

    // ------------------------------------------------------------------ drawing
    private fun applyStyle(prompt: String): String = listOf(role.imgPrefix.trim(), prompt.trim()).filter { it.isNotEmpty() }.joinToString(", ")

    private fun roleDims(): Pair<Int, Int> {
        if (role.imgW > 0 && role.imgH > 0) return role.imgW to role.imgH
        val r = prefs.getInt("chat_ratio", 0)
        val id = imageId()
        if (r > 0 && id.isNotBlank()) runCatching { host.sizeOf(id, r - 1) }.getOrNull()?.let { return it }
        return 0 to 0
    }

    private fun startAutoDraw(rawPrompt: String): Boolean {
        val prompt = rawPrompt.trim()
        if (prompt.isEmpty() || !available()) return false
        val styled = applyStyle(prompt)
        if (cloudTarget()) {
            val ic = imageConnection()
            if (ic != null) { startCloudImage(ic,prompt,styled); return true }
            toast("当前云端生图连接不可用，请在模型管理中选择连接"); return false
        }
        val id=imageId()
        if (id.isBlank() || id == "yue" || imageName().isBlank()) { toast("请在首页选择已安装的绘图模型，或配置云端生图连接"); return false }
        val (rw, rh) = roleDims()
        return startImage(prompt, rw, rh, id, imageName(), styled)
    }

    private fun startCloudImage(ic: Connection, rawPrompt: String, styled: String, dims: Pair<Int, Int>? = null) {
        val call = ChatCall(); cloudImageCall = call; cloudImageRunning = true; stopping = false
        val roomId = room.id
        val ref = refImage
        val job = activeSlot
        status.text = "正在云端绘制…"; refresh()
        progressCard = null
        showProgressCard("正在云端绘制…")
        val (w0, h0) = dims ?: roleDims()
        thread(name = "chat-cloud-image", isDaemon = true) {
            val result = runCatching { ChatCloudImage.generate(ic, styled, w0, h0, ref?.takeIf { it.isFile }, call, Pictures.dir(host)) }
            host.runOnUiThread {
                if (cloudImageCall === call) cloudImageCall = null
                cloudImageRunning = false
                if (!alive) return@runOnUiThread
                if (job != null) {
                    val img=result.getOrNull()
                    val cancelled=stopping || call.cancelled
                    val msg=img?.let { ChatMessage("assistant",rawPrompt,it.file.name,"云端生图 · ${ic.model} · ${it.w} × ${it.h}") }
                    if (!cancelled && img==null) toast("云端生图失败："+friendly(result.exceptionOrNull()!!))
                    finishSlot(job,msg,cancelled); return@runOnUiThread
                }
                result.fold({ img ->
                    val msg = ChatMessage("assistant", rawPrompt, img.file.name, "云端生图 · ${ic.model} · ${img.w} × ${img.h}")
                    val saved = runCatching { history.add(roomId, msg) }.isSuccess
                    stopping = false; refresh(); load()
                    if (!saved) toast("图片已生成，但聊天记录写入失败，请检查存储空间")
                }, { err ->
                    stopping = false; refresh(); load()
                    toast(if (call.cancelled) "生图已停止" else "云端生图失败：" + friendly(err))
                })
            }
        }
    }

    private fun showProgressCard(text: String) {
        val card = col().apply { background = glass(22); padded(this, 14, 12) }
        card.place(label("正在绘制…", 14, ink, true))
        val t = label(text, 13, muted).apply { maxLines = 3 }
        card.place(t, top = 6)
        threadView.gravity = Gravity.TOP
        threadView.place(card, wrap, top = 10)
        progressCard = card; progressText = t
        latest()
    }

    private fun imageId() = host.apiProps?.invoke()?.optString("model").orEmpty()
    private fun imageName() = (host.chatImageName?.invoke() ?: host.apiModel?.invoke()).orEmpty()
    private fun ready(image: Boolean) = if (image) Resident.state == Resident.State.READY && Resident.model == imageId() else ChatRuntime.ready(model?.id)

    private fun startImage(text: String, w: Int, h: Int, id: String, name: String, drawPrompt: String = text): Boolean {
        val launch = host.apiGo ?: return false
        if (host.apiProps?.invoke()?.optString("model") != id) { toast("首页模型已更改，请重新选择"); return false }
        val prior = model?.takeIf { ChatRuntime.ready(it.id) }
        val settings = prior?.let { ChatSettings.read(host,it.id) }
        val resume = settings?.restore == true
        val job=activeSlot
        if (job!=null && resume) restoreAfter=prior.id
        if (settings?.release != false) ChatRuntime.release()
        val ticket = TavernTicket(UUID.randomUUID().toString().replace("-", ""), drawPrompt)
        val task = LocalApi.Task().apply { chat = true; this.ticket = ticket }
        if (role.imgNegative.isNotBlank()) runCatching {
            val base = Advanced.tuning(id)
            task.tuning = Advanced.Tuning(base.sampler, base.scheduler, base.shift, base.cfg, role.imgNegative)
        }
        host.apiTask = task
        val error = runCatching { launch(LocalApi.Req(drawPrompt, w, h, null)) }.getOrElse { it.message ?: "生图启动失败" }
        if (error != null) {
            if (host.apiTask === task) host.apiTask = null
            toast(when {
                error.contains("no model") || error.contains("does not draw") -> "请在首页选择可用的绘图模型"
                error.contains("could not start") -> "当前设备无法启动绘图，请检查模型和芯片支持"
                else -> error
            }); return false
        }
        imageTask = task; stopping = false; status.text = "准备绘图模型…"
        progressCard = null; showProgressCard("准备绘图模型…")
        refresh()
        val roomId = room.id
        thread(name = "chat-drawing", isDaemon = true) {
            while (!task.latch.await(350, TimeUnit.MILLISECONDS)) {
                val snap = ticket.snapshot()
                val stage = when (snap.optString("state")) {
                    "drawing" -> "绘制中"; "decoding" -> "解码中"; "upscaling" -> "正在放大"; "saving" -> "保存中"; else -> ""
                }
                val progress = if (snap.optInt("total") > 0) "  ${snap.optInt("step")} / ${snap.optInt("total")}" else ""
                host.runOnUiThread {
                    if (alive && imageTask === task && !stopping) {
                        val message = if (stage.isEmpty()) host.statusTv.text.toString() else stage + progress
                        status.text = message; progressText?.text = message
                    }
                }
            }
            // MainGenerate releases the latch before the UI clears running. Keep the chat
            // task checked out through that gap so a queued request cannot race the old one.
            if (job != null) {
                val deadline=SystemClock.elapsedRealtime()+5000
                while (host.running && SystemClock.elapsedRealtime()<deadline && !host.isDestroyed) Thread.sleep(5)
            }
            val file = task.file
            val result = if (file != null && file.isFile && task.err == null)
                ChatMessage("assistant", text, file.name, "$name · ${task.w} × ${task.h}") else null
            val saved = job == null && result != null && runCatching { history.add(roomId, result) }.isSuccess
            host.runOnUiThread {
                if (!alive || imageTask !== task) return@runOnUiThread
                val cancelled = stopping
                imageTask = null
                if (job!=null) {
                    if (!cancelled && result==null) toast("配图失败，可单独重试")
                    finishSlot(job,result,cancelled || task.err=="stopped"); return@runOnUiThread
                }
                stopping = false; refresh(); load()
                if (resume && saved && !cancelled && model?.id == prior.id && !ready(false)) {
                    root.post { if (alive && !busy && !host.running && host.apiTask==null && model?.id==prior.id) warm(false) }
                }
                if (result != null && !saved) toast("图片已生成，可在首页查看。聊天记录写入失败，请检查存储空间。")
                if (result == null) {
                    toast(if (task.err == "stopped") "生图已停止" else host.statusTv.text.toString().ifBlank { "生图失败，请检查首页提示" })
                }
            }
        }
        return true
    }

    private fun confirm(prompt: String, edit: Boolean = false, fromComposer: Boolean = false) {
        val props = host.apiProps?.invoke()
        val id = props?.optString("model").orEmpty()
        val localOk = id.isNotBlank() && id != "yue" && imageName().isNotBlank()
        val ic = imageConnection()
        var target = when (room.imageTarget) { "local" -> "local"; "cloud" -> "cloud"; else -> role.imgTarget.ifBlank { "local" } }
        if (target == "cloud" && ic == null) target = "local"
        if (target == "local" && !localOk && ic != null) target = "cloud"
        if (!localOk && ic == null) {
            if (imageName().isBlank() && (id.isBlank() || id == "yue")) { toast("请先在首页选择已安装的绘图模型，或在连接管理中添加云端生图连接"); pickImage() }
            else toast("请先选择生图模型")
            return
        }
        sheet("确认生图") { d ->
            val input = editor("描述你想画的内容", 7).apply {
                background = glass(17); minLines = 4; padded(this, 13); setText(prompt); setSelection(text.length)
            }
            place(label("画面描述", 14, muted), top = 12); place(input, top = 7)
            if (role.imgPrefix.isNotBlank()) place(label("角色画风前缀：" + role.imgPrefix, 12, muted), top = 8)
            var index = ratio.coerceIn(0, host.RATIOS.size)
            val dims = listOf(Triple("首页", props?.optInt("width") ?: 1024, props?.optInt("height") ?: 1024)) + host.RATIOS
            val info = label("", 13, muted)
            fun selectedDims(): Pair<Int, Int> {
                val roleSize = roleDims()
                if (role.imgW > 0 && role.imgH > 0) return roleSize
                if (target == "cloud") return dims[index].second to dims[index].third
                return if (index == 0) (dims[0].second to dims[0].third) else host.sizeOf(id.ifBlank { "krea" }, index - 1)
            }
            fun updateInfo() {
                if (target == "cloud") {
                    val c = ic ?: return
                    val (w, h) = selectedDims()
                    info.text = "云端生图 · ${c.name.ifBlank { c.model }} · ${c.model} · ${ChatCloudImage.sizeFor(w, h)}" + (refImage?.let { "\n参考图：${it.name}" } ?: "")
                } else {
                    val (width, height) = selectedDims()
                    val upscale = host.kxxy().automatic(false, false) { host.chip?.let { host.models.has("upscale", it) } == true }
                    info.text = "${imageName()} · ${props?.optInt("steps") ?: ""} 步 · 1 张 · 随机种子" + (if (upscale) " · 固定放大 ×2" else "") + "\n绘图尺寸  ${width} × ${height}  ·  沿用首页绘图设置"
                }
            }
            val targets = row()
            fun renderTargets() {
                targets.removeAllViews()
                fun option(value: String, title: String) {
                    targets.place(action(title, target == value) { target = value; renderTargets(); updateInfo() }, 0, wrap, 1f, gap = 4)
                }
                if (localOk) option("local", "本地")
                if (ic != null) option("cloud", "云端")
            }
            renderTargets(); place(targets, top = 12)
            if (role.imgW > 0 && role.imgH > 0) place(caption("已使用角色指定尺寸"), top = 12)
            else place(host.scrollChips(dims.map { it.first }, index, 14f) { i -> index = i; updateInfo() }.first, top = 12)
            place(info, top = 10)
            updateInfo()
            place(action("确认生成", true) {
                if (!available()) return@action
                val text = input.text.toString().trim()
                if (text.isBlank()) { input.error = "请填写画面描述"; return@action }
                val styled = applyStyle(text)
                if (target == "cloud" && ic != null) {
                    val dimsPair = selectedDims()
                    ratio = index; prefs.edit().putInt("chat_ratio", index).apply(); d.dismiss()
                    if (fromComposer) composer.setText("")
                    startCloudImage(ic, text, styled, dimsPair)
                } else {
                    val (w, h) = if (index == 0 && (role.imgW <= 0 || role.imgH <= 0)) 0 to 0 else selectedDims()
                    if (startImage(text, w, h, id, imageName(), styled)) {
                        ratio = index; prefs.edit().putInt("chat_ratio", index).apply(); d.dismiss()
                        if (fromComposer) composer.setText("")
                    }
                }
            }, top = 18)
            if (edit) input.requestFocus()
        }
    }

    // ------------------------------------------------------------------ picture card
    private inner class PictureCard(val image: ImageView, details: String) : LinearLayout(host) {
        private val hint = details.substringAfterLast(" · ").split(" × ")
        private val hintWidth = hint.first().toIntOrNull()?.takeIf { it > 0 } ?: 1
        private val hintHeight = hint.last().toIntOrNull()?.takeIf { it > 0 } ?: 1
        init { orientation = VERTICAL }

        override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
            val drawable = image.drawable?.takeIf { it.intrinsicWidth > 0 && it.intrinsicHeight > 0 }
            val fixed=ratioSize(displayRatio)
            val sourceWidth = fixed?.first ?: drawable?.intrinsicWidth ?: hintWidth
            val sourceHeight = fixed?.second ?: drawable?.intrinsicHeight ?: hintHeight
            val inset = paddingLeft + paddingRight
            val available = (MeasureSpec.getSize(widthMeasureSpec) - inset).coerceIn(1, dp(420))
            val scale = minOf(available.toDouble() / sourceWidth, dp(460).toDouble() / sourceHeight)
            val w = (sourceWidth * scale).roundToInt().coerceAtLeast(1)
            val h = (sourceHeight * scale).roundToInt().coerceAtLeast(1)
            image.layoutParams.width = w
            image.layoutParams.height = h
            super.onMeasure(MeasureSpec.makeMeasureSpec(w,MeasureSpec.EXACTLY),heightMeasureSpec)
        }
    }

    private fun picture(threadView: LinearLayout,m: ChatMessage,key: Slot?=null) {
        val f=File(Pictures.dir(host),m.image)
        fun menu() {
            if (!available()) return
            sheet("图片") { d ->
                if (f.isFile) place(action(if(f.name in Pictures.saved(host)) "已保存" else "保存") {
                    d.dismiss()
                    if (f.name in Pictures.saved(host)) toast("图片已保存")
                    else host.exportPictures(listOf(f)) { if (alive && !busy) load(pageIndex) }
                },top=10)
                place(action("描述") {
                    sheet("画面描述") { desc ->
                        place(label(m.text).apply { setTextIsSelectable(true) },top=8)
                        place(action("复制描述") { copyText(m.text); desc.dismiss() },top=10)
                    }
                },top=6)
                place(action("再画") { d.dismiss(); confirm(m.text) },top=6)
                place(action("改描述") { d.dismiss(); confirm(m.text,edit=true) },top=6)
                if(f.isFile) place(action("参考图") {
                    d.dismiss(); refImage=f; refreshRef(); toast("已设为参考图，下次云端生图会带上它")
                },top=6)
                place(action("多选") { d.dismiss(); startSelection(m.id) },top=6)
                place(action("从对话中移除") {
                    if(key==null) deleteMessages(setOf(m.id)) else { removeSlot(key); d.dismiss(); load(pageIndex) }
                },top=6)
            }
        }
        if (!f.isFile) {
            threadView.place(action("原图已移出缓存 · 查看描述或重画") { menu() }.apply {
                setOnLongClickListener { menu(); true }
            },wrap,top=8); return
        }
        val image=ImageView(host).apply {
            scaleType=if(displayRatio==0) ImageView.ScaleType.FIT_CENTER else ImageView.ScaleType.CENTER_CROP
            background=android.graphics.drawable.GradientDrawable().apply { cornerRadius=dp(17).toFloat(); setColor(0x08808080) }
            clipToOutline=true; contentDescription="查看大图"
            setOnClickListener { zoom(f) }; setOnLongClickListener { menu(); true }
        }
        threadView.place(PictureCard(image,m.details).apply { place(image,wrap,wrap) },wrap,top=8)
        thumbnails(image,f)
    }

    private val loader = java.util.concurrent.Executors.newSingleThreadExecutor()
    @Volatile private var revision = 0
    private fun decode(f: File, maxSide: Int): android.graphics.Bitmap? {
        val opts = android.graphics.BitmapFactory.Options().apply { inJustDecodeBounds = true }
        android.graphics.BitmapFactory.decodeFile(f.path, opts)
        var sample = 1
        while (maxOf(opts.outWidth, opts.outHeight) / sample > maxSide) sample *= 2
        opts.inSampleSize = sample; opts.inJustDecodeBounds = false
        return runCatching { android.graphics.BitmapFactory.decodeFile(f.path, opts) }.getOrNull()
    }
    private fun thumbnails(view: ImageView, f: File) {
        val expected = revision
        loader.execute {
            if (revision != expected || Thread.interrupted()) return@execute
            val b = decode(f, 720)
            host.runOnUiThread {
                if (!alive || expected != revision || !view.isAttachedToWindow) return@runOnUiThread
                val follow = !scroller.canScrollVertically(1)
                view.setImageBitmap(b)
                if (follow && view.isLayoutRequested) latest()
            }
        }
    }
    private fun zoom(f: File) {
        overlay?.dismiss()
        val d = dialog(); overlay = d
        val rootView = FrameLayout(host).apply { setBackgroundColor(Color.BLACK) }
        val zoom = ZoomView(host) {}.apply { onTap = { d.dismiss() } }
        rootView.addView(zoom, FrameLayout.LayoutParams(full, full))
        rootView.addView(icon(Glyph.CLOSE, "关闭") { d.dismiss() }, FrameLayout.LayoutParams(dp(46), dp(46), Gravity.TOP or Gravity.END))
        display(d, rootView)
        loader.execute {
            val image = decode(f, 3072)
            host.runOnUiThread { if (alive && d.isShowing) { if (image != null) zoom.show(image) else { d.dismiss(); toast("图片无法读取") } } }
        }
    }

    // ------------------------------------------------------------------ sheets: sessions, role, settings, more
    private fun drawer() {
        if (!available()) return
        val items = history.rooms()
        val bar=row()
        sheet("会话",bar) { d ->
            var picking: Selection<String>? = null
            val rows = col()
            val controls = col()
            fun remove(ids: Set<String>) {
                val current=room.id in ids
                val title=if (ids.size==1) "删除这段对话？" else "删除 ${ids.size} 段对话？"
                val name=if (ids.size==1) "「" + items.first { it.id in ids }.title + "」\n" else ""
                confirmDelete(title,name + (if (current) "包含当前会话。" else "") +
                    "所选会话及全部消息将从本机删除，无法恢复。模型和图片文件会保留。", {
                    history.deleteRooms(ids)
                }) {
                    d.dismiss()
                    if (current) selectRoom(history.rooms().firstOrNull()?.id ?: ChatHistory.newRoom())
                    else drawer()
                    toast("已删除 ${ids.size} 段对话")
                }
            }
            val marks=mutableMapOf<String,TextView>()
            val trash=mutableListOf<View>()
            lateinit var normalMode: () -> Unit
            fun pick(first: String?) {
                picking=Selection(items.mapTo(linkedSetOf()) { it.id },bar,{ normalMode() },::remove).also { active ->
                    for ((id,mark) in marks) { showIf(mark,true); active.bind(id,mark) }
                    if (first!=null) active.toggle(first)
                }
                trash.forEach { showIf(it,false) }
                showIf(controls,false)
            }
            normalMode = {
                picking=null; bar.removeAllViews()
                bar.place(action("＋ 新建对话",true) { d.dismiss(); selectRoom(ChatHistory.newRoom()) },0,wrap,1f)
                if (items.isNotEmpty()) bar.place(action("多选") { pick(null) },wrap,gap=8)
                marks.values.forEach { mark ->
                    showIf(mark,false)
                    (mark.parent as View).apply { isSelected=false; stateDescription=null; background=null }
                }
                trash.forEach { showIf(it,true) }
                showIf(controls,true)
            }
            if (items.isEmpty()) place(label("还没有对话记录", 13, muted), top = 10)
            items.forEach { r ->
                rows.place(row().apply {
                    val mark=checkMark(); marks[r.id]=mark
                    place(mark,dp(26),dp(26))
                    place(col().apply {
                        val roleName = history.role(r.roleId)?.name
                        place(label((if (!roleName.isNullOrBlank()) "[$roleName] " else "") + r.title, 15, ink, true).apply { maxLines = 2 })
                        place(label((if (r.id==room.id) "当前 · " else "") + date(r.time) + "  ·  " + ChatDrawRules.modeLabel(r.drawMode), 12, muted), top = 2)
                    },0,wrap,1f,gap=8)
                    val button=icon(Glyph.TRASH,"删除对话") { remove(setOf(r.id)) }
                    trash.add(button); place(button,dp(44),dp(44),gap=7)
                    minimumHeight=dp(52); isFocusable=true
                    setOnClickListener {
                        val active=picking
                        if (active==null) { d.dismiss(); selectRoom(r.id) } else active.toggle(r.id)
                    }
                    setOnLongClickListener { picking?.toggle(r.id) ?: pick(r.id); true }
                },top=5)
            }
            normalMode()
            place(rows)
            place(controls)
            with(controls) {
                place(label("管理", 14, muted, true), top = 16)
                place(row().apply {
                    place(action("模型管理") { d.dismiss(); manage() }, 0, wrap, 1f)
                    place(action("连接管理") { d.dismiss(); cloudModels() }, 0, wrap, 1f, gap = 6)
                }, full, top = 8)
                place(row().apply {
                    place(action("角色管理") { d.dismiss(); ChatRoleUi(host, history) { bind(); refresh() }.openRoles() }, 0, wrap, 1f)
                    place(action("人设 / 场景") { d.dismiss(); ChatRoleUi(host, history) { bind(); refresh() }.openRoles() }, 0, wrap, 1f, gap = 6)
                }, full, top = 6)
            }
        }
    }

    private fun selectRoom(id: String) {
        val existing = history.room(id)
        val mode = history.kv("draw_mode", ChatDrawRules.OFF).takeIf { ChatDrawRules.valid(it) } ?: ChatDrawRules.OFF
        room = existing ?: Room(id, "新对话", System.currentTimeMillis(), roleId = ChatHistory.BUILTIN_ROLE, drawMode = mode)
        prefs.edit().putString(ROOM, room.id).apply()
        composer.setText(""); refImage = null
        closeDock(); bind(); refresh(); load()
    }

    private fun roleMenu() {
        if (!available()) return
        sheet("角色") { d ->
            place(label("切换角色", 14, muted, true), top = 10)
            history.roles().forEach { r ->
                place(action((if (r.id == role.id) "✓  " else "    ") + r.name + if (r.builtin) "（内置）" else "") {
                    d.dismiss(); updateRoom { it.copy(roleId = r.id) }
                }, top = 8)
            }
            val ui = { ChatRoleUi(host, history) { bind(); refresh() } }
            place(action("编辑当前角色…") { d.dismiss(); ui().editRole(role) }, top = 12)
            place(action("新建角色…") { d.dismiss(); ui().editRole(null) }, top = 8)
            place(action("更多管理…") { d.dismiss(); ui().openRoles() }, top = 8)
            place(action("会话设置…") { d.dismiss(); sessionSheet() }, top = 12)
        }
    }

    private fun moreMenu() {
        if (!available()) return
        val roleUi = { ChatRoleUi(host, history) { bind(); refresh() } }
        sheet("更多") { d ->
            place(action("模型管理") { d.dismiss(); manage() }, top = 12)
            place(action("对话字号") { d.dismiss(); fontSheet() }, top = 8)
            place(action("图片比例") { d.dismiss(); displaySheet() },top=8)
            if (messages.isNotEmpty()) place(action("多选消息") { d.dismiss(); startSelection() },top=8)
            place(action("连接管理") { d.dismiss(); cloudModels() }, top = 8)
            place(action("角色管理") { d.dismiss(); roleUi().openRoles() }, top = 8)
            place(action("用户人设") { d.dismiss(); roleUi().openPersonas() }, top = 8)
            place(action("场景设定") { d.dismiss(); roleUi().openScenes() }, top = 8)
            place(action("新建对话") { d.dismiss(); selectRoom(ChatHistory.newRoom()) }, top = 12)
        }
    }

    private fun fontSheet() {
        sheet("对话字号") { d ->
            place(caption("正文、开场白和输入框会一起调整，跟随系统字体缩放。"),top=10)
            for ((size,name) in listOf(13 to "小",14 to "标准",16 to "大",18 to "特大")) {
                place(action((if (bodySp==size) "✓  " else "")+name+"  ·  今天想聊点什么？",bodySp==size) {
                    bodySp=size; composer.textSize=size.toFloat()
                    prefs.edit().putInt("chat_body_sp",size).apply()
                    d.dismiss(); load(pageIndex)
                }.apply { textSize=size.toFloat(); contentDescription="字号"+size },top=9)
            }
        }
    }

    private fun sessionSheet() {
        if (!available()) return
        sheet("会话设置") { d ->
            place(action("角色：${role.name} ›") { d.dismiss(); roleMenu() }, top = 12)
            place(action("用户人设：" + (persona?.name?.ifBlank { "未命名" } ?: "未设置") + " ›") { d.dismiss(); pickPersona() }, top = 8)
            place(action("场景设定：" + (scene?.name?.ifBlank { "未命名" } ?: "未绑定") + " ›") { d.dismiss(); pickScene() }, top = 8)
            val tempField = field("温度覆盖（留空跟随连接，0–2）", room.temp?.toString() ?: "")
            place(caption("温度"), top = 12); place(tempField, top = 6)
            place(row().apply {
                place(action("应用温度") {
                    val t = tempField.text.toString().trim().toDoubleOrNull()?.coerceIn(0.0, 2.0)
                    updateRoom { it.copy(temp = t) }; d.dismiss(); sessionSheet()
                }, 0, wrap, 1f)
                place(action("清除") { updateRoom { it.copy(temp = null) }; d.dismiss(); sessionSheet() }, 0, wrap, 1f, gap = 6)
            }, full, top = 8)
            place(label("上下文窗口跟随连接设置；角色、人设与场景设定始终保留在提示词中。", 12, muted), top = 12)
        }
    }

    private fun pickPersona() {
        val list = history.personas()
        sheet("用户人设") { d ->
            place(action((if (room.personaId == "") "✓  " else "    ") + "跟随默认") { updateRoom { it.copy(personaId = "") }; d.dismiss() }, top = 12)
            place(action((if (room.personaId == "none") "✓  " else "    ") + "不使用人设") { updateRoom { it.copy(personaId = "none") }; d.dismiss() }, top = 8)
            list.forEach { p ->
                place(action((if (room.personaId == p.id) "✓  " else "    ") + p.name.ifBlank { "未命名" } + if (p.isDefault) "（默认）" else "") {
                    updateRoom { it.copy(personaId = p.id) }; d.dismiss()
                }, top = 8)
            }
            place(action("管理人设…") { d.dismiss(); ChatRoleUi(host, history) { bind(); refresh() }.openPersonas() }, top = 12)
        }
    }

    private fun pickScene() {
        val list = history.scenes()
        sheet("场景设定") { d ->
            place(action((if (room.sceneId == "") "✓  " else "    ") + "跟随角色 / 不绑定") { updateRoom { it.copy(sceneId = "") }; d.dismiss() }, top = 12)
            place(action((if (room.sceneId == "none") "✓  " else "    ") + "不使用场景") { updateRoom { it.copy(sceneId = "none") }; d.dismiss() }, top = 8)
            list.forEach { s ->
                place(action((if (room.sceneId == s.id) "✓  " else "    ") + s.name.ifBlank { "未命名场景" }) {
                    updateRoom { it.copy(sceneId = s.id) }; d.dismiss()
                }, top = 8)
            }
            place(action("管理场景…") { d.dismiss(); ChatRoleUi(host, history) { bind(); refresh() }.openScenes() }, top = 12)
        }
    }

    // ------------------------------------------------------------------ models & warming (kept from local chat)
    private fun readyState() = if (conn != null) "云端" else if (ready(false)) "已就绪" else "未加载"

    private fun managedRow(image: Boolean): View = col().apply {
        var last = ""
        val update = object : Runnable {
            override fun run() {
                if (!alive) return
                val key = "${ready(image)}|${Resident.state}|${Resident.model}"
                if (last != key) { last = key; removeAllViews(); place(engineRow(image)) }
                if (isAttachedToWindow) postDelayed(this, 750)
            }
        }
        update.run()
        addOnAttachStateChangeListener(object : View.OnAttachStateChangeListener {
            override fun onViewAttachedToWindow(v: View) { update.run() }
            override fun onViewDetachedFromWindow(v: View) { removeCallbacks(update) }
        })
    }
    private fun engineRow(image: Boolean): View = row().apply {
        val title = if (image) "生图" else "对话"
        val name = if (image) imageName().ifBlank { "选择生图模型" } else model?.title?.substringBefore("-Base")?.replace('-', ' ') ?: "选择对话模型"
        val hot = ready(image); val loading = warming == image
        val cache = image && Resident.state == Resident.State.TEXT && Resident.model == imageId()
        val state = when {
            loading -> if (stopping) "取消中" else "预热中"
            image && imageTask != null -> "绘制中"
            !image && operation != null && warming == null -> if (polishing) "优化中" else "处理中"
            hot && !image -> ChatRuntime.reports[model?.id]?.backend ?: "已就绪"
            hot -> if (image && imageId() == "sdxl") "编码已就绪" else "已就绪"
            cache -> "有缓存"
            image && Resident.state == Resident.State.RELEASING -> "释放中"
            else -> "未加载"
        }
        val verb = when { loading -> "取消"; hot -> "释放"; else -> "预热" }
        place(symbol(if (image) Glyph.IMAGE else Glyph.CHAT), dp(21), dp(21))
        place(label(name, 14, bold = true).apply {
            single(this); minHeight = dp(46); gravity = Gravity.CENTER_VERTICAL
            contentDescription = title + "模型 " + name
            setOnClickListener { if (available()) { if (image) pickImage() else models() } }
        }, 0, wrap, 1f, gap = 8)
        place(label("●  $state", 12, if (hot) readyColor else muted), wrap, gap = 5)
        place(action(verb, !loading && !hot) {
            when {
                loading -> stop()
                !available() -> Unit
                hot -> release(image)
                else -> warm(image)
            }
        }.apply {
            contentDescription = verb + title + "模型"; minHeight = dp(38); padded(this, 13, 6); textSize = 13f
            isEnabled = !busy || loading && !stopping; alpha = if (isEnabled) 1f else .55f
        }, wrap, gap = 9)
    }
    private fun pickImage() {
        overlay?.dismiss()
        host.chatPickImage?.invoke { if (alive) { if (cloudTarget()) updateRoom { it.copy(imageTarget = "local") }; manage() } } ?: toast("请先在首页选择已安装的生图模型")
    }
    private fun release(image: Boolean) { if (image) Resident.release() else ChatRuntime.release() }

    private fun manage() {
        if (!available()) return
        sheet("模型管理") { d ->
            place(row().apply {
                place(action("本地模型", true) {}.apply { isSelected = true }, 0, wrap, 1f)
                place(action("云端模型") { d.dismiss(); cloudModels() }, 0, wrap, 1f, gap = 8)
            }, top = 10)
            place(caption("对话 · " + engineSummary() + "\n生图 · " + if (cloudTarget()) "云端 · " + (imageConnection()?.model ?: "未选择") else "本地 · " + imageName().ifBlank { "未选择" }), top = 10)
            for (image in listOf(false, true)) {
                val keep = if (image) ResidentOptions.ON else ChatRuntime.KEEP
                val auto = if (image) ChatRuntime.IMAGE_AUTO else ChatRuntime.AUTO
                val title = if (image) "生图模型" else "对话模型"
                place(col().apply {
                    background = glass(22); padded(this, 12, 8)
                    place(label(title, 14, muted, true)); place(managedRow(image), top = 3)
                    val local = model?.takeUnless { image }
                    fun saved() = local?.let { ChatSettings.read(host,it.id) }
                    place(glassSwitch("模型常驻", saved()?.keep ?: prefs.getBoolean(keep, !image)) { on ->
                        if (local!=null) saved()?.copy(keep=on)?.save(host,local.id) else prefs.edit().putBoolean(keep,on).apply()
                        if (!on) release(image)
                    }.apply { contentDescription = title + "常驻" })
                    place(glassSwitch("进入对话时自动预热",saved()?.auto ?: prefs.getBoolean(auto,false)) { on ->
                        if (local!=null) saved()?.copy(auto=on)?.save(host,local.id) else prefs.edit().putBoolean(auto,on).apply()
                    }.apply { contentDescription = title + "自动预热" })
                    if (local != null) place(row().apply {
                        place(action("推理设备与模型设置  ›") { settings(local) },0,wrap,1f)
                        place(action("删除模型") { deleteModel(local,::manage) }.apply {
                            setTextColor(danger); contentDescription = "删除模型 " + local.title
                        },wrap,gap=6)
                    },top=4)
                }, top = 12)
            }
            place(action("切换或导入 GGUF 模型") { d.dismiss(); models() }, top = 12)
            place(action("释放全部模型") { d.dismiss(); release(false); release(true) }, top = 8)
            place(caption("点模型名可切换。每个文字模型独立设置设备与释放时间，生图常驻与首页同步。" +
                if (imageId() == "sdxl") " SDXL 只预热文字编码器。" else ""), top = 10)
        }
    }

    private fun autoWarm() {
        if (host.running || host.apiTask != null || host.exporting) return
        fun image() { if (prefs.getBoolean(ChatRuntime.IMAGE_AUTO, false) && imageName().isNotBlank() && !ready(true)) warm(true) }
        if (conn == null && model?.let { ChatSettings.read(host,it.id).auto } == true && !ready(false)) warm(false, ::image) else image()
    }

    private fun warm(image: Boolean, next: () -> Unit = {}) {
        if (!available()) return
        overlay?.dismiss()
        val m = model
        if (!image && m == null) return models()
        val job = if (image) {
            val props = host.apiProps?.invoke()
            val id = imageId()
            if (props == null || imageName().isBlank() || id.isBlank() || id == "yue") return pickImage()
            val (w, h) = if (ratio == 0) props.optInt("width") to props.optInt("height") else host.sizeOf(id, ratio - 1)
            MainActivity.Job(host.withFixed(id, composer.text.toString().trim()), props.optInt("steps"), null, w, h, id, host.loraList(id))
        } else null
        warming = image
        work(if (image) "正在预热生图模型…" else "正在预热对话模型…", { run ->
            if (job != null) host.warmChatImage(job, run) else run.warm(host, requireNotNull(m))
        }) {
            if (!image && m!=null) ChatRuntime.reports[m.id]?.let { toast("已就绪 · "+it.backend+if (it.fallback.isNotEmpty()) "（已回退，详情见模型设置）" else "") }
            next()
        }
    }

    // ------------------------------------------------------------------ shared work runner
    private fun <T> work(label: String, task: (ChatRun) -> T, recover: (() -> Unit)? = null, done: (T) -> Unit) {
        val run = ChatRun(); operation = run; stopping = false; status.text = label; refresh()
        Resident.submit {
            val result = runCatching { run.checkActive(); task(run) }
            host.runOnUiThread {
                if (!alive || operation !== run) return@runOnUiThread
                val wasPolishing = polishing
                operation = null; warming = null; polishing = false
                if (stopping) { stopping=false; activeSlot=null; refresh(); load(); return@runOnUiThread }
                if (result.isFailure) { clearStream(); load() }
                refresh()
                result.onSuccess { if (!stopping) done(it) else load() }.onFailure {
                    load(); recover?.invoke()
                    if (!stopping && it is ChatEngineError) {
                        sheet(if (it.probe) "模型试加载失败" else if (wasPolishing) "提示词优化失败" else "本地推理失败") { _ ->
                            place(label(it.message.orEmpty(), 15).apply { setTextIsSelectable(true) }, top = 14)
                        }
                    } else if (!stopping) toast(it.message ?: "本地处理失败，请检查文件和可用内存")
                }
            }
        }
    }

    fun importModel(uri: Uri) {
        if (!available()) return
        work("正在导入…", { run ->
            ChatFiles.import(host, uri, run) { message -> host.runOnUiThread { if (alive && operation === run && !stopping) status.text = message } }
        }) { chooseModel(it); toast("已导入并选择 ${it.title}") }
    }

    private val danger = if (Look.light) 0xffba2237.toInt() else 0xffffa8b0.toInt()

    // Keep the underlying sheet, its scroll position and its selection intact on cancellation.
    private fun confirmDelete(title: String, detail: String, remove: () -> Unit, done: () -> Unit) {
        if (!available() || deleteDialog?.isShowing == true) return
        val ask = dialog()
        deleteDialog = ask
        val shade = FrameLayout(host).apply {
            setBackgroundColor(0x66091126)
            setOnClickListener { if (!deleting) ask.dismiss() }
        }
        val body = col().apply {
            background = glass(26,sheet=true); isClickable = true; padded(this,18,18)
            place(label(title,18,bold=true))
            place(label(detail,14,muted),top=12)
            val cancel = action("取消") { ask.dismiss() }
            val confirm = action("确认删除") {}.apply { setTextColor(danger) }
            confirm.setOnClickListener {
                if (!available()) return@setOnClickListener
                deleting = true; ask.setCancelable(false)
                cancel.isEnabled=false; confirm.isEnabled=false; confirm.text="正在删除…"
                Resident.submit {
                    val result = runCatching(remove)
                    host.runOnUiThread {
                        deleting = false
                        if (!alive) return@runOnUiThread
                        ask.dismiss()
                        result.onSuccess { done() }.onFailure { toast("删除失败，请检查存储空间后重试") }
                    }
                }
            }
            place(row().apply {
                place(cancel,0,wrap,1f); place(confirm,0,wrap,1f,gap=8)
            },top=16)
        }
        shade.addView(ScrollView(host).apply { addView(body) },FrameLayout.LayoutParams(full,wrap,Gravity.BOTTOM))
        ask.setOnDismissListener { if (deleteDialog === ask) deleteDialog=null }
        display(ask,shade,true)
    }

    private fun deleteIcon(m: ChatModel, reopen: () -> Unit) = icon(Glyph.TRASH,"删除模型 "+m.title) { deleteModel(m,reopen) }

    private fun deleteModel(m: ChatModel, reopen: () -> Unit) {
        confirmDelete("删除对话模型？",m.name + "  ·  " + m.size +
            "\n\n仅删除应用内的模型副本和它的设置，保留手机中的原文件、对话记录和云端连接。", {
            ChatFiles.deleteCopy(host,m)
            if (prefs.getString(MODEL,null)==m.id) prefs.edit().remove(MODEL).apply()
        }) {
            if (model?.id==m.id) model=null
            refresh(); load(pageIndex); reopen(); toast("已删除本地模型副本")
        }
    }

    private fun tuningIcon(m: ChatModel) = icon(Glyph.TUNE,"设置模型 "+m.title) { settings(m) }

    private fun settings(m: ChatModel) {
        if (!available()) return
        overlay?.dismiss(); closeDock()
        work("读取模型信息…", { ChatFiles.inspect(m) }) { inspected ->
            if (model?.id==m.id) model=inspected
            settingsUi = ChatSettingsUi(host,inspected) { cfg,reload,test ->
                cfg.save(host,m.id)
                if (test) {
                    val selected = model?.id==m.id
                    work("正在测速 · "+cfg.engine.device+"…", { run ->
                        run.benchmark(host,inspected,if (selected) cfg else cfg.copy(keep=false))
                    }) { report ->
                        sheet("本机测速") { d ->
                            place(label(report.summary(),15,bold=true),top=16)
                            place(caption("固定中文提示 · 最多 64 token · 首字不含模型加载时间。测速不写入对话。"),top=10)
                            place(action("返回模型设置",true) { d.dismiss(); settings(inspected) },top=14)
                        }
                    }
                } else if (reload) warm(false)
                else {
                    if (!cfg.keep && ChatRuntime.ready(m.id)) ChatRuntime.release()
                    toast("已保存此模型的设置")
                }
            }.also { it.open() }
        }
    }

    private fun models() {
        if (!available()) return
        sheet("对话模型") { d ->
            ChatFiles.list(host).forEach { m ->
                place(row().apply {
                    place(action((if (m.id == model?.id && conn == null) "✓  " else "") + m.name + "\n" + m.format.name + " · " + m.size) {
                        d.dismiss(); chooseModel(m)
                    }.apply { gravity = Gravity.START or Gravity.CENTER_VERTICAL }, 0, wrap, 1f)
                    place(tuningIcon(m),dp(44),dp(44),gap=6)
                    place(deleteIcon(m,::models),dp(44),dp(44),gap=4)
                }, top = 10)
            }
            place(action("＋ 导入本地模型", true) {
                d.dismiss()
                val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply { addCategory(Intent.CATEGORY_OPENABLE); type = "*/*" }
                runCatching { host.startActivityForResult(intent, PICK) }.onFailure { toast("请先启用系统文件选择器") }
            }, top = 16)
            place(action("＋ 添加云端连接（OpenAI / Gemini / Claude）") {
                d.dismiss(); cloudModels()
            }, top = 10)
            if (model != null) place(action("取消选择当前本地模型") { d.dismiss(); chooseModel(null) }, top = 10)
            place(label("选择可信来源的单文件 GGUF 指令模型，建议从 1.5B 至 3B 的 Q4 量化版开始。导入会在应用内保存一份副本。可在模型管理中设置预热与常驻。", 13, muted), top = 16)
        }
    }

    private fun polishPrompt() {
        if (!available()) return
        val m = model
        if (m == null) { if (conn != null) { toast("优化提示词使用本地 GGUF 模型，请先选择本地模型"); return }; models(); return }
        val source = composer.text.toString()
        val prev = history.allMessages(room.id)
        if (source.isBlank() && prev.isEmpty()) { toast("先写下想画的内容，或聊聊你的想法"); return }
        val input = source.trim().ifEmpty { "根据上面的对话整理画面描述" }
        val keep = ChatSettings.read(host,m.id).keep
        polishing = true
        work("正在整理画面描述…", { run -> run.complete(host, m, prev, input, draw = true, keep = keep) }) { text ->
            fun fill() { composer.setText(text); composer.setSelection(composer.length()) }
            if (source == composer.text.toString()) { fill(); toast("已填入提示词，仍可修改") }
            else sheet("优化后的提示词") { d ->
                place(label(text).apply { setTextIsSelectable(true) }, top = 12)
                place(action("替换当前输入", true) { fill(); d.dismiss() }, top = 14)
            }
        }
    }
}
