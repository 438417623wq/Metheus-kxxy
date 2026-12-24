package dev.kroma.open

import android.app.Dialog
import android.text.Editable
import android.text.TextWatcher
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.widget.*
import org.json.JSONObject
import kotlin.concurrent.thread

internal class ChatConnUi(
    host: MainActivity,
    private val db: ChatHistory,
    private val active: (Connection) -> Boolean,
    private val local: () -> Unit,
    private val changed: (Connection?) -> Unit
) : ChatForm(host) {
    private var picker: Dialog? = null
    fun close() { picker?.dismiss(); overlay?.dismiss() }

    fun open() {
        val all = db.connections()
        sheet("模型管理") { d ->
            place(row().apply {
                place(action("本地模型") { d.dismiss(); local() }, 0, wrap, 1f)
                place(action("云端模型", true) {}.apply { isSelected = true }, 0, wrap, 1f, gap = 8)
            }, top = 10)
            place(caption("先添加连接，再拉取或手填模型。云端无需预热。"), top = 12)
            for (image in listOf(false, true)) {
                val group = all.filter { ConnKind.isImage(it.kind) == image }
                val title = if (image) "生图" else "对话"
                place(row().apply {
                    place(label(title + "模型 · " + group.size, 16, bold = true), 0, wrap, 1f)
                    place(action("＋ 新建" + title + "连接") { edit(null, image) }, wrap, gap = 6)
                }, top = 16)
                if (group.isEmpty()) place(caption(if (image) "支持 OpenAI 兼容生图接口" else "支持 OpenAI 兼容、Gemini 和 Claude"), top = 6)
                for (c in group) place(card(c, d), top = 8)
            }
            place(caption("使用云端模型时，相关消息或生图描述会发送至所选服务。请确认服务可信。"), top = 16)
        }
    }

    private fun card(c: Connection, d: Dialog) = col().apply {
        val selected = c.enabled && active(c)
        background = glass(20); padded(this, 12, 10)
        place(row().apply {
            place(col().apply {
                place(label(c.name.ifBlank { c.model }, 16, bold = true))
                place(label(ConnKind.label(c.kind) + when { !c.enabled -> " · 已停用"; selected -> " · 使用中"; else -> "" }, 13, if (selected) readyColor else muted), top = 3)
            }, 0, wrap, 1f)
            place(icon(Glyph.TRASH, "删除连接") {
                sheet("删除连接？") { ask ->
                    place(label("将删除「" + c.name + "」及其密钥。已保存的对话和图片会保留。", 14, muted), top = 10)
                    place(action("确认删除", true) { db.deleteConnection(c.id); changed(null); ask.dismiss(); open() }, top = 14)
                    place(action("取消") { open() }, top = 8)
                }
            }, dp(44), dp(44), gap = 4)
        })
        place(label(c.model.ifBlank { "尚未指定模型" }, 14), top = 7)
        place(row().apply {
            place(action("编辑") { edit(c, ConnKind.isImage(c.kind)) }, 0, wrap, 1f)
            place(action("拉取模型") { edit(c, ConnKind.isImage(c.kind), true) }, 0, wrap, 1f, gap = 5)
            if (c.enabled && c.model.isNotBlank()) place(action(if (selected) "使用中" else "使用", !selected) {
                if (!selected) { changed(c); d.dismiss() }
            }.apply { isEnabled = !selected }, 0, wrap, 1f, gap = 5)
        }, top = 10)
    }

    private fun edit(existing: Connection?, image: Boolean, fetchNow: Boolean = false) {
        var kind = existing?.kind ?: if (image) ConnKind.IMAGE else ConnKind.OPENAI
        val c = existing ?: Connection(kind = kind, baseUrl = ChatApi.defaultBase(kind))
        var pull: (() -> Unit)? = null
        sheet((if (existing == null) "新建" else "编辑") + (if (image) "生图连接" else "对话连接")) { d ->
            var testing: ChatCall? = null
            d.setOnDismissListener { testing?.cancel() }
            d.setOnCancelListener { if (!host.isDestroyed && !host.isFinishing) open() }
            val base = field("https://…", c.baseUrl)
            val key = field(if (c.apiKey.isBlank()) "API Key（按需填写）" else "已保存，留空沿用", password = true)
            val model = field("选择或手填模型 ID", c.model)
            val name = field("留空使用模型 ID", c.name)
            val ctx = field("上下文窗口", c.ctxWindow.toString(), numeric = true)
            val max = field("最大输出", c.maxTokens.toString(), numeric = true)
            val temp = field("温度", c.temperature.toString())
            val headers = field("可选，JSON 对象", c.headers, multiline = true)
            val result = label("", 13, muted).apply { visibility = View.GONE }
            fun status(msg: String) { result.text = msg; result.visibility = if (msg.isEmpty()) View.GONE else View.VISIBLE }
            var enabled = c.enabled
            var clear = false
            if (existing == null && !image) {
                val protocols = row()
                val drafts = mutableMapOf<String, List<String>>()
                val fields = listOf(base, key, model, headers)
                fun render() {
                    protocols.removeAllViews()
                    for (k in listOf(ConnKind.OPENAI, ConnKind.GEMINI, ConnKind.CLAUDE)) {
                        protocols.place(action(if (k == ConnKind.OPENAI) "OpenAI" else ConnKind.label(k), k == kind) {
                            if (kind == k) return@action
                            testing?.cancel(); testing = null; status("")
                            drafts[kind] = fields.map { it.text.toString() }; kind = k
                            val values = drafts[k] ?: listOf(ChatApi.defaultBase(k), "", "", "")
                            fields.zip(values).forEach { (field, value) -> field.setText(value) }
                            render()
                        }.apply { isSelected = k == kind; padded(this, 4, 8) }, 0, wrap, 1f, gap = if (k == ConnKind.OPENAI) 0 else 6)
                    }
                }
                render(); place(protocols, top = 10)
            } else place(caption(ConnKind.label(kind)), top = 8)
            place(caption("服务地址 · Base URL"), top = 12); place(base, top = 5)
            place(caption("访问密钥"), top = 10); place(key, top = 5)
            if (c.apiKey.isNotBlank()) place(glassSwitch("清除已保存的密钥", false) { clear = it })
            fun collect(requireModel: Boolean): Connection? {
                val url = runCatching { ChatCatalog.base(base.text.toString()) }.getOrElse {
                    base.error = it.message; base.requestFocus(); return null
                }
                val id = model.text.toString().trim()
                if (requireModel && id.isBlank()) { model.error = "请先拉取或输入模型 ID"; model.requestFocus(); return null }
                val custom = headers.text.toString().trim()
                if (custom.isNotEmpty() && runCatching { JSONObject(custom) }.isFailure) {
                    status("请检查高级设置里的请求头 JSON 格式"); return null
                }
                val token = key.text.toString().trim().ifBlank { if (clear) "" else c.apiKey }
                if (existing != null && url != runCatching { ChatCatalog.base(c.baseUrl.ifBlank { ChatApi.defaultBase(kind) }) }.getOrNull() &&
                    ((token.isNotBlank() && token == c.apiKey && key.text.isBlank()) || (custom.isNotBlank() && custom == c.headers))) {
                    status("服务地址已更改，请重新输入密钥或清除旧密钥与原有请求头"); return null
                }
                return c.copy(kind = kind, name = name.text.toString().trim().ifBlank { id }, baseUrl = url, apiKey = token,
                    model = id, ctxWindow = ctx.num(c.ctxWindow).coerceIn(512, 1000000), maxTokens = max.num(c.maxTokens).coerceIn(64, 1000000),
                    temperature = temp.text.toString().toDoubleOrNull()?.takeIf { it.isFinite() }?.coerceIn(0.0, 2.0) ?: c.temperature,
                    headers = custom, enabled = enabled)
            }
            pull = {
                collect(false)?.let { probe ->
                    testing?.cancel(); testing = null; status("")
                    pick(probe) { id ->
                        if (name.text.toString() == model.text.toString()) name.setText("")
                        model.setText(id); model.error = null; status("已选中，保存后生效")
                    }
                }
            }
            place(row().apply {
                place(caption("模型 ID"), 0, wrap, 1f)
                place(action("拉取模型") { pull?.invoke() }, wrap)
            }, top = 8)
            place(model, top = 4)
            place(caption("连接名称"), top = 10); place(name, top = 5)
            place(glassSwitch("启用连接", enabled) { enabled = it }, top = 6)
            val advanced = col().apply {
                visibility = View.GONE
                if (!image) {
                    place(row().apply {
                        place(col().apply { place(caption("上下文窗口")); place(ctx, top = 5) }, 0, wrap, 1f)
                        place(col().apply { place(caption("最大输出")); place(max, top = 5) }, 0, wrap, 1f, gap = 8)
                    })
                    place(caption("温度（0–2）"), top = 8); place(temp, top = 5)
                }
                place(caption("自定义请求头"), top = 8); place(headers, top = 5)
            }
            lateinit var expand: TextView
            expand = action("高级设置 ﹀") {
                val show = advanced.visibility == View.GONE
                advanced.visibility = if (show) View.VISIBLE else View.GONE
                expand.text = if (show) "收起高级设置" else "高级设置 ﹀"
            }
            place(expand, top = 4); place(advanced, top = 8)
            place(result, top = 8)
            fun save(use: Boolean) {
                val candidate = collect(true) ?: return
                if (use && !enabled) { status("请启用连接，或选择仅保存"); return }
                val saved = runCatching { db.saveConnection(candidate) }.getOrElse {
                    status("未保存，请检查系统密钥库和存储空间"); return
                }
                changed(if (use) saved else null); d.dismiss()
                if (!use) open()
            }
            place(row().apply {
                place(action("仅保存") { save(false) }, 0, wrap, 1f)
                place(action("保存并使用", true) { save(true) }, 0, wrap, 1.4f, gap = 8)
            }, top = 10)
            place(action("测试连接") {
                val probe = collect(true) ?: return@action
                testing?.cancel()
                val call = ChatCall(); testing = call; status("测试中…")
                thread(isDaemon = true) {
                    val start = android.os.SystemClock.elapsedRealtime()
                    val text = runCatching { ChatApi.test(probe, call) }.getOrElse { ChatCatalog.failure(it) }
                    val ms = android.os.SystemClock.elapsedRealtime() - start
                    host.runOnUiThread { if (d.isShowing && testing === call) { testing = null; status("$text · $ms ms") } }
                }
            }, top = 8)
            place(caption(if (image) "测试仅检查列表，不生成图片。" else "拉取只读取列表。测试会发送一条问候，可能计费。"), top = 8)
        }
        if (fetchNow) pull?.invoke()
    }

    // Keep the editor mounted under the picker so Back and network failures preserve unsaved fields.
    private fun pick(probe: Connection, select: (String) -> Unit) {
        val d = dialog(); picker = d
        val root = FrameLayout(host).apply { setBackgroundColor(0x66091126); setOnClickListener { d.dismiss() } }
        val box = col().apply { background = glass(30, sheet = true); padded(this, 16, 14); isClickable = true }
        val search = field("搜索名称或模型 ID")
        val info = label("", 13, muted)
        val list = ListView(host).apply { divider = null; dividerHeight = dp(6); isFastScrollEnabled = true }
        var all = emptyList<RemoteModel>()
        var shown = all
        var current: ChatCall? = null
        val adapter = object : BaseAdapter() {
            override fun getCount() = shown.size
            override fun getItem(position: Int) = shown[position]
            override fun getItemId(position: Int) = position.toLong()
            override fun getView(position: Int, convertView: View?, parent: ViewGroup): View {
                val item = shown[position]
                val v = convertView as? TextView ?: label("", 15).apply {
                    minHeight = dp(54); gravity = Gravity.CENTER_VERTICAL; padded(this, 13, 10)
                }
                val checked = item.id == probe.model
                v.text = (if (checked) "✓  " else "") + item.id + if (item.title.isBlank()) "" else "\n" + item.title
                v.background = glass(16, checked); v.setTextColor(if (checked) android.graphics.Color.WHITE else ink)
                return v
            }
        }
        list.adapter = adapter
        list.setOnItemClickListener { _, _, i, _ -> select(shown[i].id); d.dismiss() }
        fun filter() {
            val q = search.text.toString().trim()
            shown = all.filter { it.matches(q) }
            adapter.notifyDataSetChanged(); list.setSelection(0)
            if (current == null) info.text = when {
                all.isEmpty() -> "没有可用模型，可返回手动填写 ID"
                shown.isEmpty() -> "没有匹配结果，试试其他关键词"
                else -> "共 " + shown.size + " 个模型 · 点选填入" + if (ConnKind.isImage(probe.kind)) "，请确认支持生图" else ""
            }
        }
        search.addTextChangedListener(object : TextWatcher {
            override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) {}
            override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) {}
            override fun afterTextChanged(s: Editable?) { if (all.isNotEmpty()) filter() }
        })
        lateinit var retry: TextView
        fun fetch() {
            val call = ChatCall(); current = call
            retry.text = "取消"; info.text = "正在拉取模型…"
            thread(name = "chat-model-list", isDaemon = true) {
                val result = runCatching { ChatCatalog.fetch(probe, call) }
                host.runOnUiThread {
                    if (!d.isShowing || current !== call) return@runOnUiThread
                    current = null; retry.text = "刷新"
                    result.fold({ all = it; filter() }, { info.text = ChatCatalog.failure(it); retry.text = "重试" })
                }
            }
        }
        retry = action("刷新") {
            val call = current
            if (call == null) fetch() else {
                current = null; call.cancel(); retry.text = "刷新"; info.text = "已取消拉取"
            }
        }
        box.place(row().apply {
            place(label("选择模型", 20, bold = true), 0, wrap, 1f)
            place(retry, wrap); place(icon(Glyph.CLOSE, "返回编辑") { d.dismiss() }, dp(44), dp(44), gap = 8)
        })
        box.place(search, top = 10); box.place(info, top = 8); box.place(list, full, 0, 1f, top = 8)
        root.addView(box, FrameLayout.LayoutParams(full, full, Gravity.BOTTOM).apply { topMargin = dp(14) })
        d.setOnDismissListener { current?.cancel(); current = null; picker = null }
        display(d, root, true); fetch()
    }
}
