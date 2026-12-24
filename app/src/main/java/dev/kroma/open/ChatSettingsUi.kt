package dev.kroma.open

import android.text.InputType
import android.view.Gravity
import android.widget.*
import android.text.TextWatcher
import android.text.Editable
import kotlin.math.roundToInt

/** One draft per open sheet. Only explicit save/test commits the draft. */
internal class ChatSettingsUi(host: MainActivity, private val model: ChatModel,
    private val applyConfig: (ChatSettings, Boolean, Boolean) -> Unit) : ChatGlass(host) {
    private val initial = ChatSettings.read(host,model.id)
    private var cfg = initial
    private var tab = 0
    private val tabs = row()
    private val page = col()
    private val scroll = ScrollView(host)
    private val errors = mutableSetOf<String>()
    private val submit = action("保存设置",true) { submit(false) }
    private val warning = caption("")
    private val d = dialog()
    private val hot get() = ChatRuntime.ready(model.id)
    fun close() = d.dismiss()
    fun open() {
        val root = FrameLayout(host).apply { setBackgroundColor(0x66091126); setOnClickListener { close() } }
        val body = col().apply {
            isClickable = true; padded(this,16,14); background = glass(30,sheet=true)
            place(row().apply {
                place(col().apply {
                    place(label("模型设置",20,bold=true)); place(caption(model.title).also { single(it) },top=2)
                },0,wrap,1f)
                place(icon(Glyph.CLOSE,"关闭模型设置") { close() },dp(44),dp(44),gap=8)
            })
            place(tabs,top=12)
            scroll.addView(page); place(scroll,full,0,1f,top=6)
            place(warning,top=4)
            place(row().apply {
                place(action("保存并测速") { submit(true) },0,wrap,1f)
                place(submit,0,wrap,1.5f,gap=8)
            },top=8)
        }
        root.addView(body,FrameLayout.LayoutParams(full,full,Gravity.BOTTOM).apply { topMargin = dp(20) })
        display(d,root,true); render()
    }
    private fun toast(msg: String) = Toast.makeText(host,msg,Toast.LENGTH_SHORT).show()
    private fun reload() = hot && cfg.keep && cfg.engine != initial.engine
    private fun update() {
        submit.text = if (reload()) "保存并重新加载" else "保存设置"
        warning.text = when {
            errors.isNotEmpty() -> "请检查「"+errors.first()+"」的范围"
            cfg.limit > cfg.engine.context - 256 -> "请减少最大回复，至少预留 256 个输入 token"
            cfg.engine.context > 8192 -> "长上下文会增加内存占用，内存不足时请调低"
            reload() -> "推理参数已更改，将重新加载当前模型"
            else -> "仅影响此模型 · 采样设置在下一条消息生效"
        }
    }
    private fun submit(test: Boolean) {
        if (errors.isNotEmpty()) { toast(warning.text.toString()); return }
        if (!model.thinking) cfg = cfg.copy(think=false,show=false)
        try { cfg.checked() } catch (e: IllegalArgumentException) { toast(e.message.orEmpty()); return }
        if (model.window > 0 && cfg.engine.context > model.window && cfg.engine.context != initial.engine.context) {
            toast("上下文不能超过模型训练窗口 "+model.window); return
        }
        close(); applyConfig(cfg,reload(),test)
    }
    private fun change(value: ChatSettings) { cfg = value; update() }
    private fun engine(value: ChatEngine) = change(cfg.copy(engine=value))
    private fun card(title: String, block: LinearLayout.() -> Unit) {
        page.place(col().apply {
            background = glass(21); padded(this,12,12); place(label(title,15,bold=true)); block()
        },top=10)
    }
    private fun LinearLayout.options(names: List<String>, selected: Int, choose: (Int) -> Unit) {
        val group = row()
        names.forEachIndexed { i, name ->
            group.place(action(name,i==selected) {
                choose(i)
                for (j in names.indices) (group.getChildAt(j) as TextView).apply {
                    isSelected = j == i; background = host.ripple(glass(18,isSelected),18)
                    setTextColor(if (isSelected) android.graphics.Color.WHITE else ink)
                }
            }.apply { isSelected = i==selected; textSize = 13f; padded(this,2,6); minHeight=dp(42) },0,wrap,1f,gap=if(i==0) 0 else 4)
        }
        place(group,top=7)
    }
    private fun LinearLayout.number(name: String, value: Int, range: IntRange, decimals: Boolean=false, store: (Int)->Unit): EditText {
        fun fmt(v: Int) = if (decimals) (v/1000.0).toString() else v.toString()
        val edit = field(name,fmt(value),numeric=true).apply {
            contentDescription = name; gravity=Gravity.CENTER; setSingleLine(true)
            inputType = InputType.TYPE_CLASS_NUMBER or (if (decimals) InputType.TYPE_NUMBER_FLAG_DECIMAL else 0) or
                (if (range.first<0) InputType.TYPE_NUMBER_FLAG_SIGNED else 0)
            addTextChangedListener(object: TextWatcher {
                override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) {}
                override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) {}
                override fun afterTextChanged(raw: Editable?) {
                    val n = if (decimals) raw.toString().replace(',','.').toDoubleOrNull()?.takeIf { it.isFinite() }?.let { (it*1000).roundToInt() }
                        else raw.toString().toIntOrNull()
                    if (n!=null && n in range) { errors.remove(name); store(n) } else errors.add(name)
                    update()
                }
            })
        }
        place(row().apply {
            place(col().apply { place(label(name,14)); place(caption(fmt(range.first)+" – "+fmt(range.last))) },0,wrap,1f)
            place(edit,dp(114),wrap,gap=6)
        },top=9)
        return edit
    }
    private fun render() {
        page.removeAllViews(); errors.clear(); renderTabs()
        when (tab) { 0 -> general(); 1 -> inference(); else -> sampling() }
        update(); scroll.post { scroll.scrollTo(0,0) }
    }
    private fun renderTabs() {
        tabs.removeAllViews()
        tabs.options(listOf("常用","推理","采样"),tab) { if (errors.isEmpty()) { tab=it; render() } else { toast(warning.text.toString()); tabs.post { renderTabs() } } }
    }
    private fun general() {
        val e = cfg.engine
        card("推理设备") {
            val names = listOf("自动","NPU","GPU","CPU")
            options(names,names.indexOf(e.device)) { engine(cfg.engine.copy(device=names[it])) }
            place(caption("自动优先优化 CPU；手动选择加速器失败时回退 CPU。"),top=8)
            val report = ChatRuntime.reports[model.id]
            place(label(if (report==null) "尚未测试 · 保存并测速可验证实际设备" else
                (if (hot) "当前运行  " else "上次运行  ")+report.summary(),13,bold=true),top=9)
        }
        card("上下文与回复") {
            val size = number("上下文长度",e.context,1024..65536) { engine(cfg.engine.copy(context=it)) }
            val steps = listOf(2,4,8,16,32)
            options(steps.map { "$it K" },steps.indexOfFirst { it*1024==e.context }) { size.setText((steps[it]*1024).toString()) }
            number("最大回复 token",cfg.limit,1..16384) { change(cfg.copy(limit=it)) }
        }
        card("思考") {
            val show = glassSwitch("显示并保存思考过程",model.thinking && cfg.show) { change(cfg.copy(show=it)) }
            show.isEnabled = model.thinking && cfg.think
            place(glassSwitch("开启思考",model.thinking && cfg.think) { change(cfg.copy(think=it)); show.isEnabled=it }.apply { isEnabled=model.thinking })
            place(show)
            place(caption(if (model.thinking) "思考占用回复额度。关闭显示后，思考内容不会写入会话。" else "未检测到支持切换思考的 Qwen 3 对话模板。"))
        }
        card("模型信息") {
            place(caption(model.name+"\n"+model.arch+" · "+model.format.name+" · "+model.size+
                (if (model.layers>0) "\n网络层数 "+model.layers else "")+(if (model.window>0) " · 训练窗口 "+model.window else "")),top=6)
            val others = ChatFiles.list(host).filter { it.id != model.id }
            if (others.isNotEmpty()) place(action("复制其他模型的配置") {
                val list = col()
                for (other in others) list.place(action(other.title) {
                    val source = ChatSettings.read(host,other.id)
                    cfg = source.copy(think=source.think && model.thinking,show=source.show && model.thinking,
                        engine=source.engine.copy(layers=source.engine.layers.coerceAtMost(maxLayers())))
                    render(); toast("已复制，保存后生效")
                },top=6)
                place(list); scroll.post { scroll.fullScroll(android.view.View.FOCUS_DOWN) }
            },top=10)
            place(action("恢复默认设置") { cfg=ChatSettings(); render(); toast("已恢复默认值，保存后生效") },top=8)
        }
    }
    private fun maxLayers() = if (model.layers>0) model.layers+1 else 4097
    private fun inference() {
        val e = cfg.engine
        card("计算与内存") {
            number("加速层数",e.layers,0..maxLayers()) { engine(cfg.engine.copy(layers=it)) }
            place(caption("0 为全部可用层，包含输出层。仅对 NPU 和 GPU 生效。"),top=5)
            number("CPU 线程",e.threads,1..32) { engine(cfg.engine.copy(threads=it)) }
            number("批量大小",e.batch,32..1024) { engine(cfg.engine.copy(batch=it)) }
            place(label("KV 缓存精度",14),top=12)
            val types = listOf("F16","Q8","Q4")
            options(types,types.indexOf(e.kv)) {
                engine(cfg.engine.copy(kv=types[it],flash=if (it==0) -1 else 1)); render()
            }
            place(label("Flash Attention",14),top=12)
            if (e.kv=="F16") options(listOf("自动","关","开"),e.flash+1) { engine(cfg.engine.copy(flash=it-1)) }
            else place(caption("量化缓存已联动开启 Flash Attention。加载失败时请切回 F16。"),top=6)
        }
        card("预热与释放") {
            place(glassSwitch("进入对话时自动预热",cfg.auto) { change(cfg.copy(auto=it)) })
            place(glassSwitch("模型常驻",cfg.keep) { change(cfg.copy(keep=it)) })
            number("空闲释放（分钟）",cfg.idle,0..1440) { change(cfg.copy(idle=it)) }
            place(caption("0 表示不限时。内存不足时仍会释放。关闭常驻后，预热仅供下一次使用。"),top=6)
            place(glassSwitch("本地画图前释放",cfg.release) { change(cfg.copy(release=it)) })
            place(glassSwitch("画图后恢复已预热模型",cfg.restore) { change(cfg.copy(restore=it)) })
        }
    }
    private fun sampling() {
        card("回复预设") {
            ChatSampling.presets.entries.chunked(2).forEach { pair ->
                place(row().apply { for ((name,values) in pair) place(action(name,cfg.sample.copy(seed=-1)==values) {
                    change(cfg.copy(sample=values.copy(seed=cfg.sample.seed))); render()
                },0,wrap,1f,gap=3) },top=7)
            }
        }
        val s = cfg.sample
        card("随机性与重复控制") {
            fun set(value: ChatSampling) = change(cfg.copy(sample=value))
            number("温度",s.temp,0..2000,true) { set(cfg.sample.copy(temp=it)) }
            number("Top P",s.p,1..1000,true) { set(cfg.sample.copy(p=it)) }
            number("Top K",s.k,0..1000) { set(cfg.sample.copy(k=it)) }
            number("Min P",s.min,0..1000,true) { set(cfg.sample.copy(min=it)) }
            number("重复惩罚",s.repeat,500..2000,true) { set(cfg.sample.copy(repeat=it)) }
            number("频率惩罚",s.frequency,-2000..2000,true) { set(cfg.sample.copy(frequency=it)) }
            number("存在惩罚",s.presence,-2000..2000,true) { set(cfg.sample.copy(presence=it)) }
            number("随机种子",s.seed,-1..Int.MAX_VALUE) { set(cfg.sample.copy(seed=it)) }
            place(caption("种子 -1 表示随机。温度为 0 时，始终选择概率最高的词。"),top=8)
        }
    }
}
