package dev.kroma.open

import android.app.Dialog
import android.graphics.*
import android.graphics.drawable.GradientDrawable
import android.text.TextUtils
import android.view.*
import android.widget.*
import androidx.core.graphics.PathParser
import android.widget.LinearLayout.LayoutParams as LP

/** Translucent highlights over a smooth, static backdrop. No per-frame screen capture. */
internal open class ChatGlass(protected val host: MainActivity) {
    protected fun dp(n: Int) = host.px(n)
    private val light = Look.light
    protected val ink = if (light) 0xff17203e.toInt() else 0xfff8f9ff.toInt()
    protected val muted = if (light) 0xff455675.toInt() else 0xffd5ddfa.toInt()
    protected val full = -1
    protected val wrap = -2
    protected fun glass(r: Int = 22, primary: Boolean = false, sheet: Boolean = false, tail: Boolean = false): GradientDrawable {
        val colors = when {
            primary -> intArrayOf(0xff6376f7.toInt(),0xff4253d7.toInt(),0xff354ac8.toInt())
            sheet && light -> intArrayOf(0xfff6f9ff.toInt(),0xffe4e7fc.toInt())
            sheet -> intArrayOf(0xff313b59.toInt(),0xff1e2640.toInt())
            light -> intArrayOf(0xc5ffffff.toInt(),0x77ffffff,0x8cffffff.toInt())
            else -> intArrayOf(0x86586691.toInt(),0x80263153.toInt(),0x96334368.toInt())
        }
        return GradientDrawable(GradientDrawable.Orientation.TL_BR, colors).apply {
            val a = dp(r).toFloat(); val b = dp(7).toFloat()
            cornerRadii = when {
                sheet -> floatArrayOf(a,a,a,a,0f,0f,0f,0f)
                tail && primary -> floatArrayOf(a,a,a,a,b,b,a,a)
                tail -> floatArrayOf(a,a,a,a,a,a,b,b)
                else -> FloatArray(8) { a }
            }
            setStroke(maxOf(1, dp(1)), if (light && !primary) 0xdfffffff.toInt() else 0x51ffffff)
        }
    }
    protected fun padded(v: View, x: Int, y: Int = x) = v.setPadding(dp(x), dp(y), dp(x), dp(y))
    protected fun col() = LinearLayout(host).apply { orientation = LinearLayout.VERTICAL }
    protected fun row() = LinearLayout(host).apply { orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL }
    protected fun LinearLayout.place(v: View, w: Int = full, h: Int = wrap, weight: Float = 0f, top: Int = 0, gap: Int = 0, align: Int = -1) {
        addView(v, LP(w,h,weight).apply { topMargin = dp(top); marginStart = dp(gap); gravity = align })
    }
    protected fun label(s: String, size: Int = 15, color: Int = ink, bold: Boolean = false) = TextView(host).apply {
        text = s; textSize = size.toFloat(); setTextColor(color); includeFontPadding = false
        if (bold) setTypeface(typeface, Typeface.BOLD)
        setLineSpacing(dp(3).toFloat(), 1f)
    }
    protected fun single(v: TextView) { v.maxLines = 1; v.ellipsize = TextUtils.TruncateAt.END }
    protected fun action(s: String, primary: Boolean = false, click: () -> Unit) = label(s, 14, if (primary) Color.WHITE else ink, true).apply {
        gravity = Gravity.CENTER; padded(this, 12, 9); minHeight = dp(44)
        background = host.ripple(glass(24, primary), 24); isFocusable = true
        setOnClickListener { click() }
    }
    protected fun orb(side: Int) = View(host).apply {
        background = GradientDrawable(GradientDrawable.Orientation.TL_BR, intArrayOf(0xff91edff.toInt(),0xff9582ff.toInt(),0xfffa8fc8.toInt(),0xffffd19a.toInt())).apply {
            shape = GradientDrawable.OVAL; setStroke(maxOf(1, dp(1)),0x99ffffff.toInt())
        }
        minimumWidth = dp(side); minimumHeight = dp(side)
    }
    protected val readyColor = if (light) 0xff08674d.toInt() else 0xff91fbd2.toInt()
    protected enum class Glyph(val path: String) {
        IMAGE("M5 3H19Q21 3 21 5V19Q21 21 19 21H5Q3 21 3 19V5Q3 3 5 3Z M3 17L9 11L14 16L17 13L21 17 M15 8a1.5 1.5 0 1 0 3 0a1.5 1.5 0 1 0 -3 0"),
        CHAT("M5 4H19Q21 4 21 6V15Q21 17 19 17H10L5 21V17Q3 17 3 15V6Q3 4 5 4Z M8 9H16M8 13H13"),
        BACK("M15 5l-7 7 7 7"), HISTORY("M3 5v5h5 M3 10a9 9 0 1 1 1 7 M12 7v5l3 2"),
        SEND("M12 20V4m-7 7 7-7 7 7"), STOP("M6 6H18V18H6Z"), CLOSE("M6 6L18 18M18 6L6 18"),
        TUNE("M3 6H6 M10 6H21 M3 12H14 M18 12H21 M3 18H8 M12 18H21 M6 6a2 2 0 1 0 4 0a2 2 0 1 0 -4 0 M14 12a2 2 0 1 0 4 0a2 2 0 1 0 -4 0 M8 18a2 2 0 1 0 4 0a2 2 0 1 0 -4 0"),
        TRASH("M3 6H21M9 6V3H15V6M6 6L7 21H17L18 6M10 10V17M14 10V17"),
        MENU("M4 7H20M4 12H20M4 17H20"), MORE("M5 12H5.01M12 12H12.01M19 12H19.01"),
        WAND("M3 18l12-12 3 3-12 12z M12 9l3 3M6 2v6M3 5h6M19 14v6M16 17h6M19 2v3M17 3.5h4"),
        DRAW("M4 20l4-1 10-10-3-3L5 16l-1 4Z M13 5l3 3"),
        PLUS("M12 5V19M5 12H19"), CHECK("M5 12l5 5 9-10")
    }
    protected fun chip(s: String, click: () -> Unit) = label(s, 13, ink, true).apply {
        single(this); gravity = Gravity.CENTER; padded(this, 10, 7); minHeight = dp(36)
        background = host.ripple(glass(20), 20); isFocusable = true
        setOnClickListener { click() }
    }
    protected fun glassSwitch(title: String, checked: Boolean, change: (Boolean) -> Unit): Switch {
        val sw = host.toggle(title, checked) { on -> change(on); on }
        return sw.view.apply {
            background = null; setTextColor(ink); padded(this, 6, 3); minHeight = dp(42)
            thumbTintList = android.content.res.ColorStateList.valueOf(Color.WHITE)
            trackTintList = android.content.res.ColorStateList(arrayOf(intArrayOf(android.R.attr.state_checked), intArrayOf()), intArrayOf(0xff29bb79.toInt(), 0x80818da9.toInt()))
        }
    }
    protected fun field(hintText: String, value: String = "", multiline: Boolean = false, numeric: Boolean = false, password: Boolean = false) =
        EditText(host).apply {
            hint = hintText; setHintTextColor(muted); setTextColor(ink); textSize = 15f
            background = glass(16); padded(this, 12, 10)
            if (value.isNotEmpty()) setText(value)
            inputType = when {
                numeric -> android.text.InputType.TYPE_CLASS_NUMBER
                password -> android.text.InputType.TYPE_CLASS_TEXT or android.text.InputType.TYPE_TEXT_VARIATION_PASSWORD
                multiline -> android.text.InputType.TYPE_CLASS_TEXT or android.text.InputType.TYPE_TEXT_FLAG_MULTI_LINE
                else -> android.text.InputType.TYPE_CLASS_TEXT
            }
            if (multiline) { minLines = 3; maxLines = 10; gravity = Gravity.TOP or Gravity.START }
        }
    protected fun caption(s: String) = label(s, 13, muted).apply { padded(this, 2, 0) }
    protected fun EditText.num(fallback: Int) = text.toString().trim().toIntOrNull()?.takeIf { it >= 0 } ?: fallback
    protected fun icon(glyph: Glyph, description: String, primary: Boolean = false, onTap: () -> Unit): View =
        symbol(glyph,primary).apply {
            contentDescription = description; background = host.ripple(glass(24,primary),24)
            isFocusable = true; setOnClickListener { onTap() }
        }
    protected fun symbol(glyph: Glyph, primary: Boolean = false): View {
        val shape = PathParser.createPathFromPathData(glyph.path)
        val p = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = if (primary) Color.WHITE else ink; strokeWidth = 2f; strokeCap = Paint.Cap.ROUND; strokeJoin = Paint.Join.ROUND
            style = if (glyph == Glyph.STOP) Paint.Style.FILL else Paint.Style.STROKE
        }
        return object : View(host) {
            override fun onDraw(canvas: Canvas) {
                canvas.save(); canvas.translate(width / 2f, height / 2f)
                val scale = dp(22) / 24f; canvas.scale(scale,scale); canvas.translate(-12f,-12f)
                canvas.drawPath(shape, p); canvas.restore()
            }
        }
    }
    protected fun editor(hintText: String, lines: Int) = EditText(host).apply {
        hint = hintText; setHintTextColor(muted); setTextColor(ink); textSize = 16f
        background = null; padded(this, 6, 8); minHeight = dp(44); maxLines = lines
        inputType = android.text.InputType.TYPE_CLASS_TEXT or android.text.InputType.TYPE_TEXT_FLAG_MULTI_LINE or android.text.InputType.TYPE_TEXT_FLAG_CAP_SENTENCES
        imeOptions = android.view.inputmethod.EditorInfo.IME_FLAG_NO_EXTRACT_UI
        filters = arrayOf(android.text.InputFilter.LengthFilter(2600))
    }
    protected fun backdrop(): FrameLayout = object : FrameLayout(host) {
        private val paint = Paint(Paint.ANTI_ALIAS_FLAG)
        private fun path(data: String) = PathParser.createPathFromPathData(data)
        private val sky = LinearGradient(0f,0f,0f,527f,intArrayOf(0xffa3caff.toInt(),0xffd5d3ff.toInt(),0xffffd2d1.toInt(),0xffffe1b5.toInt()),null,Shader.TileMode.CLAMP)
        private val glow = RadialGradient(265f,474f,161f,0xfffff9d9.toInt(),0x00ffb98d,Shader.TileMode.CLAMP)
        private val water = LinearGradient(0f,527f,35f,750f,intArrayOf(0xffedbfca.toInt(),0xffabb9ed.toInt(),0xff758bcb.toInt()),null,Shader.TileMode.CLAMP)
        private val ridges = listOf(
            0x65ffffff to path("M-20 194Q66 180 90 191C112 192 150 210 195 208Q74 214 -20 198M399 305Q304 296 241 329Q209 342 101 345Q241 354 291 332Q335 316 399 317M-10 378Q77 364 145 401Q101 386 -10 393"),
            0xffc69fbd.toInt() to path("M0 476L65 458L107 485L158 470L209 499L236 506L283 504L333 476L400 446V553H0Z"),
            0xff998dbe.toInt() to path("M0 440L27 455L63 467L82 486L124 494L151 507L201 518L272 517L325 501L400 463V550H0Z"),
            0xff6e79ae.toInt() to path("M0 462L44 478L66 493L91 498L135 519L156 523L198 527H311L400 490V554H0Z"))
        private val shore = path("M0 506L32 517L71 523L81 530L123 533L0 536ZM400 459L373 477L351 509L334 515L319 524L296 528L400 531Z M0 568L44 576L58 592L123 608L167 633L0 663ZM400 566L374 586L366 600L319 626L303 642L400 677Z")
        private val sails = path("M150 518L137 542H150Z M153 524L164 542H153Z")
        private val boat = path("M134 545H167L161 550H141Z M151 515V545")
        private val ripples = path("M186 533h115m-50 8h41m-70 3h32m12 8h47m-87 5h35m-74 13h60m37 0h37m-133 22h37m66-2h57 M0 542H96m25 11h78m92-13h109M51 581h110m-14 6h44m11 17h67m54-40h77M6 613h145")
        private val birds = path("M74 439q7 -2 10 4q3 -8 12 -8M101 424q6 -1 8 4q3 -6 9 -7M118 446q5 0 7 4q2 -5 7 -6 M140 553H162M145 556H159M143 560H155")
        init { setWillNotDraw(false) }
        override fun onDraw(canvas: Canvas) {
            canvas.save(); canvas.scale(width/400f,height/750f)
            // Reset the alpha left by the ripples before redrawing the opaque sky.
            paint.style = Paint.Style.FILL; paint.alpha = 255; paint.shader = sky; canvas.drawRect(0f,0f,400f,750f,paint)
            paint.shader = glow; canvas.drawCircle(265f,474f,161f,paint)
            paint.shader = null; paint.color = 0xfffff9d6.toInt(); canvas.drawCircle(265f,474f,29f,paint)
            for ((color,shape) in ridges) { paint.color = color; canvas.drawPath(shape,paint) }
            paint.shader = water; canvas.drawRect(0f,527f,400f,750f,paint); paint.shader = null
            paint.color = 0xff53699c.toInt(); canvas.drawPath(shore,paint)
            paint.color = 0xfffff8df.toInt(); canvas.drawPath(sails,paint)
            paint.style = Paint.Style.FILL_AND_STROKE; paint.strokeWidth = 1f
            paint.color = 0xff344975.toInt(); canvas.drawPath(boat,paint)
            paint.style = Paint.Style.STROKE; paint.color = 0xc56a587a.toInt(); canvas.drawPath(birds,paint)
            paint.color = 0xaafff4d4.toInt(); canvas.drawPath(ripples,paint)
            canvas.drawColor(if (light) 0x22eef3ff else 0x99081232.toInt()); canvas.restore()
        }
    }
    protected fun display(dialog: Dialog, root: View, dim: Boolean = false) {
        dialog.requestWindowFeature(Window.FEATURE_NO_TITLE)
        val win = dialog.window!!
        win.setBackgroundDrawableResource(android.R.color.transparent)
        win.setSoftInputMode(WindowManager.LayoutParams.SOFT_INPUT_ADJUST_RESIZE)
        win.setDecorFitsSystemWindows(false)
        val lightBars = WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS or WindowInsetsController.APPEARANCE_LIGHT_NAVIGATION_BARS
        win.decorView.windowInsetsController?.setSystemBarsAppearance(if (light && !dim) lightBars else 0, lightBars)
        if (dim && host.getSystemService(WindowManager::class.java).isCrossWindowBlurEnabled) {
            win.addFlags(WindowManager.LayoutParams.FLAG_BLUR_BEHIND)
            win.attributes = win.attributes.apply { blurBehindRadius = dp(12) }
        }
        root.setOnApplyWindowInsetsListener { v, insets ->
            val safe = insets.getInsets(WindowInsets.Type.systemBars() or WindowInsets.Type.ime() or WindowInsets.Type.displayCutout())
            v.setPadding(safe.left, safe.top, safe.right, safe.bottom); insets
        }
        dialog.setContentView(root); dialog.show(); win.setLayout(full,full)
    }
    protected fun dialog() = Dialog(host, if (light) R.style.Kroma_Light else R.style.Kroma)
    protected var overlay: Dialog? = null
    protected fun sheet(title: String, fixedBar: View? = null, content: LinearLayout.(Dialog) -> Unit) {
        overlay?.dismiss()
        val d = dialog(); overlay = d
        val root = FrameLayout(host).apply { setBackgroundColor(0x66091126); setOnClickListener { d.dismiss() } }
        val body = col().apply {
            isClickable = true; padded(this,18,18); background = glass(30,sheet = true)
            place(row().apply {
                place(label(title,20,bold=true),0,wrap,1f)
                place(icon(Glyph.CLOSE,"关闭") { d.dismiss() },dp(44),dp(44))
            })
            if (fixedBar == null) content(d) else {
                place(fixedBar,top=8)
                val list = col().apply { content(d) }
                place(ScrollView(host).apply { addView(list) },full,wrap,1f,top=6)
            }
        }
        val panel = if (fixedBar != null) body else ScrollView(host).apply { addView(body, FrameLayout.LayoutParams(full,wrap)) }
        root.addView(panel,FrameLayout.LayoutParams(full,wrap,Gravity.BOTTOM))
        display(d,root,true)
    }
}
