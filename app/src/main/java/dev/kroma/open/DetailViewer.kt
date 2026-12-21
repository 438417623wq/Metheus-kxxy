package dev.kroma.open

import android.content.ClipData
import android.content.ClipboardManager
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.os.Build
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.view.ViewGroup.LayoutParams.WRAP_CONTENT
import android.widget.Button
import android.widget.FrameLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import kotlin.math.roundToInt

internal fun MainActivity.showPictureDetails() = prefs.getBoolean(Kxxy.ENABLED, false) && prefs.getBoolean(Kxxy.DETAILS, false)

/** Shared image and scrolling information area. The action rows live outside this frame. */
internal class DetailViewer(private val host: MainActivity, private val zoom: ZoomView) : FrameLayout(host) {
    private val counter = TextView(host).apply {
        textSize = 12f; setTextColor(Color.WHITE); background = host.round(0xa8121216.toInt(), 14)
        setPadding(host.px(10), host.px(4), host.px(10), host.px(4))
    }
    private val text = TextView(host).apply {
        textSize = 13.5f; setTextColor(Color.WHITE); setLineSpacing(0f, 1.13f)
        setPadding(host.px(14), host.px(8), host.px(26), host.px(14))
        setTextIsSelectable(true)
    }
    private val scroll = DetailScroll(host).apply { addView(text, LayoutParams(MATCH_PARENT, WRAP_CONTENT)) }
    private var aspect = 1.0
    private var expanded = true
    private var enlarged = false
    private var prompt = ""
    val copy = host.button(tr(R.string.details_copy)) {
        val ok = runCatching {
            host.getSystemService(ClipboardManager::class.java).setPrimaryClip(ClipData.newPlainText(tr(R.string.prompt), prompt))
        }.isSuccess
        if (!ok || Build.VERSION.SDK_INT < 33) Toast.makeText(host, tr(if (ok) R.string.details_copied else R.string.details_copy_failed), Toast.LENGTH_SHORT).show()
    }
    init {
        addView(zoom, LayoutParams(MATCH_PARENT, MATCH_PARENT))
        addView(scroll, LayoutParams(MATCH_PARENT, MATCH_PARENT))
        addView(counter, LayoutParams(WRAP_CONTENT, WRAP_CONTENT, Gravity.TOP or Gravity.END).apply {
            topMargin = host.px(12); marginEnd = host.px(12)
        })
        zoom.onTap = { if (!enlarged) { expanded = !expanded; refresh() } }
        zoom.onZoomed = { enlarged = it; refresh() }
    }
    private fun refresh() {
        scroll.visibility = if (expanded && !enlarged) VISIBLE else GONE
        counter.visibility = if (scroll.visibility == VISIBLE && counter.text.isNotEmpty()) VISIBLE else GONE
        requestLayout()
    }
    fun bind(bitmap: Bitmap?, meta: String?, position: String) {
        if (bitmap != null) aspect = bitmap.height.toDouble() / bitmap.width
        val details = pictureDetails(meta)
        counter.text = position
        prompt = details.prompt
        copy.isEnabled = prompt.isNotBlank()
        text.clearFocus()
        text.text = details.text
        scroll.resetPosition()
        refresh()
    }
    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val w = MeasureSpec.getSize(widthMeasureSpec); val h = MeasureSpec.getSize(heightMeasureSpec)
        // Square images keep their full width. A tall portrait leaves space to read the text.
        val imageH = if (scroll.visibility == GONE) h else minOf((w * aspect).roundToInt(), (h * 0.62).roundToInt())
        zoom.layoutParams.height = imageH
        (scroll.layoutParams as LayoutParams).apply { topMargin = imageH; height = h - imageH }
        super.onMeasure(widthMeasureSpec, heightMeasureSpec)
    }
}

/** A visible thumb, including on touch-only devices. Keep a wider touch target in the text gutter. */
internal class DetailScroll(private val host: MainActivity) : ScrollView(host) {
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val inset = host.px(8).toFloat()
    private val track get() = (height - 2 * inset).coerceAtLeast(0f)
    private val extent get() = getChildAt(0).height
    private val range get() = (extent - height).coerceAtLeast(0)
    private val thumb get() = (track * height / extent.coerceAtLeast(1)).coerceIn(minOf(track, host.px(28).toFloat()), track)
    private val travel get() = track - thumb
    private val topY get() = inset + travel * scrollY.coerceIn(0, range) / range.coerceAtLeast(1)
    private var offset: Float? = null
    private var reset = false
    init { isVerticalScrollBarEnabled = false; overScrollMode = OVER_SCROLL_NEVER }
    override fun onScrollChanged(l: Int, t: Int, oldl: Int, oldt: Int) {
        super.onScrollChanged(l, t, oldl, oldt)
        // Redraw the thumb even when the compositor can reuse the child display list.
        invalidate()
    }
    private fun stopFling() {
        val t = android.os.SystemClock.uptimeMillis()
        val event = MotionEvent.obtain(t, t, MotionEvent.ACTION_DOWN, 0f, 0f, 0)
        try {
            super.onTouchEvent(event)
            event.action = MotionEvent.ACTION_CANCEL
            super.onTouchEvent(event)
        } finally { event.recycle() }
    }
    fun resetPosition() {
        if (isAttachedToWindow) stopFling()
        offset = null; reset = true
        scrollTo(0, 0); requestLayout()
    }
    override fun onLayout(changed: Boolean, l: Int, t: Int, r: Int, b: Int) {
        super.onLayout(changed, l, t, r, b)
        if (reset) { scrollTo(0, 0); reset = false }
    }
    override fun dispatchDraw(canvas: Canvas) {
        super.dispatchDraw(canvas)
        if (range == 0 || travel <= 0) return
        val x = width - host.px(10).toFloat(); val radius = host.dp * 2.5f
        fun bar(y: Float, length: Float, color: Int) {
            paint.color = color
            canvas.drawRoundRect(x-radius, scrollY+y, x+radius, scrollY+y+length, radius, radius, paint)
        }
        bar(inset, track, 0xff343439.toInt()); bar(topY, thumb, 0xffee987b.toInt())
    }
    override fun dispatchTouchEvent(e: MotionEvent): Boolean {
        if (e.actionMasked == MotionEvent.ACTION_DOWN) {
            offset = null
            if (e.x >= width - host.px(24) && range > 0 && travel > 0) {
                // Let ScrollView stop an active fling before taking over the drag.
                stopFling()
                offset = if (e.y in topY..(topY+thumb)) e.y - topY else thumb / 2
            }
        }
        val dy = offset ?: return super.dispatchTouchEvent(e)
        if (e.actionMasked != MotionEvent.ACTION_CANCEL && travel > 0)
            scrollTo(0, (((e.y - dy - inset) / travel).coerceIn(0f, 1f) * range).roundToInt())
        if (e.actionMasked == MotionEvent.ACTION_UP || e.actionMasked == MotionEvent.ACTION_CANCEL) offset = null
        return true
    }
}

internal fun MainActivity.detailRow(vararg actions: View) = row(*actions).apply {
    isBaselineAligned = false
    setPadding(px(10), px(4), px(10), px(4))
    actions.filterIsInstance<Button>().forEach {
        it.setPadding(px(4), px(5), px(4), px(5)); it.minHeight = px(44); it.minimumHeight = px(44)
        it.fitOneLine(14f)
    }
}

