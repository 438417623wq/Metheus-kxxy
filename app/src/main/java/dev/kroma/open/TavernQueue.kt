package dev.kroma.open

import org.json.JSONObject
import java.io.File

/** An id belongs to one drawing. A disconnected observer never owns the drawing. */
internal class TavernTicket(val id: String, val prompt: String) {
    private val signal = Object()
    @Volatile var state = "queued"; private set
    private var revision = 0L
    private var current = 0
    private var total = 0
    private var message = ""
    private var seed = ""
    private var width = 0
    private var height = 0
    @Volatile var file: File? = null; private set
    val done get() = state in terminal
    val cancelled get() = state == "cancelled"
    fun progress(next: String, step: Int = 0, steps: Int = 0) = synchronized(signal) {
        if (done || (state == next && current == step && total == steps)) return@synchronized
        current = step; total = steps; state = next
        revision++; signal.notifyAll()
    }
    fun finish(result: File?, error: String?, actualSeed: Long, w: Int, h: Int) = synchronized(signal) {
        if (done) return@synchronized
        file = result; message = error.orEmpty(); seed = actualSeed.toString(); width = w; height = h
        progress(when { error == "stopped" -> "cancelled"; result == null || error != null -> "failed"; else -> "done" })
    }
    // Wait for real changes, with a heartbeat so a suspended browser can reconnect.
    fun snapshot(after: Long = -1L): JSONObject = synchronized(signal) {
        if (!done && after == revision) signal.wait(10000)
        JSONObject().put("id", id).put("state", state).put("revision", revision)
            .put("step", current).put("total", total).put("error", message)
            .put("width", width).put("height", height).put("seed", seed)
    }
    companion object {
        val terminal = setOf("done", "failed", "cancelled")
        val validId = Regex("[a-f0-9]{32}")
    }
}

/** One worker owns inference. HTTP threads only enqueue, cancel, or read a snapshot. */
internal class TavernQueue(private val run: (TavernTicket) -> Unit) {
    private val tickets = linkedMapOf<String, TavernTicket>()
    private val waiting = mutableListOf<TavernTicket>()
    private var worker = false
    private var current: TavernTicket? = null
    @Synchronized fun find(id: String) = tickets[id]
    @Synchronized fun submit(id: String, prompt: String): TavernTicket? {
        tickets[id]?.let { return it }
        if (waiting.size >= 32) return null
        while (tickets.size >= 128) tickets.remove(tickets.values.first { it.done }.id)
        val ticket = TavernTicket(id, prompt)
        tickets[id] = ticket; waiting.add(ticket); kick()
        return ticket
    }
    private fun kick() {
        if (worker || waiting.none { it.state == "queued" }) return
        worker = true
        kotlin.concurrent.thread(name = "tavern-dispatch", isDaemon = true) {
            while (true) {
                val ticket = synchronized(this) {
                    val next = waiting.firstOrNull { it.state == "queued" }
                    if (next == null) { worker = false; return@thread }
                    waiting.remove(next); current = next; next.progress("preparing"); next
                }
                try { if (!ticket.done) run(ticket) }
                catch (e: Exception) { ticket.finish(null, e.message ?: "error", 0, 0, 0) }
                finally { synchronized(this) { current = null } }
            }
        }
    }
    @Synchronized fun control(id: String, action: String): TavernTicket? {
        val ticket = tickets[id] ?: return null
        if (ticket.done) return ticket
        if (action == "cancel") {
            waiting.remove(ticket); ticket.progress("cancelled")
        } else if (ticket in waiting) {
            when (action) {
                "pause" -> ticket.progress("paused")
                "resume" -> { ticket.progress("queued"); kick() }
                "front" -> { waiting.remove(ticket); waiting.add(0, ticket) }
            }
        }
        return ticket
    }
    @Synchronized fun stop(): TavernTicket? {
        waiting.forEach { it.progress("cancelled") }; waiting.clear()
        return current?.also { it.progress("cancelled") }
    }
}
