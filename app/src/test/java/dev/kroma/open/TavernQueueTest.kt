package dev.kroma.open

import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.CopyOnWriteArrayList
import org.junit.Assert.*
import org.junit.Test

class TavernQueueTest {
    private fun CountDownLatch.expect() = assertTrue(await(5, TimeUnit.SECONDS))

    @Test fun duplicateAndWaitingCancellationNeverRunTwice() {
        val started = CountDownLatch(1); val release = CountDownLatch(1); val complete = CountDownLatch(2)
        val ran = CopyOnWriteArrayList<String>()
        val queue = TavernQueue { t ->
            ran.add(t.id); started.countDown(); release.await(5, TimeUnit.SECONDS)
            t.finish(File(t.id), null, 123, 512, 512); complete.countDown()
        }
        val a = queue.submit("A", "one")!!; started.expect()
        assertSame(a, queue.submit("A", "one"))
        val b = queue.submit("B", "two")!!; queue.submit("C", "three")
        queue.control("B", "cancel"); assertTrue(b.cancelled)
        release.countDown(); complete.expect()
        assertEquals(listOf("A", "C"), ran); assertEquals("done", a.state)
        assertSame(a, queue.control("A", "cancel")); assertEquals("done", a.state)
        assertSame(a, queue.submit("A", "one"))
    }
    @Test fun pausePromoteResumeAndSingleWorker() {
        val ran = CopyOnWriteArrayList<String>(); val release = CountDownLatch(1)
        val started = CountDownLatch(1); val three = CountDownLatch(3); val all = CountDownLatch(4)
        val queue = TavernQueue { t ->
            ran.add(t.id); started.countDown(); release.await(5, TimeUnit.SECONDS)
            t.finish(File(t.id), null, 0, 1, 1); three.countDown(); all.countDown()
        }
        queue.submit("A", "a"); started.expect()
        for (id in listOf("B", "C", "D")) queue.submit(id, id)
        queue.control("B", "pause"); queue.control("D", "front")
        release.countDown(); three.expect()
        assertEquals(listOf("A", "D", "C"), ran)
        queue.control("B", "resume"); all.expect(); assertEquals("B", ran.last())
    }
    @Test fun cancellationWinsAgainstLateResultsAndStopClearsWaiting() {
        val start = CountDownLatch(1); val end = CountDownLatch(1); val released = CountDownLatch(1)
        val queue = TavernQueue { t ->
            start.countDown(); end.await(5, TimeUnit.SECONDS)
            t.progress("saving"); t.finish(File("ignored"), null, 7, 1, 1); released.countDown()
        }
        val a = queue.submit("A", "a")!!; start.expect()
        val b = queue.submit("B", "b")!!; queue.control("B", "pause")
        assertSame(a, queue.stop()); end.countDown(); released.expect()
        assertTrue(a.cancelled); assertTrue(b.cancelled); assertNull(a.file)
    }
    @Test fun progressOnlyChangesWhenStageOrStepDoes() {
        val t = TavernTicket("A", "a"); t.progress("drawing", 1, 8)
        val rev = t.snapshot().getLong("revision"); t.progress("drawing", 1, 8)
        assertEquals(rev, t.snapshot().getLong("revision"))
        t.progress("upscaling", 2, 6); val status = t.snapshot(rev)
        assertEquals(2, status.getInt("step")); assertEquals("upscaling", status.getString("state"))
        t.finish(File("a.png"), null, Long.MAX_VALUE, 1536, 2048)
        val info = t.snapshot(); assertEquals(1536, info.getInt("width")); assertEquals("done", info.getString("state"))
        assertEquals(Long.MAX_VALUE.toString(), info.getString("seed"))
    }
    @Test fun queueCapacityAndRetryAreBounded() {
        val start = CountDownLatch(1); val end = CountDownLatch(1)
        val queue = TavernQueue { start.countDown(); end.await(5, TimeUnit.SECONDS) }
        queue.submit("a", "one"); start.expect()
        repeat(32) { assertNotNull(queue.submit(it.toString(), "test")) }
        assertNull(queue.submit("overflow", "test")); assertNotNull(queue.submit("1", "test"))
        queue.stop(); end.countDown()
    }
    @Test fun failureDoesNotStopFollowingJob() {
        val done = CountDownLatch(1)
        val queue = TavernQueue { if (it.id == "one") error("failed") else { it.finish(File(it.id), null, 0, 1, 1); done.countDown() } }
        val one = queue.submit("one", "first")!!; val two = queue.submit("two", "second")!!; done.expect()
        assertEquals("failed", one.state); assertEquals("done", two.state)
    }
    @Test fun submitPreservesOptionalGenerationOverrides() {
        var got: TavernTicket? = null
        val done = CountDownLatch(1)
        val queue = TavernQueue { t -> got = t; t.finish(File(t.id), null, 42, 768, 512); done.countDown() }
        val t = queue.submit("p1", "sunset", width = 768, height = 512, seed = 42L, steps = 4, model = "moss", loras = listOf("a" to 80))!!
        done.expect()
        assertSame(t, got)
        assertEquals(768, t.width); assertEquals(512, t.height); assertEquals(42L, t.seedParam)
        assertEquals(4, t.steps); assertEquals("moss", t.model); assertEquals(listOf("a" to 80), t.loras)
        assertEquals(768, t.snapshot().getInt("width")); assertEquals("42", t.snapshot().getString("seed"))
    }
    @Test fun batchSubmitMakesAllQueuedPromptsVisibleToFirstJobAndFiltersByModel() {
        var peekedAll: List<String> = emptyList()
        var peekedMoss: List<String> = emptyList()
        val done = CountDownLatch(3)
        lateinit var queue: TavernQueue
        queue = TavernQueue { t ->
            if (t.id == "b1") {
                peekedAll = queue.peekQueued(3)
                peekedMoss = queue.peekQueued(3, "moss")
            }
            t.finish(File(t.id), null, 1, 512, 512); done.countDown()
        }
        val batch = queue.submitBatch(listOf(
            TavernSubmit("b1", "first", model = "moss"),
            TavernSubmit("b2", "second", model = "moss"),
            TavernSubmit("b3", "third", model = "krea")
        ))!!
        assertEquals(3, batch.first.size)
        assertEquals(setOf("b1", "b2", "b3"), batch.second)
        done.expect()
        assertEquals(listOf("second", "third"), peekedAll)
        assertEquals(listOf("second"), peekedMoss)
        // Conflicting prompt on an existing id rejects the entire batch atomically.
        assertNull(queue.submitBatch(listOf(
            TavernSubmit("b1", "conflict"),
            TavernSubmit("b4", "never_added")
        )))
        assertNull(queue.find("b4"))
    }
}
