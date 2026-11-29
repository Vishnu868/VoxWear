package com.visionbeat.cloud

import kotlinx.coroutines.test.runTest
import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test

class VisionBeatApiTest {
    private val server = MockWebServer()

    @Before
    fun start() = server.start()

    @After
    fun stop() = server.shutdown()

    @Test
    fun composeSendsGlossesAndKey() = runTest {
        server.enqueue(MockResponse().setBody("""{"text":"I would like water."}"""))
        val api = VisionBeatApi(server.url("/").toString(), "key-1")
        val result = api.compose(listOf("I", "WANT", "WATER"), "en", listOf(VisionBeatApi.Turn("other", "Hi")))
        assertEquals("I would like water.", result.getOrThrow())
        val req = server.takeRequest()
        assertEquals("/v1/compose", req.path)
        assertEquals("key-1", req.getHeader("X-Device-Key"))
        val body = req.body.readUtf8()
        assertTrue(body.contains("\"glosses\":[\"I\",\"WANT\",\"WATER\"]"))
    }

    @Test
    fun httpErrorsBecomeFailures() = runTest {
        server.enqueue(MockResponse().setResponseCode(503))
        val api = VisionBeatApi(server.url("/").toString(), "key-1")
        val err = api.translate("hello", "te").exceptionOrNull()
        assertEquals(503, (err as VisionBeatApi.ApiException).status)
    }
}
