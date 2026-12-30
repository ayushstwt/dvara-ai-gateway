/*
 * Copyright 2026 DVARA Labs, Inc.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package com.dvarahq.server.v1;

import com.dvarahq.core.audit.AuditWriter;
import com.dvarahq.core.cache.ResponseCache;
import com.dvarahq.core.cost.CostCalculationService;
import com.dvarahq.core.cost.CostEstimator;
import com.dvarahq.core.filter.FilterContext;
import com.dvarahq.core.filter.RequestPipeline;
import com.dvarahq.core.guardrail.GuardrailAction;
import com.dvarahq.core.guardrail.GuardrailCategory;
import com.dvarahq.core.guardrail.GuardrailDetection;
import com.dvarahq.core.guardrail.GuardrailDetector;
import com.dvarahq.core.guardrail.GuardrailScanResult;
import com.dvarahq.core.guardrail.StreamingResponseEnforcer;
import com.dvarahq.core.model.ChatRequest;
import com.dvarahq.core.model.ChatResponse;
import com.dvarahq.core.model.ContentBlock;
import com.dvarahq.core.model.SseChunk;
import com.dvarahq.core.model.ThinkingDelta;
import com.dvarahq.core.model.ToolCallDelta;
import com.dvarahq.core.pii.PiiAction;
import com.dvarahq.core.pii.PiiEnforcer;
import com.dvarahq.core.provider.LlmProvider;
import com.dvarahq.core.ratelimit.RateLimiter;
import com.dvarahq.core.routing.PriorityAdmissionController;
import com.dvarahq.core.secret.SecretProvider;
import com.dvarahq.core.util.JsonMapper;
import com.dvarahq.core.workspace.WorkspaceRepository;
import com.dvarahq.pii.PiiPatternRegistry;
import com.dvarahq.pii.RegexPiiDetector;
import com.dvarahq.policy.guardrail.GuardrailProperties;
import com.dvarahq.policy.guardrail.GuardrailScanService;
import com.dvarahq.pii.PiiProperties;
import com.dvarahq.policy.pii.PiiScanService;
import com.dvarahq.policy.streaming.StreamingResponseEnforcerImpl;
import com.dvarahq.providers.anthropic.AnthropicProvider;
import com.dvarahq.providers.together.TogetherProvider;
import com.dvarahq.server.config.TestMetricsConfig;
import com.dvarahq.server.service.ProviderDispatcher;
import com.dvarahq.server.service.ProviderShapes;
import com.fasterxml.jackson.databind.JsonNode;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.webmvc.test.autoconfigure.WebMvcTest;
import org.springframework.context.annotation.Import;
import org.springframework.http.MediaType;
import org.springframework.test.context.bean.override.mockito.MockitoBean;
import org.springframework.test.web.client.MockRestServiceServer;
import org.springframework.test.web.client.RequestMatcher;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.MvcResult;
import org.springframework.web.client.RestClient;

import java.util.ArrayList;
import java.util.List;
import java.util.Optional;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.doAnswer;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;
import static org.springframework.test.web.client.match.MockRestRequestMatchers.anything;
import static org.springframework.test.web.client.match.MockRestRequestMatchers.content;
import static org.springframework.test.web.client.response.MockRestResponseCreators.withSuccess;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.asyncDispatch;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.request;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

/**
 * Which endpoint returns whose thinking, from the upstream's bytes to the client's: a real provider against a stub
 * of its API, and the real PII, guardrail and streaming enforcement between it and the controller. An
 * OpenAI-compatible host's thinking is returned on {@code /v1/chat/completions} and nowhere else; Claude's is not
 * returned there.
 */
@WebMvcTest({ChatCompletionController.class, MessagesController.class, GeminiController.class,
        ResponsesController.class})
@Import(TestMetricsConfig.class)
class ThinkingByEndpointTest {

    private static final String SSN = "123-45-6789";
    private static final String BANNED = "forbidden plan";

    @Autowired MockMvc mockMvc;

    @MockitoBean ProviderDispatcher dispatcher;
    @MockitoBean RequestPipeline requestPipeline;
    @MockitoBean ResponseCache responseCache;
    @MockitoBean com.dvarahq.core.metering.TokenUsageRepository tokenUsageRepository;
    @MockitoBean CostCalculationService costCalculationService;
    @MockitoBean CostEstimator costEstimator;
    @MockitoBean PiiEnforcer piiEnforcer;
    @MockitoBean RateLimiter rateLimiter;
    @MockitoBean StreamingResponseEnforcer streamingResponseEnforcer;
    @MockitoBean AuditWriter auditWriter;
    @MockitoBean PriorityAdmissionController priorityAdmissionController;
    @MockitoBean com.dvarahq.core.metering.WorkspaceUsageListener usageListener;
    @MockitoBean com.dvarahq.core.metering.CallOutcomeListener outcomeListener;

    private final PiiProperties pii = new PiiProperties();
    private final GuardrailProperties guardrails = new GuardrailProperties();

    @BeforeEach
    void setUp() {
        pii.setEnabled(false);
        guardrails.setEnabled(false);
        WorkspaceRepository workspaces = mock(WorkspaceRepository.class);
        when(workspaces.findById(any())).thenReturn(Optional.empty());
        RegexPiiDetector piiDetector = new RegexPiiDetector(new PiiPatternRegistry());
        GuardrailDetector guardrailDetector = new BannedPhrase();
        PiiScanService piiScan = new PiiScanService(piiDetector, null, auditWriter, workspaces, pii);
        GuardrailScanService guardrailScan =
                new GuardrailScanService(guardrailDetector, auditWriter, workspaces, guardrails);

        when(responseCache.get(any())).thenReturn(Optional.empty());
        when(requestPipeline.preDispatch(any(ChatRequest.class), any(FilterContext.class)))
                .thenAnswer(inv -> inv.getArgument(0));
        when(requestPipeline.postDispatch(any(ChatRequest.class), any(ChatResponse.class), any(FilterContext.class)))
                .thenAnswer(inv -> piiScan.enforceResponse(
                        guardrailScan.enforceResponse(inv.<ChatResponse>getArgument(1), "w"), "w"));
        when(piiEnforcer.stripForCache(any(ChatRequest.class), any())).thenAnswer(i -> i.getArgument(0));
        when(piiEnforcer.detokenizeResponse(any(ChatResponse.class), any(ChatRequest.class), any()))
                .thenAnswer(i -> i.getArgument(0));
        // Built per stream: it reads the settings once, when it is made, and a test sets them after this.
        when(streamingResponseEnforcer.wrap(any(), any(), any())).thenAnswer(i -> new StreamingResponseEnforcerImpl(
                piiDetector, guardrailDetector, auditWriter, workspaces, pii, guardrails)
                .wrap(i.getArgument(0), i.getArgument(1), i.getArgument(2)));
    }

    // -------- OpenAI-compatible hosts --------

    @Test
    void reasoningContentReachesTheClient_plain() throws Exception {
        for (String fields : List.of("\"reasoning_content\":\"Let me think\"", "\"reasoning\":\"Let me think\"",
                "\"reasoning_content\":\"Let me think\",\"reasoning\":\"Let me think\"")) {
            together(hostAnswer(fields), MediaType.APPLICATION_JSON, anything());

            JsonNode message = message(plain("{\"role\":\"user\",\"content\":\"Hi\"}"));

            assertThat(message.path("reasoning_content").asText()).as(fields).isEqualTo("Let me think");
            assertThat(message.path("content").asText()).isEqualTo("Hello");
        }
    }

    @Test
    void reasoningContentReachesTheClient_streamed() throws Exception {
        together(hostStream("Let me", " think"), MediaType.TEXT_EVENT_STREAM, anything());

        List<JsonNode> chunks = stream();

        assertThat(joined(chunks, "reasoning_content")).isEqualTo("Let me think");
        assertThat(joined(chunks, "content")).isEqualTo("Hello");
    }

    @Test
    void piiInThinkingIsRedacted_plain() throws Exception {
        redactPii();
        together(hostAnswer("\"reasoning_content\":\"The SSN is " + SSN + " here\""), MediaType.APPLICATION_JSON,
                anything());

        String body = plain("{\"role\":\"user\",\"content\":\"Hi\"}");

        assertThat(body).doesNotContain(SSN);
        assertThat(message(body).path("reasoning_content").asText()).contains("[REDACTED_").contains("The SSN is");
        assertThat(message(body).path("content").asText()).isEqualTo("Hello");
    }

    /** The value is split across two chunks, so neither holds anything to find. */
    @Test
    void piiInThinkingIsRedacted_streamedAcrossChunks() throws Exception {
        redactPii();
        together(hostStream("The SSN is 123-4", "5-6789 here"), MediaType.TEXT_EVENT_STREAM, anything());

        List<JsonNode> chunks = stream();

        assertThat(joined(chunks, "reasoning_content")).contains("[REDACTED_").contains("The SSN is")
                .doesNotContain("123-4").doesNotContain("5-6789");
        assertThat(joined(chunks, "content")).isEqualTo("Hello");
    }

    @Test
    void aGuardrailBlocksThinking_plain() throws Exception {
        blockBannedPhrase();
        together(hostAnswer("\"reasoning\":\"The " + BANNED + " is\""), MediaType.APPLICATION_JSON, anything());

        String body = mockMvc.perform(chat("{\"role\":\"user\",\"content\":\"Hi\"}", false)).andReturn()
                .getResponse().getContentAsString();

        assertThat(body).containsIgnoringCase("guardrail_blocked").doesNotContain("Hello");
    }

    @Test
    void aGuardrailBlocksThinking_streamedAcrossChunks() throws Exception {
        blockBannedPhrase();
        together(hostStream("The forbid", "den plan is"), MediaType.TEXT_EVENT_STREAM, anything());

        List<JsonNode> chunks = stream();

        assertThat(joined(chunks, "reasoning_content")).isEmpty();
        assertThat(joined(chunks, "content")).isEmpty();
        assertThat(chunks.getLast().at("/choices/0/finish_reason").asText()).isEqualTo("content_filter");
    }

    /** The earlier answer goes back with its thinking, under either name, and the host is sent only the answer. */
    @Test
    void anEarlierAnswerWithThinkingIsAccepted() throws Exception {
        for (String field : List.of("reasoning_content", "reasoning")) {
            together(hostAnswer("\"reasoning_content\":\"Again\""), MediaType.APPLICATION_JSON, content().json("""
                    {"model": "m", "messages": [{"role": "user", "content": "Hi"},
                      {"role": "assistant", "content": "Hello"}, {"role": "user", "content": "And now?"}]}
                    """, org.springframework.test.json.JsonCompareMode.STRICT));

            String body = plain("""
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Hello", "%s": "Let me think"},
                    {"role": "user", "content": "And now?"}""".formatted(field));

            assertThat(message(body).path("reasoning_content").asText()).isEqualTo("Again");
        }
    }

    /** Whole objects, so a field added for thinking cannot appear, not even as a null. */
    @Test
    void anAnswerWithoutThinkingIsExactlyWhatItWas() throws Exception {
        together(hostAnswer("\"refusal\":null"), MediaType.APPLICATION_JSON, anything());
        assertThat(message(plain("{\"role\":\"user\",\"content\":\"Hi\"}")).toString())
                .isEqualTo("{\"role\":\"assistant\",\"content\":\"Hello\"}");

        together("""
                data: {"id":"c","model":"m","choices":[{"index":0,"delta":{"content":"Hello"}}]}

                data: {"id":"c","model":"m","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

                data: [DONE]

                """, MediaType.TEXT_EVENT_STREAM, anything());
        assertThat(stream()).extracting(c -> c.at("/choices/0").toString()).containsExactly(
                "{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Hello\"}}",
                "{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}");
    }

    /** The last chunk is written in parts when a custom call is held; its thinking goes out in one of them. */
    @Test
    void thinkingOnTheLastChunkOfAHeldCustomCallIsSentOnce() throws Exception {
        when(dispatcher.streamChat(any())).thenReturn(List.of(
                SseChunk.builder().id("c").model("m").toolCalls(List.of(
                        ToolCallDelta.open(0, "call_1", "apply_patch", "{\"input\":\"x"))).build(),
                SseChunk.builder().id("c").model("m").thinking(ThinkingDelta.ofCompatibleHost("Done")).toolCalls(List.of(
                        ToolCallDelta.arguments(0, "\"}"))).finishReason("tool_calls").done(true).build()).iterator());

        List<JsonNode> chunks = stream(
                ", \"tools\": [{\"type\": \"custom\", \"custom\": {\"name\": \"apply_patch\"}}]");

        assertThat(joined(chunks, "reasoning_content")).isEqualTo("Done");
    }

    // -------- Claude --------

    private static final String CLAUDE_ANSWER = """
            {"id":"msg_1","type":"message","role":"assistant","model":"claude-sonnet-4-5","stop_reason":"end_turn",
             "content":[{"type":"thinking","thinking":"The SSN is 123-45-6789 here","signature":"SIGNED"},
                        {"type":"redacted_thinking","data":"OPAQUE"},{"type":"text","text":"Hello"}],
             "usage":{"input_tokens":3,"output_tokens":5}}
            """;

    private static final String CLAUDE_STREAM = """
                event: message_start
                data: {"type":"message_start","message":{"id":"msg_1","usage":{"input_tokens":3,"output_tokens":0}}}

                event: content_block_start
                data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}

                event: content_block_delta
                data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"The SSN is 123-4"}}

                event: content_block_delta
                data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"5-6789 here"}}

                event: content_block_delta
                data: {"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"SIGNED"}}

                event: content_block_stop
                data: {"type":"content_block_stop","index":0}

                event: content_block_start
                data: {"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}

                event: content_block_delta
                data: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Hello"}}

                event: content_block_stop
                data: {"type":"content_block_stop","index":1}

                event: message_delta
                data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":5}}

                event: message_stop
                data: {"type":"message_stop"}

                """;

    /** Claude's thinking stays off this endpoint, whether or not a rule rewrites the answer. */
    @Test
    void claudesThinkingIsNotReturnedOnChat_plain() throws Exception {
        for (boolean redact : List.of(false, true)) {
            pii.setEnabled(redact);
            pii.setDefaultAction(PiiAction.REDACT);
            claude(CLAUDE_ANSWER, MediaType.APPLICATION_JSON);

            assertThat(message(plain("{\"role\":\"user\",\"content\":\"Hi\"}")).toString())
                    .isEqualTo("{\"role\":\"assistant\",\"content\":\"Hello\"}");
        }
    }

    /** With no rule each chunk goes straight out; with one the guard holds the thinking and delivers it later. */
    @Test
    void claudesThinkingIsNotReturnedOnChat_streamed() throws Exception {
        for (boolean redact : List.of(false, true)) {
            pii.setEnabled(redact);
            pii.setDefaultAction(PiiAction.REDACT);
            claude(CLAUDE_STREAM, MediaType.TEXT_EVENT_STREAM);

            List<JsonNode> chunks = stream();

            assertThat(joined(chunks, "content")).isEqualTo("Hello");
            assertThat(chunks.toString()).doesNotContain("reasoning").doesNotContain("SSN").doesNotContain("SIGNED");
        }
    }

    /** What is not returned is still read: hiding the thinking must not hide it from a guardrail. */
    @Test
    void aGuardrailStillBlocksThinkingTheClientIsNotShown() throws Exception {
        blockBannedPhrase();
        claude(CLAUDE_ANSWER.replace("The SSN is", "The " + BANNED + " is"), MediaType.APPLICATION_JSON);
        assertThat(mockMvc.perform(chat("{\"role\":\"user\",\"content\":\"Hi\"}", false)).andReturn()
                .getResponse().getContentAsString()).containsIgnoringCase("guardrail_blocked").doesNotContain("Hello");

        for (Endpoint endpoint : Endpoint.values()) {
            together(hostAnswer("\"reasoning\":\"The " + BANNED + " is\""), MediaType.APPLICATION_JSON, anything());
            assertThat(mockMvc.perform(endpoint.call(false)).andReturn().getResponse().getContentAsString())
                    .as(endpoint + " plain").containsIgnoringCase("guardrail_blocked").doesNotContain("Hello");

            together(hostStream("The forbid", "den plan is"), MediaType.TEXT_EVENT_STREAM, anything());
            assertThat(streamed(endpoint).toString()).as(endpoint + " streamed").doesNotContain("Hello")
                    .doesNotContain("forbid");
        }
    }

    // -------- a host's thinking on the other endpoints --------

    @Test
    void aHostsThinkingIsNotReturnedOnMessages_plain() throws Exception {
        for (boolean redact : List.of(false, true)) {
            pii.setEnabled(redact);
            pii.setDefaultAction(PiiAction.REDACT);
            together(hostAnswer("\"reasoning_content\":\"The SSN is " + SSN + " here\""), MediaType.APPLICATION_JSON,
                    anything());

            assertThat(whole(Endpoint.MESSAGES).path("content").toString())
                    .isEqualTo("[{\"type\":\"text\",\"text\":\"Hello\"}]");
        }
    }

    /** The events of an answer that never had thinking: the first block is the text, numbered 0. */
    @Test
    void aHostsThinkingIsNotReturnedOnMessages_streamed() throws Exception {
        for (boolean redact : List.of(false, true)) {
            pii.setEnabled(redact);
            pii.setDefaultAction(PiiAction.REDACT);
            together(hostStream("The SSN is 123-4", "5-6789 here"), MediaType.TEXT_EVENT_STREAM, anything());

            List<JsonNode> events = streamed(Endpoint.MESSAGES);

            assertThat(events).extracting(e -> e.path("type").asText()).as("redact " + redact).containsExactly(
                    "message_start", "ping", "content_block_start", "content_block_delta", "content_block_stop",
                    "message_delta", "message_stop");
            assertThat(blocks(events)).containsExactly("0 start text", "0 text_delta", "0 stop");
            assertThat(events.get(3).at("/delta/text").asText()).isEqualTo("Hello");
        }
    }

    /** Thinking before, between and after the blocks that are sent leaves no gap in their numbers. */
    @Test
    void blockIndexesHaveNoGapWhereAHostsThinkingWas() throws Exception {
        String upstream = """
                data: {"id":"c","model":"m","choices":[{"index":0,"delta":{"reasoning_content":"One"}}]}

                data: {"id":"c","model":"m","choices":[{"index":0,"delta":{"content":"Hel"}}]}

                data: {"id":"c","model":"m","choices":[{"index":0,"delta":{"reasoning_content":"Two"}}]}

                data: {"id":"c","model":"m","choices":[{"index":0,"delta":{"content":"lo"}}]}

                data: {"id":"c","model":"m","choices":[{"index":0,"delta":{"reasoning_content":"Three"}}]}

                data: {"id":"c","model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"read","arguments":"{}"}}]}}]}

                data: {"id":"c","model":"m","choices":[{"index":0,"delta":{"reasoning_content":"Four"}}]}

                data: {"id":"c","model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"id":"call_2","type":"function","function":{"name":"list","arguments":"{}"}}]}}]}

                data: {"id":"c","model":"m","choices":[{"index":0,"delta":{"reasoning_content":"Five"},"finish_reason":"tool_calls"}]}

                data: [DONE]

                """;
        together(upstream, MediaType.TEXT_EVENT_STREAM, anything());
        assertThat(blocks(streamed(Endpoint.MESSAGES))).containsExactly(
                "0 start text", "0 text_delta", "0 text_delta", "0 stop",
                "1 start tool_use", "1 input_json_delta", "1 stop",
                "2 start tool_use", "2 input_json_delta", "2 stop");

        redactPii();
        together(upstream, MediaType.TEXT_EVENT_STREAM, anything());
        List<String> held = blocks(streamed(Endpoint.MESSAGES));
        assertThat(held).filteredOn(b -> b.contains("start"))
                .containsExactly("0 start text", "1 start tool_use", "2 start tool_use");
        assertThat(held).filteredOn(b -> b.contains("stop")).containsExactly("0 stop", "1 stop", "2 stop");
    }

    /** An answer that was all thinking has no content block at all, rather than an empty one. */
    @Test
    void aStreamOfAHostsThinkingAloneHasNoBlockOnMessages() throws Exception {
        together("""
                data: {"id":"c","model":"m","choices":[{"index":0,"delta":{"reasoning_content":"Cut off"}}]}

                data: {"id":"c","model":"m","choices":[{"index":0,"delta":{},"finish_reason":"length"}]}

                data: [DONE]

                """, MediaType.TEXT_EVENT_STREAM, anything());

        assertThat(streamed(Endpoint.MESSAGES)).extracting(e -> e.path("type").asText())
                .containsExactly("message_start", "ping", "message_delta", "message_stop");
    }

    @Test
    void aHostsThinkingIsNotReturnedOnGemini() throws Exception {
        for (boolean redact : List.of(false, true)) {
            pii.setEnabled(redact);
            pii.setDefaultAction(PiiAction.REDACT);
            together(hostAnswer("\"reasoning_content\":\"The SSN is " + SSN + " here\""), MediaType.APPLICATION_JSON,
                    anything());
            assertThat(whole(Endpoint.GEMINI).at("/candidates/0/content/parts").toString())
                    .isEqualTo("[{\"text\":\"Hello\"}]");

            together(hostStream("The SSN is 123-4", "5-6789 here"), MediaType.TEXT_EVENT_STREAM, anything());
            List<JsonNode> events = streamed(Endpoint.GEMINI);
            assertThat(events).extracting(e -> e.at("/candidates/0/content/parts").toString())
                    .as("a held answer comes with the finish; redact " + redact)
                    .isEqualTo(redact ? List.of("[{\"text\":\"Hello\"}]") : List.of("[{\"text\":\"Hello\"}]", "[]"));
        }
    }

    @Test
    void aHostsThinkingIsNotReturnedOnResponses() throws Exception {
        for (boolean redact : List.of(false, true)) {
            pii.setEnabled(redact);
            pii.setDefaultAction(PiiAction.REDACT);
            together(hostAnswer("\"reasoning_content\":\"Let me think\""), MediaType.APPLICATION_JSON, anything());
            JsonNode answer = whole(Endpoint.RESPONSES);
            assertThat(answer.path("output")).hasSize(1);
            assertThat(answer.at("/output/0/content/0/text").asText()).isEqualTo("Hello");
            assertThat(answer.toString()).doesNotContain("Let me");

            together(hostStream("Let me", " think"), MediaType.TEXT_EVENT_STREAM, anything());
            List<JsonNode> events = streamed(Endpoint.RESPONSES);
            assertThat(events.getLast().path("type").asText()).isEqualTo("response.completed");
            assertThat(events.getLast().at("/response/output")).hasSize(1);
            assertThat(events.toString()).contains("Hello").doesNotContain("Let me").doesNotContain("think");
        }
    }

    /**
     * A cache that keeps answers as JSON gives back one that still says who wrote its thinking: a host's is
     * returned on chat, with the output rules applied again, and Claude's is not. Messages and Gemini requests
     * are never answered from the cache.
     */
    @Test
    void aCachedAnswerIsReturnedAsAFreshOneIs() throws Exception {
        java.util.concurrent.atomic.AtomicReference<String> stored = new java.util.concurrent.atomic.AtomicReference<>();
        doAnswer(i -> {
            stored.set(JsonMapper.instance().writeValueAsString(i.getArgument(1)));
            return null;
        }).when(responseCache).put(any(), any());

        together(hostAnswer("\"reasoning_content\":\"The SSN is " + SSN + " here\""), MediaType.APPLICATION_JSON,
                anything());
        plain("{\"role\":\"user\",\"content\":\"Hi\"}");
        when(responseCache.get(any())).thenAnswer(
                i -> Optional.of(JsonMapper.instance().readValue(stored.get(), ChatResponse.class)));

        assertThat(message(plain("{\"role\":\"user\",\"content\":\"Hi\"}")).path("reasoning_content").asText())
                .isEqualTo("The SSN is " + SSN + " here");
        assertThat(whole(Endpoint.RESPONSES).toString()).contains("Hello").doesNotContain("SSN");
        redactPii();
        assertThat(message(plain("{\"role\":\"user\",\"content\":\"Hi\"}")).path("reasoning_content").asText())
                .contains("[REDACTED_").contains("The SSN is").doesNotContain(SSN);

        pii.setEnabled(false);
        when(responseCache.get(any())).thenReturn(Optional.empty());
        claude(CLAUDE_ANSWER, MediaType.APPLICATION_JSON);
        plain("{\"role\":\"user\",\"content\":\"Hi\"}");
        when(responseCache.get(any())).thenAnswer(
                i -> Optional.of(JsonMapper.instance().readValue(stored.get(), ChatResponse.class)));
        assertThat(message(plain("{\"role\":\"user\",\"content\":\"Hi\"}")).has("reasoning_content")).isFalse();
        assertThat(stored.get()).as("the cached answer did hold it").contains("SIGNED");
    }

    // -------- helpers --------

    /** The endpoints that do not return a host's thinking. */
    private enum Endpoint {
        MESSAGES, GEMINI, RESPONSES;

        org.springframework.test.web.servlet.request.MockHttpServletRequestBuilder call(boolean stream) {
            var request = switch (this) {
                case MESSAGES -> post("/v1/messages").header("anthropic-version", "2023-06-01")
                        .content("{\"model\": \"together/m\", \"max_tokens\": 100, "
                        + "\"stream\": " + stream + ", \"messages\": [{\"role\": \"user\", \"content\": \"Hi\"}]}");
                case GEMINI -> post("/v1/gemini/v1beta/models/m:" + (stream ? "streamGenerateContent" : "generateContent"))
                        .content("{\"contents\": [{\"role\": \"user\", \"parts\": [{\"text\": \"Hi\"}]}]}");
                case RESPONSES -> post("/v1/responses").content(
                        "{\"model\": \"together/m\", \"input\": \"Hi\", \"stream\": " + stream + "}");
            };
            if (this == GEMINI && stream) {
                request.queryParam("alt", "sse");
            }
            return request.contentType(MediaType.APPLICATION_JSON);
        }
    }

    private JsonNode whole(Endpoint endpoint) throws Exception {
        String body = mockMvc.perform(endpoint.call(false)).andExpect(status().isOk()).andReturn()
                .getResponse().getContentAsString();
        return JsonMapper.instance().readTree(withoutTheFlag(body));
    }

    /** Every event's data, in order. */
    private List<JsonNode> streamed(Endpoint endpoint) throws Exception {
        MvcResult started = mockMvc.perform(endpoint.call(true)).andExpect(request().asyncStarted()).andReturn();
        String body = mockMvc.perform(asyncDispatch(started)).andReturn().getResponse().getContentAsString();
        List<JsonNode> events = new ArrayList<>();
        for (String line : withoutTheFlag(body).split("\n")) {
            if (line.startsWith("data:") && !line.contains("[DONE]")) {
                events.add(JsonMapper.instance().readTree(line.substring(5)));
            }
        }
        return events;
    }

    /** The Messages stream's content block events, as "index what". */
    private static List<String> blocks(List<JsonNode> events) {
        return events.stream().filter(e -> e.path("type").asText().startsWith("content_block")).map(e ->
                e.path("index").asInt(-1) + " " + switch (e.path("type").asText()) {
                    case "content_block_start" -> "start " + e.at("/content_block/type").asText();
                    case "content_block_delta" -> e.at("/delta/type").asText();
                    default -> "stop";
                }).toList();
    }

    /** Who wrote the thinking is for the gateway alone, so no body a client gets may name it. */
    private static String withoutTheFlag(String body) {
        assertThat(body).doesNotContainIgnoringCase("compatibleHost");
        return body;
    }

    private void redactPii() {
        pii.setEnabled(true);
        pii.setDefaultAction(PiiAction.REDACT);
    }

    private void blockBannedPhrase() {
        guardrails.setEnabled(true);
        guardrails.setDefaultAction(GuardrailAction.BLOCK);
    }

    private static String hostAnswer(String thinkingFields) {
        return """
                {"id":"c","object":"chat.completion","created":1,"model":"m",
                 "choices":[{"index":0,"message":{"role":"assistant","content":"Hello",%s},"finish_reason":"stop"}],
                 "usage":{"prompt_tokens":3,"completion_tokens":5,"total_tokens":8}}
                """.formatted(thinkingFields);
    }

    private static String hostStream(String first, String second) {
        return """
                data: {"id":"c","model":"m","choices":[{"index":0,"delta":{"role":"assistant","reasoning_content":"%s"}}]}

                data: {"id":"c","model":"m","choices":[{"index":0,"delta":{"reasoning_content":"%s"}}]}

                data: {"id":"c","model":"m","choices":[{"index":0,"delta":{"content":"Hello"}}]}

                data: {"id":"c","model":"m","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

                data: [DONE]

                """.formatted(first, second);
    }

    private void together(String answer, MediaType type, RequestMatcher sent) {
        RestClient.Builder builder = RestClient.builder();
        MockRestServiceServer.bindTo(builder).build().expect(sent).andRespond(withSuccess(answer, type));
        SecretProvider secrets = key -> Optional.of("key");
        serve(new TogetherProvider(secrets, "https://host.test/v1", builder));
    }

    private void claude(String answer, MediaType type) {
        RestClient.Builder builder = RestClient.builder();
        MockRestServiceServer.bindTo(builder).build().expect(anything()).andRespond(withSuccess(answer, type));
        serve(new AnthropicProvider(key -> Optional.of("key"), "https://claude.test", builder));
    }

    private void serve(LlmProvider provider) {
        doAnswer(i -> provider.chat(ProviderShapes.forProvider(provider, i.getArgument(0))))
                .when(dispatcher).chat(any());
        doAnswer(i -> provider.streamChat(ProviderShapes.forProvider(provider, i.getArgument(0))))
                .when(dispatcher).streamChat(any());
    }

    private static org.springframework.test.web.servlet.request.MockHttpServletRequestBuilder chat(
            String messages, boolean stream) {
        return chat(messages, stream, "");
    }

    private static org.springframework.test.web.servlet.request.MockHttpServletRequestBuilder chat(
            String messages, boolean stream, String more) {
        return post("/v1/chat/completions").contentType(MediaType.APPLICATION_JSON).content(
                "{\"model\": \"together/m\", \"stream\": " + stream + ", \"messages\": [" + messages + "]" + more + "}");
    }

    private String plain(String messages) throws Exception {
        return withoutTheFlag(mockMvc.perform(chat(messages, false)).andExpect(status().isOk()).andReturn()
                .getResponse().getContentAsString());
    }

    private static JsonNode message(String body) throws Exception {
        return JsonMapper.instance().readTree(body).at("/choices/0/message");
    }

    private List<JsonNode> stream() throws Exception {
        return stream("");
    }

    private List<JsonNode> stream(String more) throws Exception {
        MvcResult started = mockMvc.perform(chat("{\"role\":\"user\",\"content\":\"Hi\"}", true, more))
                .andExpect(request().asyncStarted()).andReturn();
        String body = mockMvc.perform(asyncDispatch(started)).andExpect(status().isOk()).andReturn()
                .getResponse().getContentAsString();
        List<JsonNode> chunks = new ArrayList<>();
        for (String line : body.split("\n")) {
            if (line.startsWith("data:") && !line.contains("[DONE]")) {
                chunks.add(JsonMapper.instance().readTree(line.substring(5)));
            }
        }
        assertThat(withoutTheFlag(body)).contains("[DONE]");
        return chunks;
    }

    /** One field of every delta, in order. */
    private static String joined(List<JsonNode> chunks, String field) {
        StringBuilder out = new StringBuilder();
        chunks.forEach(c -> out.append(c.at("/choices/0/delta").path(field).asText("")));
        return out.toString();
    }

    /** Finds one phrase, in any text it is given. */
    private static final class BannedPhrase implements GuardrailDetector {

        @Override
        public GuardrailScanResult scan(String text, String workspaceId) {
            return text == null || !text.contains(BANNED) ? GuardrailScanResult.EMPTY
                    : new GuardrailScanResult(List.of(new GuardrailDetection(
                            GuardrailCategory.INJECTION, "banned", BANNED, 1.0, 1.0, "banned")), text);
        }

        @Override
        public List<GuardrailScanResult> scanRequest(ChatRequest request, String workspaceId) {
            return List.of();
        }

        @Override
        public List<GuardrailScanResult> scanResponse(ChatResponse response, String workspaceId) {
            return response.getChoices().stream().flatMap(c -> c.getMessage().getContent().stream())
                    .filter(ContentBlock.TextBlock.class::isInstance)
                    .map(b -> scan(((ContentBlock.TextBlock) b).text(), workspaceId)).toList();
        }
    }
}
